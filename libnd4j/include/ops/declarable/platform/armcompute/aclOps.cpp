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

//
// ADR-0159 Section 3a: the ACL delegation backend, moved onto the composed
// builder (graph/dispatch/DelegationBackend.h). This file supplies ONLY the
// declarative pieces -- the DeviceProfile and the full DelegatedOp row list --
// built from the shared VendorPrimitive classes in aclPrimitives.h/.cpp and
// the central region mapping builders (RowDispatch.h, ElementwiseBinaryRegion.h,
// NormRegion.h). No executor, provider or per-op admission code lives here or
// in aclPrimitives.*: the central BoundDelegationExecutor (DelegationBackend.h)
// folds every OperandAdapter's admit() with the primitive's capability(),
// adapts every slot, runs the primitive and commits outputs back.
//
// Replaces (deletes) aclElementwiseDerived.cpp, aclReduceDerived.cpp and
// aclNormDerived.cpp -- the ADR-0155 Section 9 per-family
// DerivedDelegationHelper/DelegationMappedExecutor pattern those three files
// used, now superseded by DelegationBackend.h's single composed executor.
// Every row those three files registered is re-registered below, unchanged in
// behavior (same ACL calls, same admission), through
// registerDelegationBackendProvider instead of registerDerivedDelegationHelpers.
//
// ── New rows this file adds (never hand-written before) ────────────────────
// ELEMENTWISE_BINARY/1 arithmetic (add, subtract, multiply, divide, minimum,
// maximum, Pow), compare (greater, greater_equal, less, less_equal, equals,
// not_equals) and logical (logical_and, logical_or); POOL/1 (avgpool2d,
// maxpool2d); CONTRACT/1 (matmul, untransposed, zero-beta only -- NOT
// rank-2-only: the central `contract_presentation` fold reshapes a rank>2
// operand before this row's own bindings ever run, so rank was never this
// row's restriction); CONTRACT_EPILOGUE/1 (matmul + fused bias / bias + CLAMP
// / bias + LEAKY_RELU, the region's own epilogue run in AclGemmPrimitive's one NEGEMM
// call over armGemmEpilogueProfile() -- see aclPrimitives.h/.cpp);
// CONVOLUTION/1 (conv2d, depthwise_conv2d, conv1d, deconv2d forward, via
// AclConvolutionPrimitive -- see its own row comments below and
// aclPrimitives.h's class comment); FILL/1 (fill). Each replaces (deletes)
// its own hand-written PLATFORM_IMPL/PLATFORM_CHECK file -- see the per-row
// comments below for exactly which. xw_plus_b.cpp is deleted too:
// see the row's own comment near the matmul rows below.
//
// ── What is not a row of this builder, and why (recorded, not silently dropped) ──
//
// No hand-written ENGINE_ARM helper (PLATFORM_IMPL / PLATFORM_CHECK) remains in this directory. What is not a row
// below is a call the sealed ACL KernelExpr lane translates onto its vendor op list (AclLaneMetadata.h, ADR-0184),
// registered per admitted row by armDerivedEagerHelpers.cpp's LANE_COVERAGE provider.
//
// Sealed ACL KernelExpr lane (needs a live graph::Context; DelegatedOp's
// VendorPrimitive::run only ever receives a ResolvedProgramCall + adapted
// NDArrays, never a Context -- architecturally incompatible with this
// builder, not merely unconverted):
//   prelu with a per-channel (broadcast) alpha. An identically shaped alpha is
//     the acl_prelu IDIOM row below (ADR-0159 G18); only the broadcast case
//     needs the lane's own alignment handling.
//
// swish, bias_add, where (ADR-0159 G18) are rows of this builder:
// none of the three needs the lane's Context.
//   swish is now the central, parameterized EpilogueActivation::SWISH row
//     (acl_activation_swish below, AclActivationPrimitive::run's SWISH case,
//     aclPrimitives.cpp): ACL's ActivationFunction::SWISH already takes a beta
//     directly, so the generic (runtime-"a") op needed only the row, not a new
//     ACL-side capability. Distinct from the SILU/GELU_SIGMOID rows above, which
//     still classify and cover their own two fixed-beta shapes separately.
//   bias_add is acl_biasadd (binaryElementwiseMapping over the existing
//     AclArithmeticPrimitive ADD instance, FULL/BROADCAST placements): bias-
//     channel alignment is exactly what ElementwiseBinaryRegion.h's BROADCAST
//     placement already resolves Context-free, so no bespoke alignment code was
//     needed -- the lane dependency here was never load-bearing either.
//   where is acl_select (AclSelectPrimitive, a new NESelect-backed primitive
//     over TernarySelectRegion.h's FULL/FULL/FULL three-stream mapping): the
//     ternary select's condition/value alignment is likewise resolved centrally,
//     with no Context needed to decode it.
//
// argmax, argmin: CONVERTED (ADR-0159 G16). argmax.cpp/argmin.cpp
// and their Context-bound runArmIndexReduction/armIndexReductionUsable
// (armcomputeUtils.cpp) are DELETED; AclIndexReducePrimitive (aclPrimitives.h/
// .cpp) registers below via indexReduceRegionMapping and serves eager and DSP
// calls alike, reading the same monoid/reduce/axes/accumulator facts off the
// resolved call CudnnIndexReducePrimitive reads for cuDNN.
//
// sigmoid, elu, softplus, silu, gelu: migrated OFF the sealed lane onto AclActivationPrimitive's
// own direct ActivationLayerInfo calls (LOGISTIC / ELU / SOFT_RELU / SWISH(a=1) / SWISH(a=1.702))
// -- the lane dependency above was never a hard requirement for a single whole-array activation,
// only unconverted; see the row
// registrations and aclPrimitives.cpp's own comments for each.
//
// gather, embedding_lookup (gather.cpp/embedding_lookup.cpp, deleted): both
// are the single-table, non-stacked, tupleDepth==0 form of the central
// INDEX_READ/1 program (IndexReadRegionMapping.h) -- the exact restriction
// gather.cpp's own armGatherProgramUsable already checked by hand, now read
// off the resolved call (AclIndexReadPrimitive, aclPrimitives.cpp). One
// NEGather call serves both; "check_indices" (gather's checked, throwing
// form) vs an unchecked zero-fill (embedding_lookup's own NEGather
// out-of-range-S32 zero-fill) is a per-call attribute, never an op name.
//
// reduce_max, reduce_min (reduce_max.cpp/reduce_min.cpp, deleted):
// NEReductionOperation(MAX/MIN), the same single-axis-per-call shape reduce_prod
// uses (AclReductionPrimitive, extended). NEReductionOperation.h documents no
// NaN-handling parameter and no NaN rule for MAX/MIN at all -- the same
// UNPROVEN-NaN-rule situation cudnnPrimitives.cu's reduceTensorCUDNN
// resolves for cuDNN's own MAX/MIN rows by picking the closer-matching
// nanOpt flag and recording the judgment call in a comment rather than
// leaving the row hand-written forever (cudnnPrimitives.cu, "CUDNN_NOT_
// PROPAGATE_NAN: the closer match..."); ACL exposes no flag to pick, so this
// row runs the vendor call as published and makes the same kind of judgment
// call, recorded here and in aclPrimitives.h/.cpp instead of in a cuDNN-style
// comment next to a nanOpt assignment.
//
// batch_to_space, space_to_batch, depth_to_space, space_to_depth
// (batch_to_space.cpp/space_to_batch.cpp/depth_to_space.cpp/space_to_depth.cpp,
// deleted): these are NOT registered as DelegatedOp rows in THIS file.
// RowDispatchSelect.cpp's describeBlockRearrange (KernelSpec.h's
// BlockRearrangeExpansion) always bakes every call's blockSize/crop/pad into
// a resolved ExprGraph body whose root is a single ExprOp::INPUT_GATHER node
// (`resolved.kind = RowProgramKind::MAP`, RowDispatchSelect.cpp) -- the same
// idiom rgb_to_yuv/adjust_hue/etc. share -- so dispatchProgramMetadata's
// REDUCE/LAYOUT/ELEMENTWISE cases (the ones a ProgramApiMapping here could
// ever match) never see these rows at all. AclLaneMetadata.h's
// SD_ACL_EXPR_TRANSLATIONS table already maps INPUT_GATHER to kexprGather
// (AclKernelExprLane.cpp: "ACL has a usable gather primitive... reuses
// tokenTake's flatten-then-NEGather idiom"), and armDerivedEagerHelpers.cpp's
// rowExcludedFromAclDerivedEager only excludes a body reaching an untranslated
// primitive or reading a single tensor -- neither applies here (INPUT_GATHER
// is MAPped, and the loop that detects a single-tensor body only tracks bare
// ExprOp::INPUT nodes, never INPUT_GATHER). Deleting the four hand files was
// therefore sufficient: armDerivedEagerHelpers.cpp's registerDerivedAclHelpers
// (a provider already running for this engine) claims each one through the
// sealed lane, on the INPUT_GATHER shape the central resolver converts the
// row into (one NEGather translation on the lane's vendor op list).
//
// boolean_not (logical_not.cpp, deleted): NELogicalNot, BOOL storage.
// classifyUnaryMathDispatch's kDirectUnary set (RowDispatch.cpp) now
// includes ExprOp::NOT (ADR-0159 Section 5 G18: "logical_not's own op...
// a bare unary applied directly to the stream input with no activation
// semantics"), so logical_not's body is ELEMENTWISE/1 UNARY_MATH-shaped the
// same way square/log already are; registered on AclUnaryMathPrimitive.
//
// identity / stop_gradient (identity.cpp, deleted) and assign (copy.cpp, deleted below):
// CONVERTED, through CAST/1, never LAYOUT/1. Both rows are category(IDENTITY) with a bare
// g.input(N) body (forwardingRow's g.input(0) for identity/stop_gradient, the two-input
// "assign" row's g.input(1), KernelSpecOpTable.cpp); neither sets .layoutExpansion(...), so
// RowDispatchSelect.cpp's metaLayoutExpansion(row) check (MetaOpTable.h) stays NONE and is
// skipped for both. The very next check there, `row->category == KernelCategory::IDENTITY`,
// calls metaForwardedInput(row) (MetaOpTable.cpp: true whenever the body's root ExprNode is a
// bare ExprOp::INPUT) and routes through describeCast(d, forwarded) -- RowProgramKind::CAST,
// projected by dispatchProgramMetadata's CAST case (RowDispatch.cpp) into the (from, to) pair
// castDelegateMapping registers below, never dispatchProgramMetadata's MAP case and never
// a LAYOUT/1 case (LayoutExpansion has no COPY value: no row ever set one). Both rows' every signature
// (KernelSpecBuiltinRegistration.h's builtinNativeFloatSignature/builtinIntegerSignature/
// builtinBoolSignature) binds every operand of one call to ONE shared storage type, so
// describeCast's (from, to) pair is always equal; see the acl_cast_identity registration
// below for the from == to CAST/1 rows this derives through (aclCastPrimitive(), NECopy).
// reshape, expand_dims (reshape.cpp/expand_dims.cpp, deleted): CONVERTED. KernelSpecOpTable.cpp
// already registers "reshape" and "expand_dims" as plain LayoutExpansion::RESHAPE rows, the
// same expansion SQUEEZE/FLATTEN/FLATTEN_2D already share through flatCopyLayoutMapping below;
// the only reason these two specifically were never registered through this builder was
// onednnOps.cpp's own comment that oneDNN's sibling reshape.cpp/expand_dims.cpp hand files had a
// PLATFORM_CHECK that always declined (dead code on oneDNN) -- a fact about that oneDNN hand file,
// not a restriction on LayoutExpansion::RESHAPE or on flatCopyLayoutMapping itself. ACL's own
// deleted reshape.cpp/expand_dims.cpp PLATFORM_CHECKs admitted calls exactly the way squeeze.cpp's
// and flatten.cpp's still-live ones do (same armOperandRejection(FLOAT32) gate, same unconditional
// NEReshapeLayer). The "no per-call way to decline back to a view" concern below never applied to
// ACL in the first place: AclLayoutPrimitive::run()'s `input->dataBuffer() == output->dataBuffer()`
// early return (aclLayoutPrimitives.cpp) already IS that per-call decline for every RESHAPE row,
// including these two now -- it is the identical check copy.cpp's "DSP view path" comment
// describes for every other replaced hand file; reshape.cpp/expand_dims.cpp's own hand
// PLATFORM_IMPLs never had it at all, so registering them here closes that gap rather than
// reopening the one onednnLayoutPrimitives.cpp avoided. Widened past the FLOAT32-only admission
// every one of these hand files shared to AclStorageClass::MOVEMENT (armcomputeUtils.h) in the same
// change -- NEReshapeLayer does no arithmetic, so it is correct at every storage type this device
// already declares elsewhere.
//
// No central region reaches the op at all (a KernelSpec-row central-projection
// gap, not an ACL-side limitation -- these are trivial, Context-free ACL
// calls that a VendorPrimitive could run today, but nothing here can resolve
// a ProgramApiMapping for them):
//   onehot (one_hot.cpp, deleted outright, no replacement row): the body was
//     NEFill plus a host scalar loop calling output->p() per index -- no ACL
//     vendor call computed the on/off placement at all, and the file's own
//     comment already said so ("ARM Compute doesn't have direct one_hot"); a
//     hand-written helper with no vendor compute and no speed advantage over
//     native has no derivation target. KernelSpecOpTable.cpp resolves "onehot"
//     through its OWN dedicated RowProgramKind::ONE_HOT contract
//     (RowDispatchSelect.cpp's describeConstantGeneration, ShapeConstantStageHooks.cpp
//     hooks), never an ExprGraph body, so no derived row will ever exist for it
//     either -- "onehot" is simply absent from ENGINE_ARM now.
//
// moments (mean + variance, ADR-0159 Section 5 gap G5): DECLINED, pending the central G-A
// projection. moments.cpp (this file's own hand NEReduceMean/NEPixelWiseMultiplication/
// NEArithmeticSubtraction formula) is deleted and stays deleted; native libnd4j moments (the
// MOMENTS monoid, Chan/Welford (n, mean, M2) with bias correction -- ReduceContract.h:55, :372,
// :448) remains the only correct implementation in the meantime. Composing
// square/reduce_mean/reduce_mean/square/subtract (E[x^2] - E[x]^2) from ACL calls is not a
// delegation: it is several vendor calls for one op and a second, independent variance formula
// outside the single MOMENTS definition, and E[x^2] - E[x]^2 cancels catastrophically (and can
// return a negative variance) when |mean| >> stddev, exactly the bug the deleted moments.cpp also
// had. dispatchProgramMetadata's
// REDUCE/1 case projects only one pass with no extras, and the MOMENTS monoid's own central program
// is multi-pass (3-slot FoldState: n, mean, M2), so no REDUCE/1 projection exists for it today --
// that is the central MOMENTS projection (ADR-0159 G-A) the delegation-central-gaps work adds.
// Once G-A lands, ACL moments is DERIVED from that projection like every other multi-output REDUCE
// row, with zero ACL-specific code; until then the census reports it as a decline whose reason
// names this gap, never as DERIVED or HAND_WRITTEN.
//
// thresholded_relu: no row. The deleted hand file never called an ACL kernel for its math (a host
//   loop over imported buffers), and ACL has no single function for it: it would be
//   NEElementwiseComparison(Greater) against a broadcast threshold, then NESelect(mask, x, 0) --
//   two vendor calls for one op.
//
// CONTRACT_EPILOGUE/1's matmul+bias/+activation case is wired (see the row
// comment near the matmul rows below). xw_plus_b.cpp is deleted: the
// contract_presentation fold covers rank > 2, and the transposed weight runs
// the hand file's own NEFullyConnectedLayer call inside AclGemmPrimitive
// (its transposed-weight/rank>2 parity is AclDerivedDelegationParityTest's).
//
// CONVOLUTION/1 producers (conv2d, depthwise_conv2d, conv1d, deconv2d) ARE
// now converted onto AclConvolutionPrimitive (see the rows below and
// aclPrimitives.h's own class comment for the per-entry permutation
// decisions and the one UNVERIFIED fact: the weight-permutation index
// convention windowWeights()'s own output is assumed to carry). The ORIGINAL
// blocker (windowRegionMapping's `types` accumulator slot pinned to UNKNOWN,
// so no conv tuple could ever resolve) was fixed centrally (RowDispatch.cpp:
// the slot is `tuple.compute`); CONVOLUTION/1 mappings now resolve for a conv
// tuple the same way POOL/1's below already did. No ACL backward hand file
// exists for any of the four ops, so none is ported (there is nothing to
// port). conv2d.cpp, depthwise_conv2d.cpp, conv1d.cpp and deconv2d.cpp are
// DELETED below -- their rows cover every dtype (FLOAT32, the only type any
// of the four hand files admitted) and direction (forward only) they served.
//

#include <graph/kernelspec/ContractRegion.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/LayoutRegionMapping.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/ResampleRegionMapping.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/ScanFillRegionMapping.h>
#include <graph/kernelspec/TernarySelectRegion.h>

#include <vector>

#include "aclLayoutPrimitives.h"
#include "aclPrimitives.h"
#include "aclResamplePrimitives.h"
#include "armcomputeUtils.h"

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
namespace {

using kernelspec::DelegatedOp;
using kernelspec::delegate;
using kernelspec::delegateUniform;
using kernelspec::DeviceProfile;
using kernelspec::ElementwisePlacements;
using kernelspec::EpilogueActivation;
using kernelspec::ExprOp;
using kernelspec::OperandBinding;
using kernelspec::ProgramApiMapping;
using kernelspec::ProgramAttribute;
using kernelspec::ProgramAttributeMap;
using kernelspec::ProgramRoute;
using kernelspec::ReduceFinalizeShape;
using kernelspec::ReduceMonoid;
using kernelspec::WindowDilation;
using kernelspec::WindowRegionTuple;
using Expansion = kernelspec::ConvolutionExpansion;

// FILL/1: the central kernelspec::fillRegionMapping
// (ScanFillRegionMapping.h) replaces this file's own hand-built copy, which
// duplicated accelerateOps.cpp's identically-shaped `fillMapping` byte for
// byte apart from the literal "accelerate.fill"/"acl.fill" api string (now a
// parameter). See ScanFillRegionMapping.h for why FILL/1 has no dedicated
// builder in RowDispatch.h the way REDUCE/NORM/WINDOW/ELEMENTWISE do.
using kernelspec::fillRegionMapping;

// ── CONTRACT_EPILOGUE/1 rows (matmul + fused bias / bias + activation) ─────
// Every family armGemmEpilogueProfile() (aclPrimitives.h/.cpp) fuses, at
// AclStorageClass::FLOAT storage and the GEMM accumulator, untransposed (the plain CONTRACT/1
// row below carries the same restriction). A 2-operand row is activation-only
// (CLAMP or LEAKY_RELU applied directly to alpha*x@y, no C operand); a
// 3-operand row is BIAS or BIAS+activation, with the bias as operand 2.
// Mirrors mkldnn/onednnOps.cpp's matmulEpilogueRows()/registration-loop
// pattern exactly (same entry-split-by-operand-count idiom).
std::vector<ProgramApiMapping> aclGemmEpilogueRows(DataType storage) {
  std::vector<ProgramApiMapping> rows;
  // transposes=true: operands arrive as stored; AclGemmPrimitive reads "transpose"
  // itself and runs a transposed right operand with a bias as NEFullyConnectedLayer (xw_plus_b's own
  // transposed-weight case), declining every other transposed form.
  for (auto& row : kernelspec::eagerContractEpilogueMappings(
           "acl.contract", "acl_matmul_bias", 1, storage, kernelspec::matmulGemmAccumulator(storage, storage, storage),
           /*transposes=*/true, armGemmEpilogueProfile())) {
    if (row.operands.size() == 2) row.entry = "acl_matmul_activation";
    rows.push_back(std::move(row));
  }
  return rows;
}

DeviceProfile aclDevice() {
  DeviceProfile device;
  device.engine = "acl";
  device.deviceId = "cpu";
  device.ordinal = 0;
  device.hostMemory = true;
  // Every AclStorageClass (armcomputeUtils.h): the INT32 / INT64 members are argmax/argmin's
  // S32 values and their declared index result (the acl.index_reduce rows below),
  // reduce_max/reduce_min's S32 values (acl.reduce), and gather/embedding_lookup's
  // INT32/INT64 tables (acl.index_read).
  device.storageTypes = aclStorageUnion(
      {AclStorageClass::FLOAT, AclStorageClass::BOOLEAN, AclStorageClass::INTEGER, AclStorageClass::MOVEMENT});
  device.apis = {{"acl.activation", 1},    {"acl.transcendental", 1}, {"acl.unary_math", 1},
                 {"acl.arithmetic", 1},    {"acl.comparison", 1},     {"acl.logical", 1},
                 {"acl.select", 1},        {"acl.reduce", 1},         {"acl.norm", 1},
                 {"acl.lrn", 1},           {"acl.pool", 1},           {"acl.convolution", 1},
                 {"acl.contract", 1},      {"acl.fill", 1},           {"acl.index_reduce", 1},
                 {"acl.index_read", 1},    {"acl.layout", 1},         {"acl.cast", 1},
                 {"acl.resample", 1}};
  return device;
}

std::vector<DelegatedOp> aclOps() {
  static AclActivationPrimitive activation;
  static AclUnaryMathPrimitive unaryMath;
  static AclArithmeticPrimitive arithmetic;
  static AclIdiomPrimitive idiom;
  static AclComparisonPrimitive comparison;
  static AclLogicalPrimitive logical;
  static AclReductionPrimitive reduction;
  static AclIndexReadPrimitive indexRead;
  static AclIndexReducePrimitive indexReduce;
  static AclNormPrimitive norm;
  static AclLrnPrimitive lrn;
  static AclPoolingPrimitive pooling;
  static AclConvolutionPrimitive convolution;
  static AclGemmPrimitive gemm;
  static AclFillPrimitive fill;
  static AclSelectPrimitive select;

  // One operand binding per storage type: the adapter that admits exactly that type (aclPrimitives.h).
  const auto bindingOf = [](DataType storage) { return OperandBinding{aclRepresentable(storage)}; };
  // The compute types the rows below take from the central policies: elementwise, comparison and resample rows
  // widen HALF and BFLOAT16 (WIDEN_HALF_BF16, RowDispatchSelect.cpp), normalization rows use DOUBLE_OR_FLOAT32
  // (NormContract.cpp), reductions use the native aggregate type (NATIVE_AGGREGATE, ReduceContract.cpp) and
  // GEMM-lowered rows use the matmul accumulator.
  const auto widened = [](DataType storage) {
    return kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  };
  const auto normAccumulator = [](DataType storage) {
    return kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  };
  const auto aggregate = [](DataType storage) {
    return kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::NATIVE_AGGREGATE);
  };
  const auto gemmAccumulator = [](DataType storage) {
    return kernelspec::matmulGemmAccumulator(storage, storage, storage);
  };

  std::vector<DelegatedOp> ops;

  // ── ELEMENTWISE/1, ACTIVATION body (relu.cpp, relu6.cpp, hardtanh.cpp,
  // clip_by_value.cpp, lrelu.cpp, tanh.cpp, exp.cpp, elu.cpp, sigmoid.cpp,
  // softplus.cpp -- all deleted) ────────────────────────────────────────────
  // One row per AclStorageClass::FLOAT storage for every activation below (the loop after the
  // last entry).
  struct ActivationRow {
    const char* api;
    const char* entry;
    EpilogueActivation activation;
    bool approximateTranscendental;
  };
  // Every row with approximateTranscendental = true (TANH, EXP, ELU, SIGMOID, SOFTPLUS, SILU, GELU_SIGMOID,
  // SWISH): delegated to ACL NEON by user ruling 2026-11-25. Accuracy is UNTESTED on the dev host (no ARM
  // runner) and no NEON evaluator bound is declared in TranscendentalUlpBounds.h. RELU/CLAMP/LEAKY_RELU are
  // exact through aclActivationFixup.
  std::vector<ActivationRow> activationRows;
  activationRows.push_back({"acl.activation", "acl_activation_relu", EpilogueActivation::RELU, false});
  activationRows.push_back({"acl.activation", "acl_activation_clamp", EpilogueActivation::CLAMP, false});
  activationRows.push_back({"acl.activation", "acl_activation_leaky_relu", EpilogueActivation::LEAKY_RELU, false});
  activationRows.push_back({"acl.activation", "acl_activation_tanh", EpilogueActivation::TANH, true});
  // thresholded_relu has no row: ACL has no THRESHOLDED_RELU ActivationFunction enumerator, so the
  // op would be a comparison and a select (two vendor calls for one op).
  activationRows.push_back({"acl.transcendental", "acl_exp_layer", EpilogueActivation::EXP, true});
  // elu.cpp/sigmoid.cpp/softplus.cpp -- deleted.
  activationRows.push_back({"acl.activation", "acl_activation_elu", EpilogueActivation::ELU, true});
  activationRows.push_back({"acl.activation", "acl_activation_sigmoid", EpilogueActivation::SIGMOID, true});
  activationRows.push_back({"acl.activation", "acl_activation_softplus", EpilogueActivation::SOFTPLUS, true});
  // silu.cpp/gelu.cpp -- deleted. Both route
  // through AclActivationPrimitive's SWISH(a=1)/SWISH(a=1.702) cases above instead of the sealed
  // KernelExpr lane those hand files used; see aclPrimitives.cpp's own comment on the pinned ACL
  // release's ActivationFunction::SWISH support and why GELU is admitted as GELU_SIGMOID, never
  // ACL's native (erf-form) GELU enumerator.
  activationRows.push_back({"acl.activation", "acl_activation_silu", EpilogueActivation::SILU, true});
  activationRows.push_back({"acl.activation", "acl_activation_gelu", EpilogueActivation::GELU_SIGMOID, true});
  // swish (generic runtime beta, "Swish"/"swish" -- KernelSpecFusedMembers.cpp): the same
  // ActivationFunction::SWISH enumerator SILU/GELU_SIGMOID above already use, now with a runtime
  // a=activationAlpha instead of a fixed 1/kFastGeluScaleF32 constant (AclActivationPrimitive's own
  // SWISH case).
  activationRows.push_back({"acl.activation", "acl_activation_swish", EpilogueActivation::SWISH, true});
  // hardsigmoid has no row: ACL has no HARD_SIGMOID ActivationFunction enumerator (pinned v25.04),
  // so the op would be LINEAR(a=0.2,b=0.5) then LU_BOUNDED_RELU(a=1,b=0), two vendor calls.
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    for (const ActivationRow& row : activationRows)
      ops.push_back(delegateUniform(kernelspec::elementwiseRegionMapping(row.api, row.entry, 1, storage, row.activation,
                                                                         row.approximateTranscendental),
                                    activation, values));
  }

  // ── ELEMENTWISE/1, UNARY_MATH body (square.cpp, log.cpp -- deleted) ──────
  // square reported as ExprOp::POW/exponent=2.0, not ExprOp::MUL (unified
  // with cube/reciprocal/rsqrt so `unary_op` alone never collides between idioms -- see
  // classifyUnaryMathDispatch's declaration comment, RowDispatch.h).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    ops.push_back(delegateUniform(
        kernelspec::unaryElementwiseMapping("acl.unary_math", "acl_square", 1, ExprOp::POW, storage, widened(storage),
                                            /*approximateTranscendental=*/false, /*exponent=*/2.0),
        unaryMath, values));
    // log (NELogLayer): delegated to ACL NEON by user ruling 2026-11-25. Accuracy is UNTESTED on the dev host
    // (no ARM runner) and no NEON evaluator bound is declared in TranscendentalUlpBounds.h.
    ops.push_back(delegateUniform(
        kernelspec::unaryElementwiseMapping("acl.unary_math", "acl_log", 1, ExprOp::LOG, storage, widened(storage),
                                            /*approximateTranscendental=*/true),
        unaryMath, values));
  }
  // boolean_not (logical_not.cpp, deleted): NELogicalNot, BOOL storage.
  // classifyUnaryMathDispatch's kDirectUnary set (RowDispatch.cpp, ADR-0159
  // Section 5 G18) already reports logical_not's bare ExprOp::NOT body under
  // this same ELEMENTWISE/1 UNARY_MATH shape -- correctly rounded, never
  // approximate. predicateSignature(1, KDT_BOOL) uses NATIVE_FLOAT compute
  // (doubleOrFloat32Accumulator(BOOL) == FLOAT32), matching normAccumulator(storage).
  for (DataType storage : aclStorage(AclStorageClass::BOOLEAN))
    ops.push_back(delegateUniform(
        kernelspec::unaryElementwiseMapping("acl.unary_math", "acl_not", 1, ExprOp::NOT, storage,
                                            normAccumulator(storage), /*approximateTranscendental=*/false),
        unaryMath, bindingOf(storage)));

  // ── ELEMENTWISE_BINARY/1, arithmetic (add.cpp, subtract.cpp, multiply.cpp,
  // divide.cpp, minimum.cpp, maximum.cpp, pow.cpp -- all deleted). FULL/FULL
  // placements only: none of the six hand files supported a broadcast
  // operand.
  const ElementwisePlacements fullFull{};  // FULL/FULL is the default
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    auto arithmeticRow = [&](const char* entry, ExprOp op, bool approx) {
      ops.push_back(delegate(
          kernelspec::binaryElementwiseMapping("acl.arithmetic", entry, 1, op, storage, widened(storage), storage,
                                               fullFull, approx),
          arithmetic, {values, values}, {values}));
    };
    arithmeticRow("acl_add", ExprOp::ADD, false);
    arithmeticRow("acl_subtract", ExprOp::SUB, false);
    arithmeticRow("acl_multiply", ExprOp::MUL, false);
    arithmeticRow("acl_divide", ExprOp::DIV, false);
    arithmeticRow("acl_minimum", ExprOp::MIN, false);
    arithmeticRow("acl_maximum", ExprOp::MAX, false);
    arithmeticRow("acl_pow", ExprOp::POW, /*approximateTranscendental=*/true);
  }

  // bias_add ("biasadd"): the same ADD case as acl_add above, through the same AclArithmeticPrimitive,
  // but FULL x BROADCAST (the bias operand aligned on the trailing/channel axis) instead of FULL x
  // FULL -- NEArithmeticAddition's own numpy-style broadcast (cross-checked against the SAME
  // channel-broadcast bias ACL's own GEMM/conv epilogue already relies on, AclGemmPrimitive /
  // AclConvolutionPrimitive). bias_add.cpp -- deleted; the sealed KernelExpr lane is no longer this
  // op's only ACL path.
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    ops.push_back(delegate(
        kernelspec::binaryElementwiseMapping("acl.arithmetic", "acl_biasadd", 1, ExprOp::ADD, storage, widened(storage),
                                             storage,
                                             ElementwisePlacements{kernelspec::ElementwisePlacement::FULL,
                                                                   kernelspec::ElementwisePlacement::BROADCAST},
                                             /*approximateTranscendental=*/false),
        arithmetic, {values, values}, {values}));
  }

  // ── ELEMENTWISE_BINARY/1, IDIOM (ADR-0159 G18 part 2): squaredsubtract
  // (NEElementwiseSquaredDiff) and prelu (NEPReluLayer; its x = +-0 and non-normal
  // edges are recomputed natively by aclPreluFixup). prelu registers both FULL/FULL
  // and FULL/BROADCAST (trailing/channel broadcast via NEPReluLayer's numpy-style
  // broadcast, mirroring acl_biasadd above).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    for (kernelspec::BinaryIdiom kind :
         {kernelspec::BinaryIdiom::SQUARED_DIFFERENCE, kernelspec::BinaryIdiom::PRELU}) {
      const char* entry = kind == kernelspec::BinaryIdiom::PRELU ? "acl_prelu" : "acl_squared_difference";
      ops.push_back(delegate(kernelspec::binaryIdiomMapping("acl.arithmetic", entry, 1, kind, storage, fullFull), idiom,
                             {values, values}, {values}));
    }
    ops.push_back(delegate(
        kernelspec::binaryIdiomMapping("acl.arithmetic", "acl_prelu_broadcast", 1, kernelspec::BinaryIdiom::PRELU,
                                       storage,
                                       ElementwisePlacements{kernelspec::ElementwisePlacement::FULL,
                                                             kernelspec::ElementwisePlacement::BROADCAST}),
        idiom, {values, values}, {values}));
  }

  // where ("select"): z = truth(c) ? x : y via NESelect (AclSelectPrimitive) -- AclStorageClass::FLOAT value
  // storage, AclStorageClass::BOOLEAN condition, FULL/FULL/FULL (identically shaped), the same TernarySelectRegion.h
  // mechanism oneDNN's own "select" row (onednnOps.cpp) already uses. where.cpp -- deleted; the
  // sealed KernelExpr lane is no longer this op's only ACL path. Every other condition storage
  // reaches NESelect through denseAs(BOOL), native's own truth conversion
  // (ternarySelectTruthConditionStorages), under its own entry since one (api, entry) carries one
  // binding set; the BOOLEAN adapter is not chained after it because every adapter admits the API operand.
  const kernelspec::TernarySelectPlacements selectPlacements{kernelspec::ElementwisePlacement::FULL,
                                                             kernelspec::ElementwisePlacement::FULL,
                                                             kernelspec::ElementwisePlacement::FULL};
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    for (DataType conditionStorage : aclStorage(AclStorageClass::BOOLEAN)) {
      ops.push_back(delegate(kernelspec::ternarySelectMapping("acl.select", "acl_select", 1, storage, conditionStorage,
                                                              selectPlacements),
                             select, {bindingOf(conditionStorage), values, values}, {values}));
      for (DataType condition : kernelspec::ternarySelectTruthConditionStorages())
        ops.push_back(delegate(kernelspec::ternarySelectMapping("acl.select", "acl_select_truth", 1, storage, condition,
                                                                selectPlacements),
                               select, {{kernelspec::denseAs(conditionStorage)}, values, values}, {values}));
    }
  }

  // ── ELEMENTWISE_BINARY/1, compare (greater.cpp, greater_equal.cpp,
  // less.cpp, less_equal.cpp, equals.cpp, not_equals.cpp -- all deleted).
  // AclStorageClass::FLOAT storage and compute, AclStorageClass::BOOLEAN result, FULL/FULL placements.
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    for (DataType result : aclStorage(AclStorageClass::BOOLEAN)) {
      auto compareRow = [&](const char* entry, ExprOp op) {
        ops.push_back(delegate(
            kernelspec::binaryElementwiseMapping("acl.comparison", entry, 1, op, storage, widened(storage), result,
                                                 fullFull),
            comparison, {values, values}, {bindingOf(result)}));
      };
      compareRow("acl_greater", ExprOp::CMP_GT);
      compareRow("acl_greater_equal", ExprOp::CMP_GE);
      compareRow("acl_less", ExprOp::CMP_LT);
      compareRow("acl_less_equal", ExprOp::CMP_LE);
      compareRow("acl_equals", ExprOp::CMP_EQ);
      compareRow("acl_not_equals", ExprOp::CMP_NE);
    }
  }

  // ── ELEMENTWISE_BINARY/1, logical (logical_and.cpp -> "boolean_and",
  // logical_or.cpp -> "boolean_or" -- both deleted). AclStorageClass::BOOLEAN storage throughout,
  // with NATIVE_FLOAT compute (normAccumulator(BOOL) == FLOAT32) matching binaryPredicateRow's predicateSignature.
  for (DataType storage : aclStorage(AclStorageClass::BOOLEAN)) {
    const OperandBinding values = bindingOf(storage);
    auto logicalRow = [&](const char* entry, ExprOp op) {
      ops.push_back(delegate(
          kernelspec::binaryElementwiseMapping("acl.logical", entry, 1, op, storage, normAccumulator(storage), storage,
                                               fullFull),
          logical, {values, values}, {values}));
    };
    logicalRow("acl_logical_and", ExprOp::AND);
    logicalRow("acl_logical_or", ExprOp::OR);
  }

  // ── REDUCE/1 (reduce_sum.cpp, reduce_mean.cpp, reduce_prod.cpp -- already
  // deleted when aclReduceDerived.cpp first derived them; re-registered here
  // unchanged on the composed builder).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_sum", 1, storage, aggregate(storage),
                                        ReduceMonoid::SUM, ReduceFinalizeShape::IDENTITY),
        reduction, values));
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_mean", 1, storage, aggregate(storage),
                                        ReduceMonoid::SUM, ReduceFinalizeShape::DIVIDE_BY_COUNT),
        reduction, values));
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_prod", 1, storage, aggregate(storage),
                                        ReduceMonoid::PROD, ReduceFinalizeShape::IDENTITY),
        reduction, values));
  }
  // reduce_max.cpp / reduce_min.cpp (deleted): NEReductionOperation(MAX/MIN),
  // single axis per call (AclReductionPrimitive::capability declines a multi-axis call rather
  // than chaining vendor calls). AclStorageClass::FLOAT and INTEGER (the "_s32" entries) --
  // NEReductionOperation.h's own doxygen table ("Valid data type configurations") lists
  // QASYMM8/QASYMM8_SIGNED/F16/S32/F32; QASYMM8(_SIGNED) is skipped (no zero-point/scale model
  // anywhere in this provider) and F16 is skipped (armcomputeUtils.h states why HALF is not in
  // the storage table).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_max", 1, storage, aggregate(storage),
                                        ReduceMonoid::MAX, ReduceFinalizeShape::IDENTITY),
        reduction, values));
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_min", 1, storage, aggregate(storage),
                                        ReduceMonoid::MIN, ReduceFinalizeShape::IDENTITY),
        reduction, values));
  }
  for (DataType storage : aclStorage(AclStorageClass::INTEGER)) {
    const OperandBinding values = {kernelspec::storageIn({storage})};
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_max_s32", 1, storage, aggregate(storage),
                                        ReduceMonoid::MAX, ReduceFinalizeShape::IDENTITY),
        reduction, values));
    ops.push_back(delegateUniform(
        kernelspec::reduceRegionMapping("acl.reduce", "acl_reduce_min_s32", 1, storage, aggregate(storage),
                                        ReduceMonoid::MIN, ReduceFinalizeShape::IDENTITY),
        reduction, values));
  }

  // ── INDEX_READ/1 (gather.cpp, embedding_lookup.cpp -- deleted) ───────────
  // No central OperandAdapter binding: AclIndexReadPrimitive::capability()
  // runs its own armOperandRejection over the resolved table/index operands
  // (gather.cpp's own FLOAT32-only check, widened to AclStorageClass::MOVEMENT),
  // mirroring onednnOps.cpp's identical no-binding registration for its own
  // INDEX_READ/1 row (oneDnnIndexReadPrimitive).
  ops.push_back(kernelspec::delegate(kernelspec::indexReadRegionMapping("acl.index_read", "acl_gather", 1),
                                     indexRead));

  // ── REDUCE/1 index output (ARGMAX/ARGMIN), ADR-0159 G16 ──────────────────
  // The ONLY ACL argmax/argmin path: argmax.cpp/argmin.cpp (Context-bound
  // runArmIndexReduction) are deleted, so eager and DSP calls both reach
  // AclIndexReducePrimitive through the derived helper. One row per (value
  // storage, declared index type): AclStorageClass::FLOAT and INTEGER values
  // (NEArgMinMaxLayer compares S32 directly), INT64 (the op default) and INT32
  // (dtype dArg) positions. The result is NEVER bound with the operand's adapter -- it is
  // an index, not a value: kernelspec::denseAs(INT32) makes the core present
  // ACL's own S32 positions and widen them into the op's declared type
  // (delegateUniform now refuses that mistake at registration).
  {
    const std::vector<OperandBinding> indexResult = {{kernelspec::denseAs(DataType::INT32)}};
    for (DataType indexType : {DataType::INT64, DataType::INT32}) {
      for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
        const std::vector<OperandBinding> values = {{kernelspec::storageIn({storage})}};
        ops.push_back(delegate(kernelspec::indexReduceRegionMapping("acl.index_reduce", "acl_argmax", 1, storage,
                                                                    ReduceMonoid::ARGMAX, indexType),
                               indexReduce, values, indexResult));
        ops.push_back(delegate(kernelspec::indexReduceRegionMapping("acl.index_reduce", "acl_argmin", 1, storage,
                                                                    ReduceMonoid::ARGMIN, indexType),
                               indexReduce, values, indexResult));
      }
      for (DataType storage : aclStorage(AclStorageClass::INTEGER)) {
        const std::vector<OperandBinding> values = {{kernelspec::storageIn({storage})}};
        ops.push_back(delegate(kernelspec::indexReduceRegionMapping("acl.index_reduce", "acl_argmax_s32", 1, storage,
                                                                    ReduceMonoid::ARGMAX, indexType),
                               indexReduce, values, indexResult));
        ops.push_back(delegate(kernelspec::indexReduceRegionMapping("acl.index_reduce", "acl_argmin_s32", 1, storage,
                                                                    ReduceMonoid::ARGMIN, indexType),
                               indexReduce, values, indexResult));
      }
    }
  }

  // ── NORM/1 (softmax.cpp, log_softmax.cpp, batchnorm.cpp -- already deleted when
  // aclNormDerived.cpp first derived them; re-registered here on the composed builder).
  // layer_norm and l2_normalize have no row: no single ACL function computes native's layer norm with
  // its gain and bias, and NEL2NormalizeLayer's x / sqrt(max(sum(x^2), eps)) is not native's
  // x / sqrt(sum(x^2) + eps), so each would be a chain of ACL functions.
  using NormKind = kernelspec::NormRegionKind;
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    const DataType accumulator = normAccumulator(storage);
    ops.push_back(delegateUniform(
        kernelspec::normRegionMapping("acl.norm", "acl_softmax", 1, NormKind::SOFTMAX, storage, accumulator, 0, 1),
        norm, values));
    ops.push_back(delegateUniform(
        kernelspec::normRegionMapping("acl.norm", "acl_log_softmax", 1, NormKind::LOG_SOFTMAX, storage, accumulator, 0,
                                      1),
        norm, values));
    // acl_batchnorm*: NEBatchNormalizationLayer's 1 / sqrt(var + eps) is the reciprocal-square-root ESTIMATE with
    // Newton steps on every fp32 path (ACL v25.04 batchnormalization/impl/NEON/fp32.cpp wrapper::vinvsqrt,
    // impl/SVE/fp32.cpp svrsqrte + svrsqrts, fuse_batch_normalization/generic/impl.h:109), not native's sqrt and
    // divide: approximate, delegated to ACL NEON by user ruling 2026-11-25 (accuracy UNTESTED, no NEON evaluator
    // bound declared); its structural edges are native (aclBatchnormTrusted, aclPrimitives.cpp).
    // Each operand-count arity (3 / 4 / 5 inputs) gets its own entry name, matching miopenOps.cpp and
    // DelegationBackend's shared-(api, entry) binding contract.
    ops.push_back(delegateUniform(
        kernelspec::normRegionMapping("acl.norm", "acl_batchnorm", 1, NormKind::BATCHNORM, storage, accumulator, 2, 1,
                                      /*approximate=*/true),
        norm, values));
    // Exactly one of gamma / beta (params 3): the call's affine_terms names which (BatchnormAffineTerms.h), and
    // NEBatchNormalizationLayer takes each of them optionally.
    ops.push_back(delegateUniform(
        kernelspec::normRegionMapping("acl.norm", "acl_batchnorm_one_term", 1, NormKind::BATCHNORM, storage,
                                      accumulator, 3, 1, /*approximate=*/true),
        norm, values));
    ops.push_back(delegateUniform(
        kernelspec::normRegionMapping("acl.norm", "acl_batchnorm_scale", 1, NormKind::BATCHNORM, storage, accumulator,
                                      4, 1, /*approximate=*/true),
        norm, values));
  }

  // ── NORM/1 LOCAL_RESPONSE (lrn.cpp's PLATFORM_IMPL(lrn, ENGINE_ARM) is
  // deleted; this one composed-backend row serves eager and DSP-compiled
  // calls alike, ADR-0159). ──
  for (DataType storage : aclStorage(AclStorageClass::FLOAT))
    ops.push_back(delegateUniform(
        kernelspec::lrnRegionMapping("acl.lrn", "acl_lrn", 1, storage, normAccumulator(storage)), lrn,
        bindingOf(storage)));

  // ── POOL/1 (avgpooling2d.cpp, maxpooling2d.cpp -- both deleted). Rank
  // pinned to 2 (ACL has no 3D pooling primitive, narrower than oneDNN's own
  // rank-0/projected MaxPool entry); dilations == 1 is pinned centrally by
  // windowRegionMapping for a rank-pinned tuple, matching the dH/dW == 1
  // PLATFORM_CHECK both hand files enforced.
  // A pool accumulates at its own storage precision and never widens (the central window
  // contract, RowDispatch.h), so each row's compute type is its storage type.
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    WindowRegionTuple maxPoolTuple{Expansion::MAX_POOL, "acl_maxpool2d", 1, 1,
                                   /*pool=*/true, /*average=*/false,
                                   /*backward=*/false, /*rank=*/2, 0};
    maxPoolTuple.storage = storage;
    maxPoolTuple.compute = storage;
    ops.push_back(delegateUniform(kernelspec::windowRegionMapping("acl.pool", maxPoolTuple), pooling, values));
    for (int includePad : {0, 1}) {
      WindowRegionTuple avgPoolTuple{Expansion::AVG_POOL, "acl_avgpool2d", 1, 1,
                                     /*pool=*/true, /*average=*/true,
                                     /*backward=*/false, /*rank=*/2, includePad};
      avgPoolTuple.storage = storage;
      avgPoolTuple.compute = storage;
      ops.push_back(delegateUniform(kernelspec::windowRegionMapping("acl.pool", avgPoolTuple), pooling, values));
    }
  }

  // ── CONVOLUTION/1 (conv2d.cpp, depthwise_conv2d.cpp, conv1d.cpp,
  // deconv2d.cpp -- all four deleted). `rank = 0` (unlike POOL/1's tuples
  // above, which pin rank = 2): a rank-pinned tuple also pins `dilations` to
  // all-1 centrally (windowRegionMapping's own `tuple.rank > 0` branch),
  // which would be wrong for conv2d/conv1d (both support dilation > 1 in
  // native; AclConvolutionPrimitive reads region.dilations dynamically).
  // `rank = 0` leaves spatial_rank unpinned for every one of the four ops.
  // depthwise_conv2d and deconv2d additionally set the explicit
  // `WindowDilation::UNIT` field (ADR-0159 Section 5 G15) below, pinning the
  // rank-independent `unit_dilation` attribute centrally; AclConvolutionPrimitive's
  // capability() carries no hand dilation check for either kind -- a dilated call's
  // `unit_dilation` attribute reads 0, resolveProgramRegionMapping (RowDispatch.cpp)
  // rejects the mapping on that constraint mismatch before capability() ever runs, and
  // this file's rows are the only ones registered for either entry, so the constraint
  // alone is the complete gate. conv2d/conv1d leave `dilation` at its ANY default: real
  // dilation > 1 must still resolve for them. Two tuples per op (inputs = 2 / 3): bias
  // is a normal CONVOLUTION/1 operand when given directly (inputs = 3); the
  // bias-free row (inputs = 2) runs the convolution alone.
  // Every operand (input, weights, bias when present, output) is one AclStorageClass::FLOAT
  // storage -- delegateUniform (every slot gets the same binding), exactly like POOL/1
  // above, rather than hand-listing a 2- or 3-element vector per row.
  //
  // DelegatedOps sharing one (api, entry) must bind identical operand counts
  // (DelegationBackend.h's own registration contract), so the 3-operand
  // (direct bias) tuple gets its own "..._bias" entry rather than sharing the
  // 2-operand entry -- AclConvolutionPrimitive's capability()/run() treat
  // "acl_X" and "acl_X_bias" as the same conv kind.
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    // Convolution lowers to im2col + GEMM: its compute type is the matmul accumulator.
    const DataType compute = gemmAccumulator(storage);
    for (const char* suffix : {"", "_bias"}) {
      const int inputs = suffix[0] == '\0' ? 2 : 3;
      ops.push_back(delegateUniform(
          kernelspec::windowRegionMapping("acl.convolution",
                                          WindowRegionTuple{Expansion::CONV_IM2COL_GEMM,
                                                            ("acl_conv2d" + std::string(suffix)).c_str(), inputs, 1,
                                                            /*pool=*/false, /*average=*/false, /*backward=*/false,
                                                            /*rank=*/0, 0, storage, compute}),
          convolution, values));
      // depthwise_conv2d: rank-0, but UNIT dilation only (ADR-0159 Section 5
      // G15) -- a named local since positional aggregate init cannot also set
      // a field by name in the same brace-init. `depthwiseEntry` is itself a
      // named local (not a temporary's .c_str()) so its buffer stays valid
      // across the two statements below, through the windowRegionMapping call
      // that copies it into the mapping's own std::string entry.
      const std::string depthwiseEntry = "acl_depthwise_conv2d" + std::string(suffix);
      WindowRegionTuple depthwiseTuple{Expansion::DEPTHWISE_IM2COL_GEMM, depthwiseEntry.c_str(), inputs, 1,
                                       /*pool=*/false, /*average=*/false, /*backward=*/false, /*rank=*/0, 0,
                                       storage, compute};
      depthwiseTuple.dilation = WindowDilation::UNIT;
      ops.push_back(
          delegateUniform(kernelspec::windowRegionMapping("acl.convolution", depthwiseTuple), convolution, values));
      ops.push_back(delegateUniform(
          kernelspec::windowRegionMapping("acl.convolution",
                                          WindowRegionTuple{Expansion::CONV_IM2COL_GEMM,
                                                            ("acl_conv1d" + std::string(suffix)).c_str(), inputs, 1,
                                                            /*pool=*/false, /*average=*/false, /*backward=*/false,
                                                            /*rank=*/0, 0, storage, compute}),
          convolution, values));
      // deconv2d: same UNIT-dilation-only treatment as depthwise_conv2d above,
      // and the same named-local-string lifetime reasoning.
      const std::string deconvEntry = "acl_deconv2d" + std::string(suffix);
      WindowRegionTuple deconvTuple{Expansion::DECONV_GEMM_COL2IM, deconvEntry.c_str(), inputs, 1,
                                    /*pool=*/false, /*average=*/false, /*backward=*/false, /*rank=*/0, 0,
                                    storage, compute};
      deconvTuple.dilation = WindowDilation::UNIT;
      ops.push_back(
          delegateUniform(kernelspec::windowRegionMapping("acl.convolution", deconvTuple), convolution, values));
    }
  }

  // ── CONTRACT/1 (matmul.cpp -- deleted). Plain, untransposed, zero-beta GEMM
  // only -- exactly armPlainMatmul's own restriction. eagerContractMapping is
  // the EAGER-dispatch counterpart of denseContractMapping (which matches only
  // the compiled graph lanes' resolveContractRegions presentation -- an eager
  // DelegatedOp built from it could never resolve); transposes=false pins
  // transpose = {0, 0}, so no transposedLastTwo adapter is needed here. This
  // is NOT rank-2-only: the central `contract_presentation` fold reshapes a
  // rank>2 operand before this row's own bindings ever run, same as the
  // header comment above. The bias-fused case (xw_plus_b's own shape) is the
  // CONTRACT_EPILOGUE/1 rows immediately below, not this row.
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    ops.push_back(delegate(
        kernelspec::eagerContractMapping("acl.contract", "acl_matmul", 1, storage, gemmAccumulator(storage),
                                         /*transposes=*/false),
        gemm, {values, values}, {values}));
  }

  // ── CONTRACT_EPILOGUE/1 (matmul + fused bias / bias + activation). Same
  // AclGemmPrimitive instance as the plain row above: the region's own epilogue is NEGEMM's own C
  // operand + GEMMInfo's fused ActivationLayerInfo in the one NEGEMM call, and each row's
  // DelegatedOp::epilogue (armGemmEpilogueProfile()) is what the central admission checks every
  // member of that epilogue against. xw_plus_b.cpp is DELETED: the
  // `contract_presentation` fold reshapes a rank>2 `x` the same way native xw_plus_b does, the
  // untransposed weight is NEGEMM + the BIAS family, and the transposed weight is the hand file's own
  // NEFullyConnectedLayer(transpose_weights) call, now AclGemmPrimitive's runFullyConnected
  // (AclDerivedDelegationParityTest covers both weight layouts).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    for (auto& row : aclGemmEpilogueRows(storage)) {
      DelegatedOp op = row.operands.size() == 3
                           ? delegate(std::move(row), gemm, {values, values, {kernelspec::denseC()}}, {values})
                           : delegate(std::move(row), gemm, {values, values}, {values});
      op.epilogue = &armGemmEpilogueProfile();
      ops.push_back(std::move(op));
    }
  }

  // ── LAYOUT/1 (ADR-0159 Section 3j; additive; aclLayoutPrimitives.h).
  // concat.cpp/split.cpp/unstack.cpp/transpose.cpp/squeeze.cpp/flatten.cpp/
  // broadcast_to.cpp/tile.cpp are DELETED -- these rows are their only
  // (descriptorHash, ENGINE_ARM) registration now. stack.cpp/pad.cpp/
  // reverse.cpp followed the same path once RowDispatch.cpp's fix landed
  // their central attributes (see aclLayoutPrimitives.h's updated doc
  // comment).
  // The layout rows that read AclStorageClass::FLOAT: one row per storage type of the class.
  const auto floatLayoutRow = [&](const auto& mappingOf) {
    for (DataType storage : aclStorage(AclStorageClass::FLOAT))
      ops.push_back(delegate(mappingOf(storage), aclLayoutPrimitive()));
  };
  floatLayoutRow([](DataType storage) {
    return kernelspec::concatLayoutMapping("acl.layout", "acl_concat", 1, storage);
  });
  floatLayoutRow([](DataType storage) {
    return kernelspec::splitLikeLayoutMapping("acl.layout", "acl_split", 1, storage, kernelspec::LayoutExpansion::SPLIT);
  });
  // unstack.cpp: identical NESplit body to SPLIT (the contract's outputs are
  // already the squeezed shape), so it shares splitLikeLayoutMapping.
  floatLayoutRow([](DataType storage) {
    return kernelspec::splitLikeLayoutMapping("acl.layout", "acl_unstack", 1, storage,
                                              kernelspec::LayoutExpansion::UNSTACK);
  });
  // transpose.cpp: NEPermute. permute.cpp has no ACL hand file today (the
  // generic op serves it), so only TRANSPOSE is registered.
  floatLayoutRow([](DataType storage) {
    return kernelspec::permuteLayoutMapping("acl.layout", "acl_transpose", 1, storage,
                                            kernelspec::LayoutExpansion::TRANSPOSE);
  });
  // squeeze.cpp and flatten.cpp: one NEReshapeLayer flat-copy row serves
  // both hand files, exactly as onednnLayoutPrimitives.cpp's RESHAPE row does.
  floatLayoutRow([](DataType storage) {
    return kernelspec::flatCopyLayoutMapping("acl.layout", "acl_squeeze", 1, storage,
                                             kernelspec::LayoutExpansion::RESHAPE);
  });
  floatLayoutRow([](DataType storage) {
    return kernelspec::flatCopyLayoutMapping("acl.layout", "acl_flatten", 1, storage,
                                             kernelspec::LayoutExpansion::RESHAPE);
  });
  // reshape.cpp and expand_dims.cpp (deleted): the same NEReshapeLayer flat-copy row squeeze.cpp
  // and flatten.cpp already share. These two were excluded from this builder only because
  // onednnLayoutPrimitives.cpp's own sibling row was dead code on oneDNN (its hand reshape.cpp/
  // expand_dims.cpp PLATFORM_CHECK always declined, so oneDNN never ported a working RESHAPE row
  // for them) -- that is a oneDNN-specific fact about a different hand file, not a restriction on
  // LayoutExpansion::RESHAPE or on this builder, and ACL's own deleted reshape.cpp/expand_dims.cpp
  // PLATFORM_CHECKs admitted calls the same way squeeze.cpp's and flatten.cpp's already did.
  // AclLayoutPrimitive::run()'s existing DSP-view early return (input->dataBuffer() ==
  // output->dataBuffer(), above) already declines back to a materialized view with no copy --
  // the exact per-call decline this file's own header comment said a derived mapping could never
  // have; it already exists and every RESHAPE row, including these two, now uses it. Widened
  // beyond the FLOAT32-only admission every one of these hand files shared (aclLayoutPrimitives.cpp's
  // capability() RESHAPE branch, widened in the same change) to AclStorageClass::MOVEMENT.
  for (DataType storage : aclStorage(AclStorageClass::MOVEMENT)) {
    ops.push_back(delegate(kernelspec::flatCopyLayoutMapping("acl.layout", "acl_reshape", 1, storage,
                                                             kernelspec::LayoutExpansion::RESHAPE),
                           aclLayoutPrimitive()));
    ops.push_back(delegate(kernelspec::flatCopyLayoutMapping("acl.layout", "acl_expand_dims", 1, storage,
                                                             kernelspec::LayoutExpansion::RESHAPE),
                           aclLayoutPrimitive()));
    // identity/stop_gradient (identity.cpp, deleted) and assign (copy.cpp, deleted below): CAST/1,
    // from == to. Both rows are category(IDENTITY) with a bare g.input(N) body
    // (KernelSpecOpTable.cpp), so RowDispatchSelect.cpp's metaForwardedInput/describeCast already
    // routes every call through RowProgramKind::CAST, never RowProgramKind::LAYOUT; LayoutExpansion
    // has no COPY value (removed: no row ever set one), so there is no LAYOUT/1 registration here.
    // aclCastPrimitive() runs the same NECopy copyRun() the RESHAPE rows above use through
    // AclLayoutPrimitive; CAST/1 never carries a genuine dtype-changing pair for these rows
    // (every IDENTITY-category signature in KernelSpecBuiltinRegistration.h binds every operand
    // of one call to one shared storage type), so only the from == to pair is registered -- a
    // measured decline of NECast/NEDepthConvertLayer, not an oversight: there is no (from, to)
    // with from != to for identity/stop_gradient/assign to ever resolve against.
    ops.push_back(delegate(kernelspec::castDelegateMapping("acl.cast", "acl_cast_identity", 1, storage, storage),
                           aclCastPrimitive()));
  }
  // broadcast_to.cpp and tile.cpp: NETile with shape-derived Multiples (no
  // new central attribute -- see shapeRatioLayoutMapping's doc comment).
  floatLayoutRow([](DataType storage) {
    return kernelspec::shapeRatioLayoutMapping("acl.layout", "acl_broadcast_to", 1, storage,
                                               kernelspec::LayoutExpansion::BROADCAST);
  });
  floatLayoutRow([](DataType storage) {
    return kernelspec::shapeRatioLayoutMapping("acl.layout", "acl_tile", 1, storage,
                                               kernelspec::LayoutExpansion::TILE);
  });
  // stack.cpp: NEStackLayer, variadicOperands like CONCAT (RowDispatch.cpp's
  // concatLike fix). pad.cpp: NEPadLayer, every arm_compute::PaddingMode
  // (CONSTANT/REFLECT/SYMMETRIC); declines a runtime pad_value_input or
  // mirror_pad's padLinear branch (aclLayoutPrimitives.cpp's capability()).
  // reverse.cpp: NEReverse over every axis in one call; declines a runtime
  // axes_input.
  floatLayoutRow([](DataType storage) { return kernelspec::stackLayoutMapping("acl.layout", "acl_stack", 1, storage); });
  floatLayoutRow([](DataType storage) { return kernelspec::padLayoutMapping("acl.layout", "acl_pad", 1, storage); });
  floatLayoutRow(
      [](DataType storage) { return kernelspec::reverseLayoutMapping("acl.layout", "acl_reverse", 1, storage); });
  // slice.cpp and strided_slice.cpp share one row: LayoutContract.cpp already resolves both
  // argument conventions into the identical sliceBegin/sliceEnd/sliceStride/sliceOutputAxis
  // per-axis form (masks folded in), so the ACL primitive dispatches on the resolved values
  // (NESlice when unit-stride and no shrink axis, NEStridedSlice otherwise), never on which op
  // name produced the call -- the same op-name-agnostic pattern CONCAT/SPLIT already use.
  // Declines a new axis (no NESlice/NEStridedSlice form inserts a dimension) and rank > 4
  // (both ACL functions' own documented limit).
  floatLayoutRow([](DataType storage) { return kernelspec::sliceLayoutMapping("acl.layout", "acl_slice", 1, storage); });
  floatLayoutRow(
      [](DataType storage) { return kernelspec::sliceLayoutMapping("acl.layout", "acl_strided_slice", 1, storage); });

  // ── FILL/1 (fill.cpp -- deleted).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT))
    ops.push_back(delegate(fillRegionMapping("acl.fill", "acl_fill", 1, storage), fill, {}, {bindingOf(storage)}));

  // ── RESAMPLE/1 NEAREST (resize_nearest.cpp -- deleted). NEScale NEAREST_NEIGHBOR,
  // admitted only where its nearest index equals the op's on every output index (aclResamplePrimitives.h).
  // The image and the output are both AclStorageClass::FLOAT storage (aclResamplePrimitives.cpp's operand rule).
  for (DataType storage : aclStorage(AclStorageClass::FLOAT)) {
    const OperandBinding values = bindingOf(storage);
    ops.push_back(delegate(kernelspec::resampleRegionMapping("acl.resample", "acl_scale_nearest", 1, storage,
                                                             widened(storage),
                                                             kernelspec::ResizeProgramKind::NEAREST),
                           aclResamplePrimitive(), {values}, {values}));
  }

  // Every ACL row that declares approximateTranscendental (the TANH / EXP / ELU / SIGMOID / SOFTPLUS / SILU /
  // GELU_SIGMOID / SWISH activations, acl_log, acl_pow, acl_softmax / acl_log_softmax, acl_lrn, acl_batchnorm) evaluates its transcendental
  // leaves with ACL's own NEON kernels. Delegated to ACL NEON by user ruling 2026-11-25. Accuracy is UNTESTED on
  // the dev host (no ARM runner) and no NEON evaluator bound is declared in TranscendentalUlpBounds.h. The
  // evaluator states exactly that to the census (COVERAGE_DELEGATION_UNTESTED, KernelSpecConsistency.cpp), in
  // place of the shared compositions' bound, which ACL never runs. A report fact, never an admission input.
  for (DelegatedOp& op : ops)
    if (op.mapping.approximateTranscendental)
      op.mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::ACL_NEON;

  return ops;
}

[[maybe_unused]] const bool aclBackendRegistered =
    kernelspec::registerDelegationBackendProvider("ACL", samediff::Engine::ENGINE_ARM, &aclDevice, &aclOps);

}  // namespace
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
