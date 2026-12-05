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
// ADR-0159: the MIOpen composed delegation backend (DelegationBackend.h,
// Section 3a). Replaces the DerivedDelegationHelper table that used to live
// in the now-deleted activationsDerived.cpp (ELEMENTWISE/1: relu,
// clipped_relu, sigmoid, tanh) and the comment-only activations.cpp (its
// code had already moved to activationsDerived.cpp before this pass; see
// that file's own history note, folded into this header) with ONE
// registerDelegationBackendProvider call over a DelegatedOp list built from
// miopenPrimitives.h's primitive singletons.
//
// MIOpen has no reduce / op-tensor / biasadd eager helpers in this tree
// (unlike cuDNN), so REDUCE/1 and ELEMENTWISE_BINARY/1 have nothing to
// convert here.
//
// Regions covered here: ELEMENTWISE/1 (relu/clipped_relu/sigmoid/tanh
// forward), NORM/1 (batchnorm forward -- batchnorm.cpp DELETED --,
// softmax_bp -- softmax_bp PLATFORM_IMPL/PLATFORM_CHECK removed from softmax.cpp --, and
// log_softmax_bp (softmax.cpp's hand
// PLATFORM_IMPL/PLATFORM_CHECK(log_softmax_bp, ENGINE_ZLUDA_AMD) deleted --
// NormRegionKind::LOG_SOFTMAX_BP's NORM/1 operand order is confirmed by
// NormRegion.cpp's own LOG_SOFTMAX_BP special case in projectNormRegion/
// normRegionMapping: operands are (x, gradO) only, never a caller-supplied
// forward output, because logSoftmaxBpProgram recomputes s = softmax(x)
// itself; see logSoftmaxBpMIOpen in miopenPrimitives.h/.cpp, which runs
// MIOpen's own forward softmax before the shared softmaxBpMIOpen -- the
// deleted hand file instead read the op's third ("softmaxOut") operand
// directly, which the central contract documents as dead/unreliable)),
// POOL/1 (max/avg pooling 2d/3d, forward and backward -- pooling.cpp
// DELETED).
//
// Also covers CONVOLUTION/1 (conv2d/conv2d_bp, conv3dnew/conv3dnew_bp,
// forward AND backward, {FLOAT32, HALF} -- MiopenConvolutionPrimitive in
// miopenPrimitives.h/.cpp). Padding is no longer symmetric-only: kernelspec::
// windowPadAdapter(), bound to this row's data input and data-gradient
// output slots, bakes both the asymmetric-SAME trailing remainder (padsEnd >
// padsBegin) and, per the ADR-0159 concept review, the
// CAUSAL front deficit (padsBegin > padsEnd) into a zero-padded scratch copy
// via WindowRegion::windowPadFrontExtra/windowPadTrailingExtra;
// miopenConvGeometryFromRegion's own descriptor pad argument reads
// WindowRegion::windowPadBase(i) (= min(padsBegin[i], padsEnd[i])) to match.
// This superseded the standalone, long-dead miopenCausalPrePad helper
// (miopenUtils.h, deleted the same pass -- confirmed via repo-wide grep to
// have had no call sites at all; conv2d.cpp/conv3d.cpp, the hand files this
// comment used to say still served CAUSAL, had already been deleted in an
// earlier pass, which is WHY miopenCausalPrePad had no callers left).
//
// softmax forward and log_softmax forward are NORM/1 rows (miopenNormRows below; MIOpen's
// non-finite-row difference from the central softmax policy is a parity tolerance, never a
// decline). depthwise_conv2d forward and backward ARE
// converted since (G19, miopenDepthwiseConvolutionRows below). No hand
// PLATFORM_IMPL remains in this directory; miopenUtils.h no longer declares
// any DECLARE_PLATFORM(..., ENGINE_ZLUDA_AMD) helper.
//

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenPrimitives.h"

#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/RowDispatch.h>
#include <ops/declarable/PlatformHelperProviders.h>

namespace sd {
namespace ops {
namespace platforms {
namespace {

MiopenActivationPrimitive& miopenActivationPrimitive() {
  static MiopenActivationPrimitive primitive;
  return primitive;
}
MiopenNormPrimitive& miopenNormPrimitive() {
  static MiopenNormPrimitive primitive;
  return primitive;
}
MiopenLrnPrimitive& miopenLrnPrimitive() {
  static MiopenLrnPrimitive primitive;
  return primitive;
}
MiopenLrnBackwardPrimitive& miopenLrnBackwardPrimitive() {
  static MiopenLrnBackwardPrimitive primitive;
  return primitive;
}
MiopenPoolingPrimitive& miopenPoolingPrimitive() {
  static MiopenPoolingPrimitive primitive;
  return primitive;
}
MiopenConvolutionPrimitive& miopenConvolutionPrimitive() {
  static MiopenConvolutionPrimitive primitive;
  return primitive;
}

// ELEMENTWISE/1: one entry per (vendor entry point, storage dtype). RELU and
// CLIPPEDRELU need no numerics permission; LOGISTIC (SIGMOID) and TANH are
// approximate-transcendental, exactly mirroring the deleted
// activationsDerived.cpp table.
std::vector<kernelspec::DelegatedOp> miopenElementwiseRows() {
  using kernelspec::delegate;
  using kernelspec::elementwiseRegionMapping;
  using kernelspec::EpilogueActivation;
  auto& primitive = miopenActivationPrimitive();
  struct Activation {
    const char* entry;
    EpilogueActivation activation;
    bool approximateTranscendental;
  };
  const std::vector<Activation> activations = {
      {"miopenActivationRELU", EpilogueActivation::RELU, false},
      {"miopenActivationCLIPPEDRELU", EpilogueActivation::CLAMP, false},
      {"miopenActivationLOGISTIC", EpilogueActivation::SIGMOID, true},
      {"miopenActivationTANH", EpilogueActivation::TANH, true},
  };
  std::vector<kernelspec::DelegatedOp> rows;
  for (const Activation& row : activations)
    for (DataType storage : miopenFamilyStorage(MiopenFamily::ACTIVATION))
      rows.push_back(delegate(elementwiseRegionMapping("miopen.elementwise", row.entry, 1, storage, row.activation,
                                                      row.approximateTranscendental),
                              primitive));
  return rows;
}

// NORM/1: forward BATCHNORM (params 2: mean, variance; params 4: mean,
// variance, gamma, beta), SOFTMAX / LOG_SOFTMAX forward (params 0), SOFTMAX_BP (params 2: gradO, s)
// and LOG_SOFTMAX_BP. There is no
// BATCHNORM_BP row: the vendor result alone lacks the op's supplied-mean term (miopenPrimitives.h,
// MiopenNormPrimitive). One row per MiopenFamily::NORM storage,
// each with the central DOUBLE_OR_FLOAT32 accumulator; MiopenNormPrimitive::capability checks
// the data and moment operands as two separate uniform-dtype groups.
std::vector<kernelspec::DelegatedOp> miopenNormRows() {
  using kernelspec::delegate;
  using kernelspec::normRegionMapping;
  using kernelspec::NormRegionKind;
  auto& primitive = miopenNormPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  // A NORM row's compute_type is the contract accumulator (RowDispatchSelect.cpp binds
  // d.norm.accumulatorType), floatAccumulatorOf(storage, DOUBLE_OR_FLOAT32): FLOAT32 for every MiopenFamily::NORM
  // storage, as cudnnNormRows registers HALF -> FLOAT32. A HALF/BFLOAT16 row pinned to its own storage as the
  // accumulator never matched a call.
  for (DataType storage : miopenFamilyStorage(MiopenFamily::NORM)) {
    const DataType kAccumulator =
        kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_batchnorm", 1, NormRegionKind::BATCHNORM,
                                              storage, kAccumulator, /*params=*/2, /*outputs=*/1),
                            primitive));
    // Exactly one of gamma / beta: the call's affine_terms names which (BatchnormAffineTerms.h).
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_batchnorm_one_term", 1,
                                              NormRegionKind::BATCHNORM, storage, kAccumulator, /*params=*/3,
                                              /*outputs=*/1),
                            primitive));
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_batchnorm_scale", 1, NormRegionKind::BATCHNORM,
                                              storage, kAccumulator, /*params=*/4, /*outputs=*/1),
                            primitive));
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_softmax", 1, NormRegionKind::SOFTMAX, storage,
                                              kAccumulator, /*params=*/0, /*outputs=*/1),
                            primitive));
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_log_softmax", 1, NormRegionKind::LOG_SOFTMAX,
                                              storage, kAccumulator, /*params=*/0, /*outputs=*/1),
                            primitive));
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_softmax_bp", 1, NormRegionKind::SOFTMAX_BP,
                                              storage, kAccumulator, /*params=*/2, /*outputs=*/1),
                            primitive));
    // LOG_SOFTMAX_BP: params=1 (not 2) -- normRegionMapping/NormRegion.cpp's own LOG_SOFTMAX_BP
    // special case caps operands at (x, gradO); the native op's third ("softmaxOut") operand is
    // dead and withheld from every vendor mapping regardless of what `params` requests (see
    // MiopenNormPrimitive::capability/run's LOG_SOFTMAX_BP case and logSoftmaxBpMIOpen's comment).
    rows.push_back(delegate(normRegionMapping("miopen.norm", "miopen_log_softmax_bp", 1,
                                              NormRegionKind::LOG_SOFTMAX_BP, storage, kAccumulator, /*params=*/1,
                                              /*outputs=*/1),
                            primitive));
  }
  return rows;
}

// NORM/1 LOCAL_RESPONSE and LOCAL_RESPONSE_BP (ADR-0159): lrn
// and lrn_bp over miopen_bridge::lrnForward / lrnBackward. There was no
// MIOpen LRN path at all before this -- no hand file, eager or otherwise --
// so this is the entire MIOpen LRN delegation, not a conversion. The compute
// type is the NORM contract's accumulator (FLOAT32 for HALF/BFLOAT16 storage,
// NormContract.cpp's floatAccumulatorOf), which the projection pins as
// compute_type; a storage==compute HALF/BFLOAT16 row would never resolve.
std::vector<kernelspec::DelegatedOp> miopenLrnRows() {
  using kernelspec::delegate;
  using kernelspec::lrnBackwardRegionMapping;
  using kernelspec::lrnRegionMapping;
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : miopenFamilyStorage(MiopenFamily::LRN)) {
    const DataType compute =
        kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
    rows.push_back(delegate(lrnRegionMapping("miopen.norm", "miopen_lrn", 1, storage, compute), miopenLrnPrimitive()));
    rows.push_back(delegate(lrnBackwardRegionMapping("miopen.norm", "miopen_lrn_bp", 1, storage, compute),
                            miopenLrnBackwardPrimitive()));
  }
  return rows;
}

// POOL/1: MAX_POOL/MAX_POOL_BP are rank-unpinned (MIOpen's PoolingND has no
// 3D primitive the way AVG_POOL below gets per spatial rank); unlike
// cudnnPoolRows (which pins rank for every entry, including MAX_POOL, as its
// own fix for this exact gap), these two instead set the new explicit
// `WindowDilation::UNIT` field (ADR-0159 Section 5 G15) so the central
// `unit_dilation` attribute declines a non-unit dilation call instead of
// silently admitting one. miopenPrimitives.cpp's own hand capability() used
// to restate the SAME dilation == 1 restriction as defense in depth
// (`region.dilations[i] != 1`); deleted (ADR-0159 line 3157, coordinator
// review) once confirmed unreachable with a non-unit dilation --
// AVG_POOL/AVG_POOL_BP's fixed rank>0 tuples pin the SAME `dilations`
// constraint to all-1s independently, so no MIOpen pooling row of any kind
// can resolve a non-unit-dilation call. AVG_POOL/AVG_POOL_BP per spatial rank and exclude_pad literal.
// Looped over {FLOAT32, HALF, BFLOAT16, DOUBLE} via `.storage`/`.compute` (windowRegionMapping's
// dtype parameters, ADR-0155 Section 1 -- the prior "windowRegionMapping has no dtype parameter"
// rationale for a FLOAT32-only row was stale: the field has existed since that ADR and
// miopenConvolutionRows above already uses it): storage == compute for every entry (a pool
// accumulates at its own storage precision, never widens, matching RowDispatch.cpp's own
// windowRegionMapping doc on pool tuples). This only makes the row MATCH at dispatch time;
// MiopenPoolingPrimitive::capability() still runs its own per-call dtype/probe gate
// (miopenPoolingBflat16Usable/miopenPoolingDoubleUsable for BFLOAT16/DOUBLE, average
// FLOAT32/BFLOAT16/DOUBLE, max FLOAT32/HALF/BFLOAT16/DOUBLE) and declines whatever that gate
// rejects, so widening the row here cannot admit a call the primitive itself would refuse.
std::vector<kernelspec::DelegatedOp> miopenPoolRows() {
  using kernelspec::delegate;
  using kernelspec::windowRegionMapping;
  using kernelspec::WindowDilation;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = miopenPoolingPrimitive();
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType dtype : miopenFamilyStorage(MiopenFamily::POOLING)) {
    WindowRegionTuple maxPoolTuple{Expansion::MAX_POOL, "miopen_pooling_max", 1, 1, true, false, false, 0, 0};
    maxPoolTuple.dilation = WindowDilation::UNIT;
    maxPoolTuple.storage = dtype;
    maxPoolTuple.compute = dtype;
    rows.push_back(delegate(windowRegionMapping("miopen.pool", maxPoolTuple), primitive));
    WindowRegionTuple maxPoolBpTuple{Expansion::MAX_POOL_BP, "miopen_pooling_max_bp", 2, 1, true, false, true, 0, 0};
    maxPoolBpTuple.dilation = WindowDilation::UNIT;
    maxPoolBpTuple.storage = dtype;
    maxPoolBpTuple.compute = dtype;
    rows.push_back(delegate(windowRegionMapping("miopen.pool", maxPoolBpTuple), primitive));
    for (int rank : {2, 3}) {
      for (int includePad : {0, 1}) {
        WindowRegionTuple avgTuple{Expansion::AVG_POOL, "miopen_pooling_avg", 1, 1, true, true, false, rank,
                                   includePad};
        avgTuple.storage = dtype;
        avgTuple.compute = dtype;
        rows.push_back(delegate(windowRegionMapping("miopen.pool", avgTuple), primitive));
        WindowRegionTuple avgBpTuple{Expansion::AVG_POOL_BP, "miopen_pooling_avg_bp", 2, 1, true, true, true, rank,
                                     includePad};
        avgBpTuple.storage = dtype;
        avgBpTuple.compute = dtype;
        rows.push_back(delegate(windowRegionMapping("miopen.pool", avgBpTuple), primitive));
      }
    }
  }
  return rows;
}

// CONVOLUTION/1 (forward AND backward): conv2d/conv2d_bp, conv3dnew/conv3dnew_bp.
// depthwise_conv2d has its own rows (miopenDepthwiseConvolutionRows below). The weight role needs no adapter here (unlike
// cuDNN's row, cudnnOps.cu): MiopenConvolutionPrimitive::capability()/run() already consume
// kernelspec::windowWeights() directly (miopenPrimitives.cpp's own miopenConvWeightsOrder),
// since MIOpen's own API accepts an arbitrary weightsOrder with no physical copy needed.
// The data role (and, for backward, the matching data-gradient output) IS bound to
// kernelspec::windowPadAdapter() (ADR-0159): it bakes the common
// asymmetric-SAME trailing-pad remainder into a zero-padded scratch copy, so
// MiopenConvolutionPrimitive::capability() serves both the asymmetric-SAME remainder and the
// CAUSAL front deficit through the same adapter (see the file header above). The hand-written
// conv2d.cpp/conv3d.cpp files and their miopenCausalPrePad helper are deleted.
// One row per MiopenFamily::CONVOLUTION storage (MiopenConvolutionPrimitive::capability's own dtype gate):
// FLOAT32/HALF are unconditionally admitted; BFLOAT16 and DOUBLE are each probed per call against
// MIOpen's own solver database (miopenConvBflat16Usable/miopenConvDoubleUsable,
// miopen_bridge::convolutionSolverUsable -- miopenConvolution*GetSolutionCount) rather than
// assumed, since no MIOpen release guarantees a solver for every shape. The installed ROCm
// miopen.h's miopenDataType_t has a real miopenDouble = 6 enumerator ("Partially supported"), so
// the probe -- not a source-level assumption of no admission path -- is the correct predicate for
// it, exactly like BFLOAT16. FLOAT32/HALF/BFLOAT16 accumulate in FLOAT32 (native's im2col GEMM
// accumulator for float/half/bfloat16 storage, kernelspec::matmulGemmAccumulator, and MIOpen's own
// for f16/bf16); DOUBLE accumulates in DOUBLE (matmulGemmAccumulator passes DOUBLE storage through
// unchanged -- only HALF/BFLOAT16 widen to FLOAT32). Each row's `compute` is that same function of its
// storage, so the dispatch-matching `compute_type` constraint agrees with what the contract computes.
std::vector<kernelspec::DelegatedOp> miopenConvolutionRows() {
  using kernelspec::delegate;
  using kernelspec::windowPadAdapter;
  using kernelspec::windowRegionMapping;
  using kernelspec::OperandBinding;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = miopenConvolutionPrimitive();
  const OperandBinding padBinding = {windowPadAdapter()};
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType dtype : miopenFamilyStorage(MiopenFamily::CONVOLUTION)) {
    const DataType computeType = kernelspec::matmulGemmAccumulator(dtype, dtype, dtype);
    // The forward rows bind no bias operand (MiopenConvolutionPrimitive::capability): a biased conv2d /
    // conv3dnew would be miopenConvolutionForward plus miopenConvolutionForwardBias, two vendor calls.
    rows.push_back(delegate(
        windowRegionMapping("miopen.convolution", WindowRegionTuple{Expansion::CONV_IM2COL_GEMM, "miopen_conv2d", 2,
                                                                     1, false, false, false, 2, 0, dtype, computeType}),
        primitive, {padBinding}));
    rows.push_back(delegate(
        windowRegionMapping("miopen.convolution", WindowRegionTuple{Expansion::CONV_IM2COL_GEMM, "miopen_conv3d", 2,
                                                                     1, false, false, false, 3, 0, dtype, computeType}),
        primitive, {padBinding}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP,
                                                                    "miopen_conv2d_bp", 3, 2, false, false, true, 2,
                                                                    0, dtype, computeType}),
                            primitive, {padBinding, {}, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP,
                                                                    "miopen_conv2d_bp", 4, 3, false, false, true, 2,
                                                                    0, dtype, computeType}),
                            primitive, {padBinding, {}, {}, {}}, {padBinding, {}, {}}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP,
                                                                    "miopen_conv3d_bp", 3, 2, false, false, true, 3,
                                                                    0, dtype, computeType}),
                            primitive, {padBinding, {}, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::CONV_IM2COL_GEMM_BP,
                                                                    "miopen_conv3d_bp", 4, 3, false, false, true, 3,
                                                                    0, dtype, computeType}),
                            primitive, {padBinding, {}, {}, {}}, {padBinding, {}, {}}));
  }
  return rows;
}

// DEPTHWISE_IM2COL_GEMM(_BP) (ADR-0159 gap G19, closed): depthwise_conv2d(_bp). The
// SAME MiopenConvolutionPrimitive serves this Expansion too -- `windowWeights(region,
// weightShape, region.depthMultiplier != 0)` resolves the grouped weight order
// `miopenConvWeightsOrder`/`miopenConvolutionForwardNd`/`BackwardNd` already accept directly (no
// `denseWeights()`-style physical copy needed, unlike cuDNN's row -- see
// miopenPrimitives.cpp's own comment on `miopenConvRoleRejection`), and `ww.groups` threads
// straight into `MIOpenConvolutionGeometry::groups` (-> MIOpen's own `convolution.groups`).
// `windowPadAdapter()` binds identically to the plain rows above. Only spatial rank 2 is
// registered (native has no depthwise op at rank 1 or 3); FLOAT32/HALF/BFLOAT16/DOUBLE, matching
// the plain rows' own dtype gate (BFLOAT16/DOUBLE each probed per call, see
// miopenConvolutionRows above, including DOUBLE's matching DOUBLE accumulator).
std::vector<kernelspec::DelegatedOp> miopenDepthwiseConvolutionRows() {
  using kernelspec::delegate;
  using kernelspec::windowPadAdapter;
  using kernelspec::windowRegionMapping;
  using kernelspec::OperandBinding;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = miopenConvolutionPrimitive();
  const OperandBinding padBinding = {windowPadAdapter()};
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType dtype : miopenFamilyStorage(MiopenFamily::CONVOLUTION)) {
    const DataType computeType = kernelspec::matmulGemmAccumulator(dtype, dtype, dtype);
    // No biased forward row (MiopenConvolutionPrimitive::capability): the bias is a second vendor call.
    rows.push_back(delegate(
        windowRegionMapping("miopen.convolution", WindowRegionTuple{Expansion::DEPTHWISE_IM2COL_GEMM,
                                                                     "miopen_depthwise_conv2d", 2, 1, false, false,
                                                                     false, 2, 0, dtype, computeType}),
        primitive, {padBinding}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::DEPTHWISE_IM2COL_GEMM_BP,
                                                                    "miopen_depthwise_conv2d_bp", 3, 2, false, false,
                                                                    true, 2, 0, dtype, computeType}),
                            primitive, {padBinding, {}, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::DEPTHWISE_IM2COL_GEMM_BP,
                                                                    "miopen_depthwise_conv2d_bp", 4, 3, false, false,
                                                                    true, 2, 0, dtype, computeType}),
                            primitive, {padBinding, {}, {}, {}}, {padBinding, {}, {}}));
  }
  return rows;
}

// DECONV_GEMM_COL2IM(_BP) (ADR-0159 gap G19): deconv2d. MIOpen has no deconvolution
// hand file at all to port from (no deconv2d.cpp existed in this directory before this change);
// MiopenConvolutionPrimitive::run (miopenPrimitives.cpp) service it entirely via
// the existing miopenConvolutionForwardNd/BackwardNd wrappers with data/geometry roles swapped --
// see runMiopenDeconvForward/runMiopenDeconvBackward's own doc comments there. Same padBinding as
// the plain/depthwise rows; no weight-layout adapter is needed (MIOpen's weightsOrder parameter
// already accepts any windowWeights()-resolved permutation with no physical copy, the same reason
// the plain/depthwise rows above never bind one either). Only spatial rank 2;
// FLOAT32/HALF/BFLOAT16/DOUBLE, matching the plain rows' own dtype gate: deconv forward maps to
// conv BACKWARD_DATA and deconv backward decomposes into FORWARD (gradI) plus BACKWARD_WEIGHTS
// (gradW/gradB), each role-mapped and probed through MiopenConvolutionPrimitive::capability()'s
// own deconv-aware probeInput/probeOutput/bwInput/bwOutput selection -- no longer excluded from
// BFLOAT16/DOUBLE the way it was before that capability() widening.
// UNVERIFIED beyond `lsp action=check` on this host (no ROCm GPU) -- GPU parity is cuDNN's job
// (CudnnConvolutionPrimitive::runDeconvForward/runDeconvBackward, cudnnPrimitives.cu).
std::vector<kernelspec::DelegatedOp> miopenDeconvolutionRows() {
  using kernelspec::delegate;
  using kernelspec::windowPadAdapter;
  using kernelspec::windowRegionMapping;
  using kernelspec::OperandBinding;
  using kernelspec::WindowRegionTuple;
  using Expansion = kernelspec::ConvolutionExpansion;
  auto& primitive = miopenConvolutionPrimitive();
  const OperandBinding padBinding = {windowPadAdapter()};
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType dtype : miopenFamilyStorage(MiopenFamily::CONVOLUTION)) {
    const DataType computeType = kernelspec::matmulGemmAccumulator(dtype, dtype, dtype);
    // No biased forward row (MiopenConvolutionPrimitive::capability): the bias is a second operation over the
    // output.
    rows.push_back(delegate(
        windowRegionMapping("miopen.convolution", WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM,
                                                                     "miopen_deconv2d", 2, 1, false, false, false, 2,
                                                                     0, dtype, computeType}),
        primitive, {padBinding}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM_BP,
                                                                    "miopen_deconv2d_bp", 3, 2, false, false, true, 2,
                                                                    0, dtype, computeType}),
                            primitive, {padBinding, {}, {}}, {padBinding, {}}));
    rows.push_back(delegate(windowRegionMapping("miopen.convolution",
                                                 WindowRegionTuple{Expansion::DECONV_GEMM_COL2IM_BP,
                                                                    "miopen_deconv2d_bp", 4, 3, false, false, true, 2,
                                                                    0, dtype, computeType}),
                            primitive, {padBinding, {}, {}, {}}, {padBinding, {}, {}}));
  }
  return rows;
}

kernelspec::DeviceProfile miopenDelegationDevice() {
  kernelspec::DeviceProfile device;
  device.engine = "miopen_delegation_eager";
  device.deviceId = "cuda";
  device.ordinal = 0;
  device.apis = {{"miopen.elementwise", 1}, {"miopen.norm", 1}, {"miopen.pool", 1}, {"miopen.convolution", 1},
                 {"miopen.reduce", 1}, {"miopen.dense_recurrence", 1}, {"miopen.activation_gradient", 1}};
  return device;
}

// DENSE_RECURRENCE/1 (ADR-0159 §3k): lstmLayer, gru and the Elman static_rnn / dynamic_rnn
// (miopenRNNTANH) through miopenRNNForward (miopenPrimitives.cpp's MiopenLstmLayerPrimitive /
// MiopenGruPrimitive / MiopenElmanRnnPrimitive). One row per MiopenFamily::DENSE_RECURRENCE storage
// (FLOAT32 only: MIOpen's RNN half path has no proven accumulation contract against native yet); the row's
// accumulator is the contract's own (DenseRecurrenceContract.cpp: DOUBLE if any operand is DOUBLE, else FLOAT32).
std::vector<kernelspec::DelegatedOp> miopenDenseRecurrenceRows() {
  using kernelspec::delegate;
  using kernelspec::denseRecurrenceRegionMapping;
  using kernelspec::DenseRecurrenceOpKind;
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType storage : miopenFamilyStorage(MiopenFamily::DENSE_RECURRENCE)) {
    rows.push_back(delegate(denseRecurrenceRegionMapping("miopen.dense_recurrence", "miopen_lstm_layer", 1, storage,
                                                         DenseRecurrenceOpKind::LSTM_LAYER),
                            miopenLstmLayerPrimitive()));
    rows.push_back(delegate(denseRecurrenceRegionMapping("miopen.dense_recurrence", "miopen_gru", 1, storage,
                                                         DenseRecurrenceOpKind::GRU),
                            miopenGruPrimitive()));
    rows.push_back(delegate(denseRecurrenceRegionMapping("miopen.dense_recurrence", "miopen_elman_rnn", 1, storage,
                                                         DenseRecurrenceOpKind::ELMAN_RNN),
                            miopenElmanRnnPrimitive()));
  }
  return rows;
}

// REDUCE/1 index output (ARGMAX/ARGMIN), ADR-0159 Section 5 G16: cudnnIndexReduceRows'
// twin. One row per declared index type (argmax/argmin's INT64 default and INT32 dArg); the
// data operand binds denseC() and the result denseAs(INT32), so the core -- never the
// primitive -- translates the op's index dtype to MIOpen's 32-bit indices and back.
// One row per MiopenFamily::INDEX_REDUCE value storage (FLOAT32 only: miopenReduceTensor has no DOUBLE data type).
std::vector<kernelspec::DelegatedOp> miopenIndexReduceRows() {
  using kernelspec::delegate;
  using kernelspec::indexReduceRegionMapping;
  using kernelspec::ReduceMonoid;
  static MiopenIndexReducePrimitive primitive;
  const std::vector<kernelspec::OperandBinding> denseData = {{kernelspec::denseC()}};
  const std::vector<kernelspec::OperandBinding> indexResult = {{kernelspec::denseAs(DataType::INT32)}};
  std::vector<kernelspec::DelegatedOp> rows;
  for (DataType indexType : {DataType::INT64, DataType::INT32}) {
    for (DataType storage : miopenFamilyStorage(MiopenFamily::INDEX_REDUCE)) {
      rows.push_back(delegate(indexReduceRegionMapping("miopen.reduce", "miopen_argmax", 1, storage,
                                                       ReduceMonoid::ARGMAX, indexType),
                              primitive, denseData, indexResult));
      rows.push_back(delegate(indexReduceRegionMapping("miopen.reduce", "miopen_argmin", 1, storage,
                                                       ReduceMonoid::ARGMIN, indexType),
                              primitive, denseData, indexResult));
    }
  }
  return rows;
}

// ELEMENTWISE_BINARY/1 (ACTIVATION_GRADIENT): elu_bp, relu_bp, relu6_bp (zero-floor CLAMP -> CLIPPED_RELU),
// sigmoid_bp (LOGISTIC) and tanh_bp, the cuDNN-parity twin of cudnnActivationGradientRows, all through the one
// miopenActivationBackward call (MiopenActivationGradientPrimitive). elu_bp/sigmoid_bp/tanh_bp re-evaluate the
// forward with the device's own exp/tanh; the primitive's device fix-up (clamp_vendor_fixup.h,
// activationGradientVendorFixup) keeps the vendor only where it returns gradO itself and recomputes every other cell
// with native's own gradient, so every row is exact. One row per MiopenFamily::ACTIVATION_GRADIENT storage (MIOpen
// has no DOUBLE storage here).
std::vector<kernelspec::DelegatedOp> miopenActivationGradientRows() {
  using kernelspec::activationGradientMapping;
  using kernelspec::delegate;
  using kernelspec::EpilogueActivation;
  static MiopenActivationGradientPrimitive primitive;
  struct Gradient {
    const char* entry;
    EpilogueActivation activation;
    bool approximateTranscendental;
  };
  const std::vector<Gradient> gradients = {
      {"miopen_elu_bp", EpilogueActivation::ELU, false},
      {"miopen_relu_bp", EpilogueActivation::RELU, false},
      {"miopen_clipped_relu_bp", EpilogueActivation::CLAMP, false},
      {"miopen_sigmoid_bp", EpilogueActivation::SIGMOID, false},
      {"miopen_tanh_bp", EpilogueActivation::TANH, false},
  };
  std::vector<kernelspec::DelegatedOp> rows;
  for (const Gradient& gradient : gradients)
    for (DataType storage : miopenFamilyStorage(MiopenFamily::ACTIVATION_GRADIENT))
      rows.push_back(delegate(activationGradientMapping("miopen.activation_gradient", gradient.entry, 1, storage,
                                                        gradient.activation, gradient.approximateTranscendental),
                              primitive));
  return rows;
}

std::vector<kernelspec::DelegatedOp> miopenDelegationOps() {
  std::vector<kernelspec::DelegatedOp> rows = miopenElementwiseRows();
  // miopenDepthwiseConvolutionRows existed (DEPTHWISE_IM2COL_GEMM(_BP), ADR-0159 gap G19) but was
  // never added to this list -- its rows were dead code, syntax-checked but never actually
  // registered. Fixed here alongside adding miopenDeconvolutionRows.
  for (auto* part : {&miopenNormRows, &miopenLrnRows, &miopenPoolRows, &miopenConvolutionRows,
                     &miopenDepthwiseConvolutionRows, &miopenDeconvolutionRows, &miopenIndexReduceRows,
                     &miopenDenseRecurrenceRows, &miopenActivationGradientRows}) {
    const std::vector<kernelspec::DelegatedOp> section = (*part)();
    rows.insert(rows.end(), section.begin(), section.end());
  }
  // Every approximate row's transcendental leaves are MIOpen's own kernels (activation, softmax and the log-softmax
  // backward that recomputes it, LRN pow): name the MIOPEN evaluator (TranscendentalUlpBounds.h), delegated with no
  // declared bound by the user's ACL ruling of 2026-11-25 (no ROCm runner), so the census prints these rows as
  // COVERAGE_DELEGATION_UNTESTED. Exact rows (batchnorm, softmax_bp, pooling, ...) stay EXACT.
  for (kernelspec::DelegatedOp& op : rows)
    if (op.mapping.approximateTranscendental)
      op.mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::MIOPEN;
  return rows;
}

// Registered from this translation unit's static initializer -- the same
// point the deleted activationsDerived.cpp's registerDeferredHelperProvider
// call used to run from.
[[maybe_unused]] const bool miopenDelegationBackendRegistered = kernelspec::registerDelegationBackendProvider(
    "MIOpen", samediff::Engine::ENGINE_ZLUDA_AMD, &miopenDelegationDevice, &miopenDelegationOps);

}  // namespace
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
