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
// ADR-0159 Section 3a: the MIOpen composed delegation backend. One
// kernelspec::VendorPrimitive per MIOpen bridge primitive KIND, shared by
// every DelegatedOp row miopenOps.cpp registers. Mirrors cudnnPrimitives.h's
// design exactly: no per-op executor, no op name, no iArg decode.

#ifndef SD_MIOPEN_PRIMITIVES_H
#define SD_MIOPEN_PRIMITIVES_H

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include <array/NDArray.h>
#include <graph/dispatch/DelegationBackend.h>

#include <string>
#include <vector>

#include "miopenUtils.h"

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// ADR-0159 §3k: MIOpen's ONE replay declaration. A MIOpen call recorded into a
// captured HIP/CUDA graph replays its baked descriptors and host values without
// re-running run(); outside capture every call re-runs host code and reads the
// current values. DelegationBackend.cpp's valueBakedReplayRejection reads this
// once, centrally, for every MIOpen primitive -- no primitive re-derives it.
template <typename Base>
class MiopenReplayDeclaration : public Base {
 public:
  bool replaysWithoutHostRerun() const final { return vendorCaptureActive(LaunchContext::defaultContext()); }
};
// A primitive that decodes nothing twice, or has not moved to the call's DelegationCallState.
using MiopenVendorPrimitive = MiopenReplayDeclaration<kernelspec::VendorPrimitive>;
// A primitive that reads its decoded region through the call's DelegationCallState in both
// capability() and run() (kernelspec::StatefulVendorPrimitive).
using MiopenStatefulVendorPrimitive = MiopenReplayDeclaration<kernelspec::StatefulVendorPrimitive>;

//////////////////////////////////////////////////////////////////////////
// Shared softmax-backward free functions (lifted out of softmax.cpp, which
// used to define them `static`): MiopenNormPrimitive's SOFTMAX_BP and
// LOG_SOFTMAX_BP rows both call softmaxBpMIOpen, so it can no longer have
// internal linkage to one file.
miopen_bridge::Tensor4D miopenSoftmaxTensor(NDArray* input, int dimension);
void softmaxBpMIOpen(const LaunchContext* context, NDArray* forwardOutput, NDArray* gradO, NDArray* gradI,
                     int dimension, bool isLog);
// LOG_SOFTMAX_BP's own entry point (MiopenNormPrimitive::run): recomputes s = softmax(x) via
// MIOpen's own forward call, then calls softmaxBpMIOpen(..., isLog=true) -- see its own doc
// comment in miopenPrimitives.cpp for why the native op's third ("softmaxOut") operand must
// NEVER be read instead.
void logSoftmaxBpMIOpen(LaunchContext* context, NDArray* x, NDArray* gradO, NDArray* gradI, int dimension);

//////////////////////////////////////////////////////////////////////////
// ELEMENTWISE/1: MIOpen's miopenActivationForward bridge family. One
// primitive serves RELU, CLIPPED_RELU (native CLAMP(0, high)), LOGISTIC
// (SIGMOID) and TANH, exactly as the deleted activationsDerived.cpp's
// MiopenElementwiseExecutor did -- only the executor contract changed
// (DelegationMappedExecutor -> kernelspec::VendorPrimitive).
class MiopenActivationPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.activation"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// ELEMENTWISE_BINARY/1 (ACTIVATION_GRADIENT body): miopen_bridge::activationBackward
// (miopenActivationBackward over a recomputed forward output). API inputs (x, gradO) ->
// gradI (activationGradientMapping). Serves ELU (elu_bp), the cuDNN-parity counterpart of
// CudnnActivationGradientPrimitive: MIOpen forms gradO * (y + alpha) for x <= 0 exactly like
// cuDNN, so the rows are approximate and admit alpha == 1 only (the kink rule at x == 0).
class MiopenActivationGradientPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.activation_gradient"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// NORM/1: MIOpen's batchNormForwardInference/softmaxBackward bridge family. Serves forward
// BATCHNORM (params 2: mean, variance; params 4: mean, variance, gamma, beta -- one feature axis,
// axis 1, rank 2 or 4 only -- MIOpen's Tensor4D has no 3-D/5-D batchnorm path), SOFTMAX_BP (params 2:
// gradO, the softmax output s; logSoftmax=false) and LOG_SOFTMAX_BP (params 1: gradO only -- the row's
// third native operand is dead, see logSoftmaxBpMIOpen's own comment; logSoftmax=true), both through
// miopen_bridge::softmaxBackward via the shared softmaxBpMIOpen.
// There is no batchnorm_bp entry: miopenBatchNormalizationBackward over the SUPPLIED mean and inverse
// std returns gamma * [s(g - mean g) - s^3 mean(g(x-m))(x-m)], while the op's input gradient also
// carries the term of the supplied mean differing from the batch mean (generic/nn/batchnorm.cpp
// dfdv * dvdm). The vendor alone does not reproduce the op, and no native code completes a vendor
// result, so every batchnorm_bp call runs the native op.
class MiopenNormPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.norm"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// NORM/1 LOCAL_RESPONSE: miopen_bridge::lrnForward (miopenLRNForward,
// miopenLRNCrossChannel), ADR-0159 (LRN as a NORM extension). There is no
// hand-written MIOpen lrn.cpp and no MIOpen LRN path outside this primitive,
// eager or otherwise -- this is the entire MIOpen LRN
// delegation. Native always normalizes the LAST axis; this primitive builds
// a logical [N, C, H, W] TensorND over the array's REAL (unpermuted)
// strides rather than physically permuting the buffer or declining
// channels-last the way MiopenNormPrimitive's own BATCHNORM case does (its
// Tensor4D path has no stride field) -- see miopen_bridge::lrnForward's own
// doc comment. MiopenFamily::LRN storage, rank 4 only (native's own
// requirement), symmetric window only (miopenSetLRNDescriptor has no
// asymmetric form). The backward is MiopenLrnBackwardPrimitive below.
class MiopenLrnPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.lrn"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

// NORM/1 LOCAL_RESPONSE_BP (lrn_bp: x, gradO -> gradI): miopen_bridge::lrnBackward, which
// recomputes the forward output and workspace in stream-ordered scratch before miopenLRNBackward.
// The same logical [N, C, H, W] order, dtypes, rank and window rules as MiopenLrnPrimitive; gradI
// must not share storage with x or gradO.
class MiopenLrnBackwardPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.lrn_bp"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// REDUCE/1 index output (ARGMAX/ARGMIN), ADR-0159 Section 5 G16: the MIOpen
// twin of CudnnIndexReducePrimitive, through miopen_bridge::reduceTensorIndices
// (miopenReduceTensor, FLATTENED_INDICES, 32-bit indices). One reduced axis,
// MiopenFamily::INDEX_REDUCE values, rank <= 5 (the bridge's TensorND). The data operand is bound
// kernelspec::denseC() and the result kernelspec::denseAs(INT32)
// (miopenOps.cpp), so run() sees dense C tensors and the core translates the
// op's declared index type. Native keeps the LOWEST position on a tie and
// the FIRST NaN (ADR-0182, FIRST_NAN_EXACT); MIOpen documents neither rule (its blockwise merge order is an
// implementation detail), so capability() declines through
// kernelspec::reduceMonoidLegality with both rules UNPROVEN until a parity
// receipt proves them -- exactly cuDNN's state.
class MiopenIndexReducePrimitive final : public MiopenVendorPrimitive {
 public:
  const char* name() const override { return "miopen.reduce_tensor_index"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

//////////////////////////////////////////////////////////////////////////
// POOL/1: MIOpen's poolingForward/poolingBackward bridge family (miopenBridge.h,
// miopenUtils.h's MIOpenOperand handles the NHWC/NDHWC staging). Mirrors
// CudnnPoolingPrimitive/platform/mkldnn/poolDerived.cpp's own WindowRegionTuple
// table (MAX_POOL/MAX_POOL_BP rank-unpinned, AVG_POOL/AVG_POOL_BP per spatial
// rank and exclude_pad literal), replacing the deleted pooling.cpp's own
// iArg-decoding PLATFORM_IMPL/PLATFORM_CHECK pairs. MIOpen's PoolingND has no
// dilation field (unlike windowRegionMapping's general contract): dilation
// != 1 declines, exactly as the deleted pooling.cpp's own DILATION_IS_1 check
// did. Dtype admission is MiopenFamily::POOLING narrowed per kind (miopenUtils.h
// states the exclusions): average pooling declines HALF; BFLOAT16 and DOUBLE are
// probed against MIOpen's solver database for every kind; max backward admits
// HALF and BFLOAT16 only when no pooling window overlaps another (stride >=
// kernel in every spatial dim), since native accumulates HALF gradients
// atomically while MIOpen accumulates in float.
class MiopenPoolingPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.pool"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// CONVOLUTION/1 (forward AND backward): MIOpen's convolutionForwardNd /
// convolutionBackwardNd bridge family (miopenConvolutionForwardNd /
// miopenConvolutionBackwardNd, miopenUtils.h -- both already generic over
// spatial rank via the array's own rankOf(), so ONE primitive serves
// conv2d/conv2d_bp/conv3dnew/conv3dnew_bp). Role wiring mirrors
// CudnnConvolutionPrimitive exactly (decodeWindowRegion's roles/extended).
//
// Padding, no scope boundary (ADR-0159): conv2d.cpp/
// conv3d.cpp (the hand files this row used to partially overlap) no longer
// exist, and this row's own padding path
// covers everything they once did. kernelspec::windowPadAdapter(), bound to
// this row's data input and data-gradient output slots (miopenOps.cpp's
// miopenConvolutionRows), bakes BOTH the common asymmetric-SAME trailing-pad
// remainder (region.padsEnd[i] > padsBegin[i]) AND the CAUSAL-shaped front
// deficit (region.padsBegin[i] > padsEnd[i]: the entire kernel-minus-one
// extent pads the front) into a zero-padded scratch copy via WindowRegion::
// windowPadFrontExtra/windowPadTrailingExtra -- the split MIOpenConvolution
// Geometry's own symmetric `pad` + trailing-only `inputPadding` fields
// cannot express alone. miopenConvGeometryFromRegion's own `pad[i]` reads
// WindowRegion::windowPadBase(i) (= min(padsBegin[i], padsEnd[i])), not
// padsBegin[i] directly, so the geometry and the adapter's bake agree on
// which side carries the symmetric vendor pad versus the baked zero
// extension. A pure even-split SAME remainder still needs no adapter at
// all: miopenConvTrailingInputPadding expresses it as `inputPadding` alone
// and MIOpenOperand stages that extension transparently.
//
// A forward convolution or deconvolution with a bias operand is declined by capability(): the bias is a
// second operation over the output (miopenConvolutionForwardBias, or a broadcast add after the backward-data
// call), not part of one vendor call. Backward writes each requested gradient with its own bridge call.
class MiopenConvolutionPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.convolution"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// DENSE_RECURRENCE/1 (ADR-0159 §3k): lstmLayer and gru through miopen_bridge::rnnForward
// (miopenRNNForward over padded sequence tensors). Operand roles, activations, clip, direction,
// dataFormat and linearBeforeReset come from kernelspec::decodeDenseRecurrenceRegion; sequence
// lengths (a value-baked input) only through the central value-read gates. Defined in
// miopenPrimitives.cpp; one function-local primitive each, shared by every row miopenOps.cpp
// registers.
kernelspec::VendorPrimitive& miopenLstmLayerPrimitive();
kernelspec::VendorPrimitive& miopenGruPrimitive();
// static_rnn / dynamic_rnn (DENSE_RECURRENCE/1 ELMAN_RNN) through miopenRNNTANH.
kernelspec::VendorPrimitive& miopenElmanRnnPrimitive();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN

#endif  // SD_MIOPEN_PRIMITIVES_H
