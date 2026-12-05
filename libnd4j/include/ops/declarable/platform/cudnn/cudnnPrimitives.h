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
// ADR-0159 Section 3a: the cuDNN composed delegation backend. One
// kernelspec::VendorPrimitive per cuDNN primitive KIND (activation, op-tensor
// binary, reduce-tensor), shared by every DelegatedOp row cudnnOps.cu
// registers. No per-op executor, no op name, no iArg decode: every primitive
// reads only the resolved kernelspec::ResolvedProgramCall's attributes
// (RowDispatch.h's elementwiseRegionMapping / reduceRegionMapping,
// ElementwiseBinaryRegion.h's binaryElementwiseMapping) and the adapted
// operand arrays the central kernelspec::BoundDelegationExecutor hands it.
//
// The free functions below are lifted verbatim from the deleted
// activations.cu / reduce.cu. reduce_norm1/reduce_norm2 are now
// reducePreMapRegionMapping rows in cudnnOps.cu's cudnnReduceRows()
// (ADR-0159 Section 5 G16) -- reduceRegionMapping's own bare-map row could
// never cover them, but reducePreMapRegionMapping was built for exactly this
// gap (SUM/ABS-premap/IDENTITY-finalize and SUM/SQUARE-premap/SQRT-finalize
// respectively); CudnnReducePrimitive::run reads the resolved call's
// reduce_premap attribute to pick CUDNN_REDUCE_TENSOR_NORM1/NORM2. The
// former hand-written PLATFORM_IMPL/PLATFORM_CHECK(reduce_norm1/reduce_norm2,
// ENGINE_CUDA) file, reduce_norms.cu, is deleted.
// elu_bp is now an activationGradientMapping row (CudnnActivationGradientPrimitive
// below) and no longer hand-written.

#ifndef SD_CUDNN_PRIMITIVES_H
#define SD_CUDNN_PRIMITIVES_H

#include <array/NDArray.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

#include "cudnnUtils.h"
#include "cudnnVendorPrimitive.h"

namespace sd {
namespace ops {
namespace platforms {

// Forward declarations only: each Artifact struct (descriptors + chosen
// algorithm + workspace SIZE, never a device buffer address) is defined in
// cudnnPrimitives.cu, next to the code that builds it.
// kernelspec::DelegationArtifactCache<Artifact>'s only data member is a
// size_t capacity (DelegationBackend.h) -- the cached entries themselves
// live in a thread_local map external to the cache object, keyed by the
// cache instance's `this` pointer -- so declaring
// `DelegationArtifactCache<Artifact> _field;` as a class member here never
// needs `Artifact` to be a complete type; only the .cu file that calls
// `getOrBuild` does.
struct CudnnConvolutionArtifact;
struct CudnnConvolutionBackwardArtifact;
struct CudnnDeconvForwardArtifact;
struct CudnnDeconvBackwardArtifact;
struct CudnnPoolingForwardArtifact;
struct CudnnPoolingBackwardArtifact;
struct CudnnMatmulArtifact;

//////////////////////////////////////////////////////////////////////////
// Lifted free functions (unchanged bodies; previously static in
// activations.cu / reduce.cu). Declared here so the hand-written ops that
// remain (elu_bp -- cudnnOps.cu; reduce_norm1/reduce_norm2/reduce_norm_max
// are reducePreMapRegionMapping rows now, not hand files) and the
// VendorPrimitive classes below share exactly one implementation.
void activationCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, cudnnActivationMode_t mode,
                     double coef = 0.0);
void activationBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                       cudnnActivationMode_t mode, double coef = 0.0);
void reduceTensorCUDNN(const LaunchContext* context, NDArray* input, NDArray* output,
                       const std::vector<LongType>& dimensions, cudnnReduceTensorOp_t reduceOp, bool keepDims);

// Central cuDNN operand admission shared by the activation family (forward
// ELEMENTWISE/1 entries and the ACTIVATION_GRADIENT entries below).
std::string activationCudnnOperandRejection(const std::vector<NDArray*>& arrays);
// Central cuDNN operand admission shared by every REDUCE/1 entry, including
// the reduce_norm1 / reduce_norm2 rows (reduce_norms.cu is deleted; they are
// now reducePreMapRegionMapping rows in cudnnOps.cu like every other REDUCE/1
// entry).
std::string reduceCudnnOperandRejection(NDArray* input, NDArray* output);

//////////////////////////////////////////////////////////////////////////
// ELEMENTWISE/1: cuDNN's activation descriptor family. One primitive serves
// every forward activation a row names via the "activation" attribute
// (RowDispatch.h's EpilogueActivation) -- RELU, SIGMOID, TANH (exact) and
// SILU (cuDNN 8.0+ CUDNN_ACTIVATION_SWISH, beta=1, approximate -- same
// permission gate as oneDNN's ELU/SOFTPLUS rows) today; adding another
// cudnnActivationMode_t-expressible activation is one more row in
// cudnnOps.cu's table plus one more switch case here, never a new class.
class CudnnActivationPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.activation"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// ELEMENTWISE_BINARY/1 (ACTIVATION_GRADIENT body): cuDNN's cudnnActivationBackward
// descriptor family. API inputs (x, gradO) -> gradI (activationGradientMapping,
// ElementwiseBinaryRegion.h). Shares activationBpCUDNN with the (now deleted)
// hand-written elu_bp this replaces.
class CudnnActivationGradientPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.activation_gradient"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// NORM/1: cuDNN's batch-normalization and softmax descriptor families.
// Serves forward BATCHNORM (params 2: mean, variance; or params 4: mean,
// variance, gamma, beta -- the params=3 gamma-xor-beta case is skipped, so
// that call simply runs native) and SOFTMAX_BP (params 2: gradO, the
// softmax output s; inputs = [x, gradO, s], x unused by the vendor call,
// present only so the region's data operand exists). batchnorm_bp is NOT
// mapped for cuDNN: cudnnBatchNormalizationBackward recomputes/requires
// the SAME forward call's own batch statistics, which native's supplied-
// moments batchnorm_bp does not guarantee (see the deleted batchnorm.cu's
// own "No batchnorm_bp helper" comment, preserved below).
class CudnnNormPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.norm"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// NORM/1 LOCAL_RESPONSE: cudnnLRNCrossChannelForward, ported from lrn.cu's
// PLATFORM_IMPL(lrn, ENGINE_CUDA)/lrnCUDNN -- same CUDNN_LRN_CROSS_CHANNEL_DIM1
// axis mapping (the normalized channel axis goes to tensor descriptor slot
// 1, exactly setCudnnSoftmaxTensors's own last-axis convention) and the same
// cuDNN n/alpha/beta/k descriptor order -- but reading geometry from the
// DSP-resolved call's NormRegion (decodeNormRegion's LOCAL_RESPONSE branch)
// instead of EagerInvocation/describeEagerNormArguments, and the already-
// central lrn_alpha_times_window attribute instead of recomputing
// alpha * n locally. lrn.cu's own PLATFORM_IMPL/PLATFORM_CHECK stay in place
// for eager (non-DSP) execution; this primitive only serves a DSP-compiled
// plan whose row classifies NORM/LOCAL_RESPONSE and routes DELEGATE. Only
// forward is registered: cudnnLRNCrossChannelBackward needs the SAME
// forward call's own output (lrnBpCUDNN recomputes it into a scratch array
// every call), which the DSP region contract has no slot for -- backward
// stays native, same reasoning CudnnNormPrimitive's own doc comment gives
// for not mapping batchnorm_bp.
class CudnnLrnPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.lrn"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// POOL/1: cuDNN's pooling descriptor family (cudnnPoolingForward/Backward).
// One primitive serves MAX_POOL/MAX_POOL_BP (rank unpinned, resolved per
// call from decodeWindowRegion(call).spatial) and AVG_POOL/AVG_POOL_BP
// (rank in {2,3}, exclude_pad literal in {0,1}), mirroring
// platform/mkldnn/onednnPrimitives.cpp's OneDnnPoolingPrimitive's own
// WindowRegionTuple table and DelegationArtifactCache members exactly. Its
// own descriptor-building logic (cuDNN's generic Nd ConvolutionDesc-style
// set(), same unification trick CudnnConvolutionPrimitive uses for 2-D/3-D)
// is inlined in cudnnPrimitives.cu's run(); cudnnUtils.h/.cu no longer carry
// the standalone pooling2dCUDNN/pooling2dBpCUDNN/pooling3dCUDNN/
// pooling3dBpCUDNN free functions this logic was originally lifted from --
// they had no remaining callers and were removed.
// cudnnPoolRows registers one row per CudnnFamily::POOLING storage type (the
// WindowRegionTuple carries storage == compute); every other type keeps running
// native.
class CudnnPoolingPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.pool"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;

 private:
  // Built PoolingDesc (+ the two Nd tensor descriptors) reused by call
  // fingerprint, mirroring onednnPrimitives.cpp's OneDnnPoolingPrimitive's
  // own _forward/_backward DelegationArtifactCache members exactly -- cuDNN
  // pooling has no algorithm search (unlike convolution), so there is
  // nothing capture-unsafe to cache here; this only amortizes repeated
  // cudnnSetPoolingNdDescriptor / cudnnSetTensorNdDescriptor calls.
  kernelspec::DelegationArtifactCache<CudnnPoolingForwardArtifact> _forward;
  kernelspec::DelegationArtifactCache<CudnnPoolingBackwardArtifact> _backward;
};

//////////////////////////////////////////////////////////////////////////
// CONVOLUTION/1 (forward AND backward): cuDNN's cudnnConvolutionForward /
// cudnnConvolutionBackwardData / cudnnConvolutionBackwardFilter /
// cudnnConvolutionBackwardBias descriptor family for conv2d/conv2d_bp/
// conv3dnew/conv3dnew_bp and their depthwise counterparts (depthwise differs
// only in its grouped denseWeights(/*grouped=*/true) weight binding and
// depthMultiplier-driven groupCount, see cudnnOps.cu's
// cudnnDepthwiseConvolutionRows()).
// Backward wiring: CONVOLUTION/1's inputs/outputs
// are literally the op's own slots in order (dispatchProgramMetadata), so
// `decodeWindowRegion(call).roles` = {data, weights, bias, history, length,
// historyOutput} indexes `inputs`, and `.extended` = {pointwise, gradient,
// dataGradientOutput, weightGradientOutput, pointwiseGradientOutput,
// biasGradientOutput} indexes `inputs` (gradient, i.e. gradO) or `outputs`
// (the *Output entries) -- mirrors platform/mkldnn/onednnConvolution.cpp's
// OneDnnConvolutionPrimitive::runConv/runBackward exactly, substituting
// cuDNN's own backward-data/backward-filter/backward-bias calls for
// dnnl::convolution_backward_data/_weights.
//
// Each forward call is ONE vendor call: cudnnConvolutionForward; for a conv2d /
// conv3dnew call that carries a bias operand (every CudnnFamily::CONVOLUTION type:
// HALF, BFLOAT16, FLOAT32, DOUBLE), one
// cudnnConvolutionBiasActivationForward with the IDENTITY activation and the one
// algorithm that allows it, IMPLICIT_PRECOMP_GEMM (cudnnFusedConvolutionAlgo /
// cudnnFusedConvolutionBiasRejection in cudnnPrimitives.cu); for a
// deconvolution, one cudnnConvolutionBackwardData. A depthwise or deconvolution
// forward with a bias has no row and runs natively: backward-data has no bias
// operand (the add would be a second vendor call, cudnnAddTensor), and cuDNN's
// fused call is not reliable for grouped convolution. The backward rows keep
// their gradB output (cudnnConvolutionBackwardBias writes it, one call per
// output).
class CudnnConvolutionPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.convolution"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;

 private:
  Status runForward(const kernelspec::ResolvedProgramCall& call, const kernelspec::WindowRegion& region,
                    const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs);
  Status runBackward(const kernelspec::ResolvedProgramCall& call, const kernelspec::WindowRegion& region,
                     const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs);
  // DECONV_GEMM_COL2IM(_BP) (ADR-0159): cuDNN has no
  // dedicated deconvolution primitive, so deconv2d/deconv3d's own forward is
  // serviced by cudnnConvolutionBackwardData with the data operand roles
  // swapped (deconv's x plays the "dy" argument, deconv's y plays "dx"),
  // exactly the trick the deleted deconv2d.cu's deconv2dCUDNN used by hand;
  // deconv's own backward (gradI/gradW/gradB) is correspondingly serviced by
  // cudnnConvolutionForward (gradI) + cudnnConvolutionBackwardFilter (gradW,
  // x/dy swapped) + cudnnConvolutionBackwardBias (gradB over gradO), the
  // deleted deconv2d.cu's deconv2dBpCUDNN decomposition. The filter
  // descriptor's [K, C, k...] dims are [iC, oC, k...] (deconv's own input/
  // output channel counts, in that order) rather than regular conv's
  // [oC, iC/groups, k...] -- denseWeights(false)'s windowWeights() call
  // already bakes any wFormat into this exact physical order for a DECONV
  // region (ConvolutionContract.cpp's convolutionWeightsToFormat1 is
  // wFormat-driven, not channel-role-aware, so "format 1" for a DECONV
  // region's own wFormat convention already means [iC, oC, k...]), so no
  // separate weight adapter is needed. Grouped/depthwise deconv is not
  // implemented (region.depthMultiplier is 0 for every DECONV row).
  Status runDeconvForward(const kernelspec::ResolvedProgramCall& call, const kernelspec::WindowRegion& region,
                          const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs);
  Status runDeconvBackward(const kernelspec::ResolvedProgramCall& call, const kernelspec::WindowRegion& region,
                           const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs);

  // Built CudnnTensor x/z, FilterDesc w, ConvolutionDesc conv, the chosen
  // cudnnConvolutionFwdAlgo_t and the workspace SIZE (never a buffer
  // address -- the workspace buffer itself still comes from
  // PointersManager::allocateDevMem on every call, ADR-0159 B5 point 3),
  // reused by call fingerprint. cudnnConvForwardAlgo (cudnnUtils.cu) is
  // already capture-safe (DebugHelper::streamIsBeingCaptured gates Find* vs. the
  // Get*_v7 heuristic); caching the artifact means a replay after the first
  // build issues NO cudnnSet*Descriptor/cudnnGet*WorkspaceSize/algorithm-
  // selection calls at all, which is strictly safer under capture than
  // repeating that capture-aware check on every replay.
  kernelspec::DelegationArtifactCache<CudnnConvolutionArtifact> _artifacts;
  // Forward's gradI/gradW/gradB descriptors + the chosen backward-data/
  // backward-filter algorithms and workspace sizes, mirroring _artifacts'
  // own contract exactly (cudnnConvBackwardDataAlgo/cudnnConvBackwardFilterAlgo
  // are already capture-safe the same way cudnnConvForwardAlgo is).
  kernelspec::DelegationArtifactCache<CudnnConvolutionBackwardArtifact> _backwardArtifacts;
  // DECONV_GEMM_COL2IM(_BP)'s own artifact caches, kept separate from
  // _artifacts/_backwardArtifacts above: a deconv call never shares a call
  // fingerprint with a regular/depthwise one (different op), but keeping
  // separate struct types (CudnnDeconvForwardArtifact/
  // CudnnDeconvBackwardArtifact) rather than reusing CudnnConvolutionArtifact/
  // CudnnConvolutionBackwardArtifact keeps the backward-data-as-forward /
  // forward-as-backward role swap's descriptor naming (x plays dy, z plays
  // dx) from being confused with the regular path's own x/z naming.
  kernelspec::DelegationArtifactCache<CudnnDeconvForwardArtifact> _deconvForwardArtifacts;
  kernelspec::DelegationArtifactCache<CudnnDeconvBackwardArtifact> _deconvBackwardArtifacts;
};

//////////////////////////////////////////////////////////////////////////
// ELEMENTWISE_BINARY/1: cuDNN's cudnnOpTensor descriptor family. One
// primitive serves add / subtract / multiply (op over two FULL-placement
// operands) and biasadd (ADD over a FULL operand and a per-channel
// BROADCAST operand): decodeElementwiseBinaryRegion's own alignedShape /
// alignedStrides already encode the broadcast as a unit-extent cuDNN
// dimension, so this primitive never special-cases a channel axis itself.
class CudnnOpTensorPrimitive final : public CudnnStatefulVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.op_tensor"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override;
};

//////////////////////////////////////////////////////////////////////////
// REDUCE/1: cuDNN's cudnnReduceTensor descriptor family -- reduce_sum,
// reduce_mean, reduce_prod, reduce_max, reduce_min, reduce_norm1,
// reduce_norm2, reduce_norm_max (all reducePreMapRegionMapping/
// reduceRegionMapping rows in cudnnOps.cu; no hand file remains for any of
// them).
class CudnnReducePrimitive final : public CudnnVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.reduce_tensor"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

//////////////////////////////////////////////////////////////////////////
// REDUCE/1 index-output (ARGMAX/ARGMIN), ADR-0159 Section 5 G16:
// cuDNN's cudnnReduceTensor with CUDNN_REDUCE_TENSOR_FLATTENED_INDICES.
// Distinct from CudnnReducePrimitive because the position output's dtype
// (indexReduceRegionMapping's own `output_storage_0`) is independent of the
// compared value's storage -- no existing VendorPrimitive supported a
// result dtype differing from its operand's before this one. Scoped to
// exactly one reduced axis (capability() declines axes.size() != 1): with a
// single axis, cuDNN's flattened index IS native's per-axis index with no
// flattening ambiguity; multi-axis semantics are a separate question this
// entry does not attempt. The op's declared index type is translated by the
// core (denseAs(INT32) on the result, cudnnOps.cu): cuDNN writes only 32-bit
// indices. Native keeps the LOWEST position on a tie and the FIRST NaN
// (ADR-0182, FIRST_NAN_EXACT); cuDNN
// documents neither rule for FLATTENED_INDICES, so capability() declines
// through kernelspec::reduceMonoidLegality with both rules UNPROVEN
// (kCudnnIndexReduceSemantics, cudnnPrimitives.cu) until a parity receipt
// proves them -- the native op serves every call meanwhile.
class CudnnIndexReducePrimitive final : public CudnnVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.reduce_tensor_index"; }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;
};

// Whether this build/runtime computes HALF through cuDNN (CudnnVersionProvider's own
// HelperCapability::FLOAT16_COMPUTE bit -- the one declared source of truth every cuDNN dtype gate
// reads, never a second independently-decided flag). cudnnMatmulRows() (cudnnOps.cu) reads this to
// decide whether to register the HALF CONTRACT/1 row at all; CudnnMatmulPrimitive::capability()
// reads it again at call time so a row registered on one build/runtime never silently resolves on
// another that cannot actually compute it.
bool cudnnMatmulComputesHalf();

// Whether CUDA device `deviceId` supports BFLOAT16 computation according to the canonical SM
// capability profile (sm_80+/Ampere): queries the device's own major/minor, then applies
// kernelspec::applyCudaSmCapabilities -- the ONE SM -> capability derivation the Triton and
// NVRTC/PTX GPU-JIT lanes already share (DeviceProfile.h) -- and returns its `bf16` fact, never a
// second independently-decided threshold. This is a per-DEVICE hardware fact, not a per-library
// version one, so rows register BFLOAT16 independently of the current device and each primitive
// decides admission from its actual operand's device. HALF's separate version capability remains
// covered by cudnnMatmulComputesHalf().
bool cudnnDeviceComputesBfloat16(int deviceId);

//////////////////////////////////////////////////////////////////////////
// CONTRACT/1: cuDNN's graph/backend API (cudnnBackendCreateDescriptor family,
// cudnn_graph.h) matmul operation -- the ONE op this vendor represents through the newer backend
// descriptor graph instead of the legacy per-call cudnnXDescriptor family every other primitive in
// this file uses, because the legacy API (cudnn_ops.h) has no GEMM entry point of its own. Mirrors
// onednnOps.cpp's OneDnnMatmulPrimitive row shape (CONTRACT/1, eagerContractMapping, operands
// presented through transposedLastTwo(0)/(1) so this primitive reads inputs[0]/inputs[1] as already
// having whatever transpose the call asked for -- it never reads a "transpose" attribute itself).
// Builds and caches ONE execution plan per call fingerprint (the expensive step: engine heuristics +
// finalize, exactly the cost oneDNN's own dnnl::matmul::primitive_desc build is cached against);
// every call thereafter only rebuilds the per-call VARIANT_PACK (fresh data pointers) and executes.
class CudnnMatmulPrimitive final : public CudnnVendorPrimitive {
 public:
  const char* name() const override { return "cudnn.matmul"; }
  // run() builds the backend MATMUL descriptor at the compute type the CONTRACT/1 row resolved.
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return {"compute_type"};
  }
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override;
  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override;

 private:
  kernelspec::DelegationArtifactCache<CudnnMatmulArtifact> _cache;
};

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNN_PRIMITIVES_H
