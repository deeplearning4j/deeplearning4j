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
// @author saudet
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#ifndef DEV_TESTS_MKLDNNUTILS_H
#define DEV_TESTS_MKLDNNUTILS_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/VendorActivationMap.h>
#include <graph/kernelspec/VendorLayoutMap.h>
#include <helpers/MKLDNNStream.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>
#include "OnednnVersionProvider.h"
static sd::ops::platforms::VersionProviderRegistrar legacyOnednnVersion(
    sd::ops::platforms::HelperNames::ONEDNN,
    sd::ops::platforms::onednn::OnednnVersionProvider::getInfo);

#include <dnnl.hpp>

#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

using namespace samediff;

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
// No namespace wrap here: DECLARE_PLATFORM/PLATFORM_IMPL open the backend
// inline namespace themselves (platform_boilerplate.h). Wrapping the list a
// second time nests SD_NS inside SD_NS and makes every unqualified SD_NS
// reference ambiguous.
/**
 * The hand-written oneDNN platform helpers that still exist: one DECLARE_PLATFORM per remaining
 * PLATFORM_IMPL(..., ENGINE_ONEDNN). Every other oneDNN op (convolution, pooling, deconvolution,
 * batchnorm, layer_norm, matmul, xw_plus_b, softmax(_bp), log_softmax_bp, the eltwise activations and
 * their gradients, the typed legacy transforms, pow, clipbyvalue, reductions, comparisons, cube,
 * reshape/expand_dims, lstmLayer/gru, lrn, resize_nearest_neighbor, erf/erfc, and batched_gemm via the
 * CONTRACT_LIST/1 rows of batched_gemm.cpp, ADR-0159 G5) is a derived ADR-0159 delegation row
 * registered from onednnOps.cpp and has no declaration here; the stale declarations for them were
 * removed. sigmoid(_bp), tanh(_bp) and prelu are derived rows too (vendor numerics are a test
 * tolerance, never a reason to run natively); the ops still without a oneDNN row are recorded in
 * ADR-0159.
 */
// xw_plus_b_bp, axpy, mergeadd, squaredsubtract, rsqrt, batchnorm_bp: no oneDNN helper.
// Each needs several oneDNN calls (or native code after the vendor call) to reproduce the op, and
// a vendor op list holds only ops the vendor implements, so these run natively. prelu_bp has no
// central delegation region yet (two outputs, dLdAlpha reduced over the shared axes).
// gruCell: retired, so it runs natively. No vendor RNN primitive publishes its r / u / c outputs
// (gru and lstmLayer are DENSE_RECURRENCE/1 rows).
// identity: retired (a vendor copy has no value over native's; ADR-0159 §3o), so it runs natively.

// concat, transpose, permute, squeeze, flatten, flatten_2d, split, split_v, unstack: no hand
// helper -- the derived LAYOUT/1 reorder_* rows (onednnOps.cpp) serve them.

// flash_attention: no helper at all (ADR-0184). oneDNN has no attention op, so the op runs natively and
// the oneDNN Graph lane's lowering rule recognizes the library's SDPA pattern (oneDnnCountSdpaChains).

}  // namespace platforms
}  // namespace ops

SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN
namespace onednnUtils {

void getONEDNNMemoryDescLrn(NDArray* src, NDArray* diff_src, NDArray* dst,
                            dnnl::memory::desc* lrn_src_md, dnnl::memory::desc* lrn_diff_src_md,
                            dnnl::memory::desc* lrn_dst_md, dnnl::memory::desc* user_src_md,
                            dnnl::memory::desc* user_diff_src_md, dnnl::memory::desc* user_dst_md, int axis);

dnnl::engine& getEngine(void* ptr);

// One dnnl::stream per thread per engine, owned centrally (ADR-0155 Section
// 5): lazily created on first use on the one shared LaunchContext engine
// (see getEngine above), then reused for the lifetime of the calling
// thread, mirroring OneDnnGraphBackend::getThreadStream. An empty
// (default-constructed) stream handle means this thread has not created
// one yet. The stream is in-order, so sequential primitives on one thread
// are unaffected by reuse; host-synchronous use (the caller's
// `stream.wait()` after `execute()`) is unchanged -- this rule only
// centralizes stream *ownership*, not host/device synchronization
// semantics.
//
// Threading: where the build's oneDNN uses its THREADPOOL runtime (every
// platform but Windows, cmake/Dependencies.cmake), the stream carries
// libnd4j's worker pool, so a primitive executed on it runs on those workers
// with a team of at most Environment's maxMasterThreads. oneDNN opens no
// parallel region of its own.
dnnl::stream& threadStream();

// The team one primitive execution on the calling thread may use while this
// scope is open. For a primitive whose work is linear in its element count
// (binary, eltwise, cast): the team is the one libnd4j's own elementwise
// loops take for that count (ThreadsHelper::numberOfThreads), so a small
// array is computed on the calling thread. With no scope open the team is
// maxMasterThreads. A nested scope replaces the limit and restores it on exit.
class ElementwiseTeamScope {
 public:
  explicit ElementwiseTeamScope(LongType elements);
  ~ElementwiseTeamScope();
  ElementwiseTeamScope(const ElementwiseTeamScope&) = delete;
  ElementwiseTeamScope& operator=(const ElementwiseTeamScope&) = delete;

 private:
  int _previousLimit;
};

/**
 * This function creates memory dimentions
 * @param const pointer to array
 * @param const array rank
 * @param reference to memory dimentions
 */
void getDims(NDArray* array, const int rank, dnnl::memory::dims& mklDims);
/**
 * This function evaluate memory format tag based on array shapeInfo
 * @param const array
 * @return memory format
 */
dnnl::memory::format_tag getFormat(NDArray& arr);

// Replaces mklMd with an explicit-stride descriptor (kernelspec::
// VendorTensorLayout::vendorStrides, permuted by `permut`) whenever the
// format tag getFormat chose does not already describe the array's layout.
void setBlockStrides(NDArray& array, dnnl::memory::desc& mklMd, const std::vector<int>& permut = {});

// The oneDNN primitive-memory element that STORES `type`, from oneDNN's one
// storage table (kernelspec/OneDnnElements.h, shared with the oneDNN Graph
// lane). Throws for an unmapped type: admission (operandRejection) must have
// declined it; there is no substitute element.
dnnl::memory::data_type storageType(sd::DataType type);

// The central vendor operand admission for oneDNN primitives (kernelspec/
// VendorAdmission.h): non-null, non-empty, one dtype that the primitive
// memory API stores and that is in `computeTypes`, rank in [minRank,
// maxRank], explicit strides (setBlockStrides) with no zero or negative
// stride. "" when admitted, otherwise the first reason.
std::string operandRejection(const char* consumer, std::initializer_list<NDArray*> operands, int minRank,
                             int maxRank, std::initializer_list<sd::DataType> computeTypes);

// The same admission over the ISA-gated set the primitive's own oneDNN data-type check admits:
// FLOAT32, plus BFLOAT16 / HALF where kernelspec::oneDnnIsaComputes(type, check) holds on this host.
// `check` is the one the caller's primitive runs (OneDnnElements.h OneDnnTypeCheck); every eager
// primitive this backend builds runs DATA_TYPE.
std::string operandRejection(const char* consumer, kernelspec::OneDnnTypeCheck check,
                             std::initializer_list<NDArray*> operands, int minRank = 1, int maxRank = DNNL_MAX_NDIMS);
//////////////////////////////////////////////////////////////////////
/**
 * This function load and reorder user memory to mkl
 * @param const pointer to dataset
 * @param reference to mkl engine
 * @param reference to mkl stream
 * @param reference to args container for dnnl
 * @param reference to user memory description
 * @param primitive memory descriptor
 * @param dnnl arg activation enumerator
 * @param trace when non-null, the staging reorder (if one runs) is appended as
 *        "load:<impl>[<src md>-><dst md>]" (appendOneDnnTraceStep) -- the LAYOUT/1
 *        copy-facts probe (onednnLayoutCopyFacts.h) records what each copy ran
 */
dnnl::memory loadDataToMklStream(NDArray& array, const dnnl::engine& engine, const dnnl::stream& stream,
                                 const dnnl::memory::desc& user_md, const dnnl::memory::desc& primitive_md,
                                 dnnl::memory& arg, std::string* trace = nullptr);

// "<dims>/<strides>/<type>" of a plain memory descriptor, e.g. 16x16/1,16/f32.
std::string oneDnnMdText(const dnnl::memory::desc& md);

// Appends one "<step>:<impl>[<source>-><target md>]" entry to `trace` (';'-separated): the record a traced oneDNN
// copy keeps of each primitive it ran and the implementation oneDNN chose.
void appendOneDnnTraceStep(std::string& trace, const std::string& step, const char* impl, const std::string& source,
                           const dnnl::memory::desc& target);

/**
 * @brief This function checks adittional ONEDNN pooling requirements
 *
 * Decode is no longer performed here: `contract` is the already-decoded
 * CONVOLUTION-category row contract (kernel/stride/dilation/padBefore/
 * isNCHW/rank) built once by the caller via onednnConvolutionContract --
 * this function only applies oneDNN's own additional pooling admission
 * rule on top of it (pad_r + stride >= 0, replicating the check oneDNN
 * itself added since v1.8: https://github.com/oneapi-src/oneDNN/blob/master/src/common/pooling.cpp#L108-L110).
 *
 * @param reqs Requirements block to store the check result
 * @param contract decoded CONVOLUTION contract for this pooling invocation
 * @param in in NDArray
 * @param out out NDArray
 */
void checkPoolingONEDNN(Requirements& reqs, const kernelspec::ConvolutionContract& contract, sd::NDArray* in,
                        sd::NDArray* out);

/**
 * @brief Decodes the CONVOLUTION-category row contract (ConvolutionContract.h)
 * for this op invocation's own iArgs, replacing a per-helper INT_ARG decode
 * and local SAME-padding recompute with the one central kernelspec decode
 * every other compiled lane (Triton, Vulkan, RowDispatchSelect) agrees on.
 *
 * The operand roles (data, weights, bias, upstream gradient) are resolved
 * centrally (kernelspec::describeEagerConvolutionContract over the call's
 * EagerInvocation), exactly as the plan's convolution dispatch resolves them:
 * a _bp op is described against its upstream gradient, never its own gradI
 * output; the pooling expansions have no weights. The helper passes only its
 * output 0, never a hand-picked operand shape or type.
 *
 * @param block Context block this op invocation runs in.
 * @param opHash the invoking PlatformHelper's own hash() -- resolves the
 *        central KernelSpec row.
 * @param output the op's output 0 (gradI for a _bp op).
 */
kernelspec::ConvolutionContract onednnConvolutionContract(sd::graph::Context& block, sd::LongType opHash,
                                                           sd::NDArray* output);

/**
 * @brief oneDNN's declared consumer profile of a region's own bias and activation
 * (EpilogueDescriptor.h): the CONTRACT_EPILOGUE/1 members the matmul primitive applies as its
 * native bias plus an eltwise post-op, and the standalone eltwise rows' activation facts. A
 * region whose own epilogue this profile does not admit in full is declined before the call.
 *   - bias: the primitive's native bias argument. oneDNN adds it to the
 *     accumulator BEFORE any eltwise_linear (alpha) / sum (beta) post-op, so
 *     only an identity linear part fuses (appliesAfterLinear = false).
 *   - GELU_SIGMOID: eltwise_swish(1.702f) -- swish(k, x) = x * sigmoid(k*x),
 *     this framework's gelu formula. SILU: eltwise_swish(1).
 *   - SIGMOID / TANH / GELU_TANH: eltwise_logistic / eltwise_tanh /
 *     eltwise_gelu_tanh, the same functions (gelu_tanh is
 *     0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3))), PreciseGELU's formula);
 *     NaN propagates and -0 stays -0 in both.
 *   - LEAKY_RELU: eltwise_relu(alpha) = s > 0 ? s : alpha * s, native's
 *     x < 0 ? alpha * x : x for every x -- NaN, and -0 (alpha * -0 = -0) --
 *     only for a finite alpha > 0: alpha == 0 is the max(src, 0) jit kernel
 *     (NaN returns 0) and a negative alpha turns -0 into +0.
 *   - RELU: declared with the pick rule of oneDNN's alpha == 0 relu (jit
 *     eltwise injector: max(src, 0) with the zero as the second operand,
 *     i.e. NaN and ties return the zero). Native relu (select(x < 0, 0, x))
 *     returns the element for NaN and -0, so admission rejects it.
 *   - CLAMP: declared with eltwise_clip's rule (max(s, lo) then min(., hi),
 *     the jit max/min returning the bound for NaN and ties): NaN gives the LOW
 *     bound. Native clip_by_value / hardtanh keep NaN and relu6 gives the high
 *     bound, so admission rejects every native clamp.
 *   - ELU, HARD_SWISH, GELU_ERF: not declared. oneDNN's elu computes
 *     alpha * (exp(x) - 1), not native's expm1 (cancellation near 0, and -0
 *     becomes +0); no native row computes hardswish or the erf gelu.
 *   - numerics: oneDNN adds the bias and evaluates the activation
 *     once in f32 before the single conversion to dst -- a declared relaxation
 *     of native's stored product, interior storage rounding and sd_exp clamp
 *     for HALF/BFLOAT16 storage (the identity for FLOAT32).
 * There is no residual stage: a region's own epilogue binds no residual operand.
 */
const kernelspec::EpilogueConsumerProfile& onednnEpilogueProfile();

/**
 * @brief ADR-0159 B6 item 5: THE one oneDNN data-layout table (spatial rank
 * 1/2/3, channelsFirst) -> dnnl::memory::format_tag, built on
 * kernelspec::vendorRankLayoutTag (VendorLayoutMap.h). onednnConvolution.cpp's
 * own dataFormatTag and onednnPrimitives.cpp's poolGeometry both call this
 * instead of each keeping an independent copy of the same ncw/nchw/ncdhw
 * (channels-first) vs. nwc/nhwc/ndhwc (channels-last) switch. NOT used by
 * batchnormGeometry (onednnPrimitives.cpp), which is mid-fix under the
 * NormContract SUPPLIED_MOMENTS channel-axis campaign.
 */
dnnl::memory::format_tag onednnDataFormatTag(int spatialRank, bool channelsFirst);

/**
 * @brief The oneDNN (dnnl::algorithm, alpha, beta) triple a central
 * EpilogueActivation (with its parameters) maps onto. THE one table: every
 * standalone eltwise_forward / eltwise_backward primitive (OneDnnEltwisePrimitive's
 * buildEltwiseForward, OneDnnMatmulPrimitive's unfused region activation, the
 * derived ELEMENTWISE/1 delegation executor -- ADR-0155 Section 9 step 3)
 * reads this same function rather than each keeping its own switch. Throws
 * for an activation with no mapping (NONE).
 */
struct OnednnEltwiseAlgorithm {
  dnnl::algorithm algorithm;
  float alpha = 0.f;
  float beta = 0.f;
};
OnednnEltwiseAlgorithm onednnActivationAlgorithm(const kernelspec::EpilogueDescriptor& activation,
                                                 const char* consumer);

/**
 * @brief ADR-0159 B6 item 4: whether kOnednnActivationTable's row for `activation`
 * admits `type` as an ELEMENTWISE/1 FORWARD (BACKWARD) operand -- the same per-activation dtype
 * fact onednnPrimitives.cpp's two admission switches used to restate as an inline
 * `x->dataType() != DataType::FLOAT32` / `wideStorageOk()` membership check. Returns false (not a
 * throw) for an activation the table does not cover for this direction, matching the switches'
 * own "falls through to the default no-entry rejection" behavior. Does NOT replace the WIDE
 * cases' runtime ISA gate (oneDnnIsaComputes) -- callers still run that separately.
 */
bool onednnActivationForwardAllowed(kernelspec::EpilogueActivation activation, sd::DataType type);
bool onednnActivationBackwardAllowed(kernelspec::EpilogueActivation activation, sd::DataType type);

/**
 * @brief epilogueActivationBit() of every activation whose oneDNN eltwise algorithm approximates
 * native's transcendental rather than reproducing it. The one source of that fact: the standalone
 * ELEMENTWISE/1 rows (onednnOps.cpp) declare approximateTranscendental from it, and
 * onednnEpilogueProfile() states it as the post-ops' approximateActivations.
 */
uint32_t onednnApproximateActivationMask();

}  // namespace onednnUtils
SD_BACKEND_ROOT_INLINE_NAMESPACE_END
}  // namespace sd

#endif  // DEV_TESTS_MKLDNNUTILS_H
