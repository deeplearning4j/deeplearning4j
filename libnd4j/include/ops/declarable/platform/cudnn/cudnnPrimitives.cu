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
// ADR-0159 Section 3a: cuDNN composed-backend primitives. See
// cudnnPrimitives.h for the design note. activationCUDNN / activationBpCUDNN
// / reduceTensorCUDNN are lifted verbatim from the deleted activations.cu /
// reduce.cu (ADR-0155 Section 9's own pilot bodies); only their call sites
// changed (DelegationMappedExecutor -> kernelspec::VendorPrimitive).
//

#include "cudnnPrimitives.h"
#include "CudnnVersionProvider.h"

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/BatchnormAffineTerms.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/LibrarySemanticsProbe.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/VendorActivationMap.h>
#include <graph/kernelspec/VendorLayoutMap.h>
#include <graph/kernelspec/RowDispatch.h>
#include <execution/cuda/VendorWorkspace.h>
#include <helpers/DebugHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/clamp_vendor_fixup.h>
#include <ops/declarable/helpers/lrn.h>

#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
// ── Lifted free functions (unchanged from activations.cu / reduce.cu) ──────

std::string activationCudnnOperandRejection(const std::vector<NDArray*>& arrays) {
  const std::string operands = cudnnOperandRejection("cuDNN activation", arrays, CudnnFamily::ACTIVATION);
  if (!operands.empty()) return operands;
  if (!cudnnElementwiseUsable(arrays))
    return "operands do not share one shape describable by one elementwise cuDNN tensor descriptor (dense "
           "row-major or strided rank <= 5)";
  return "";
}

static const void* activationScale(NDArray* array, const float& v32, const double& v64) {
  return cudnnScalingFactor(array->dataType(), v32, v64);
}

void activationCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, cudnnActivationMode_t mode,
                     double coef) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  CudnnTensor x, z;
  setCudnnElementwiseTensors({input, output}, {&x, &z});

  ActivationDesc actDesc;
  actDesc.set(mode, CUDNN_PROPAGATE_NAN, coef);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;

  NDArray::prepareSpecialUse({output}, {input});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnActivationForward),
      cudnnActivationForward(*handle, actDesc, activationScale(output, alpha32, alpha64), x, input->specialBuffer(),
                             activationScale(output, beta32, beta64), z, output->specialBuffer()));
  NDArray::registerSpecialUse({output}, {input});
}

void activationBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                       cudnnActivationMode_t mode, double coef) {
  std::vector<LongType> yShape;
  for (int i = 0; i < input->rankOf(); ++i) yShape.push_back(input->sizeAt(i));
  NDArray y('c', yShape, input->dataType(), input->getContext());
  activationCUDNN(context, input, &y, mode, coef);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  CudnnTensor xDesc, yDesc, dyDesc, dxDesc;
  setCudnnElementwiseTensors({input, &y, gradO, gradI}, {&xDesc, &yDesc, &dyDesc, &dxDesc});

  ActivationDesc actDesc;
  actDesc.set(mode, CUDNN_PROPAGATE_NAN, coef);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;

  NDArray::prepareSpecialUse({gradI}, {input, &y, gradO});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnActivationBackward),
      cudnnActivationBackward(*handle, actDesc, activationScale(gradI, alpha32, alpha64), yDesc, y.specialBuffer(),
                              dyDesc, gradO->specialBuffer(), xDesc, input->specialBuffer(),
                              activationScale(gradI, beta32, beta64), dxDesc, gradI->specialBuffer()));
  NDArray::registerSpecialUse({gradI}, {input, &y, gradO});
}

std::string reduceCudnnOperandRejection(NDArray* input, NDArray* output) {
  if (output == nullptr) return "cuDNN reduce: no output";
  return cudnnOperandRejection("cuDNN reduce", {input, output}, CudnnFamily::REDUCE, 1, 8);
}

struct ReduceTensorDesc {
  MOVEONLY_DESC_FULL_IMPL(ReduceTensorDesc, ReduceTensorDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetReduceTensorDescriptor),
                            cudnnSetReduceTensorDescriptor(desc, std::forward<Args>(args)...));
  }
};

void reduceTensorCUDNN(const LaunchContext* context, NDArray* input, NDArray* output,
                       const std::vector<LongType>& dimensions, cudnnReduceTensorOp_t reduceOp, bool keepDims) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(input->dataType());
  const int rank = input->rankOf();

  constexpr int kMaxDims = 8;
  constexpr int kMinDims = 4;
  if (rank < 1 || rank > kMaxDims) THROW_EXCEPTION("reduceTensorCUDNN: input rank must be in [1, 8]");
  bool reduced[kMaxDims] = {};
  for (const auto& d : dimensions) {
    const LongType axis = d < 0 ? d + rank : d;
    if (axis < 0 || axis >= rank) THROW_EXCEPTION("reduceTensorCUDNN: reduction axis out of range");
    reduced[axis] = true;
  }
  int keptCount = 0;
  for (int i = 0; i < rank; i++) keptCount += reduced[i] ? 0 : 1;
  const int outRank = output->rankOf();
  const bool oneToOne = outRank == rank;
  if ((keepDims && !oneToOne) || (keptCount > 0 && !oneToOne && outRank != keptCount))
    THROW_EXCEPTION("reduceTensorCUDNN: output rank matches neither the kept nor the collapsed reduction shape");

  const int nbDims = rank < kMinDims ? kMinDims : rank;
  const int pad = nbDims - rank;
  int xDims[kMaxDims], xStrides[kMaxDims], yDims[kMaxDims], yStrides[kMaxDims];
  int outAxis = outRank - 1;
  for (int i = nbDims - 1; i >= 0; --i) {
    const int innerX = i == nbDims - 1 ? 1 : xDims[i + 1] * xStrides[i + 1];
    const int innerY = i == nbDims - 1 ? 1 : yDims[i + 1] * yStrides[i + 1];
    const int axis = i - pad;
    if (axis < 0) {
      xDims[i] = 1;
      xStrides[i] = innerX;
      yDims[i] = 1;
      yStrides[i] = innerY;
      continue;
    }
    xDims[i] = static_cast<int>(input->sizeAt(axis));
    xStrides[i] = xDims[i] == 1 ? innerX : static_cast<int>(input->strideAt(axis));
    if (reduced[axis] || keptCount == 0) {
      yDims[i] = 1;
      yStrides[i] = innerY;
      continue;
    }
    yDims[i] = xDims[i];
    const LongType outStride = output->strideAt(oneToOne ? axis : outAxis--);
    yStrides[i] = yDims[i] == 1 ? innerY : static_cast<int>(outStride);
  }

  CudnnTensor xDesc;
  xDesc.set(dataType, nbDims, xDims, xStrides);
  CudnnTensor yDesc;
  yDesc.set(dataType, nbDims, yDims, yStrides);

  ReduceTensorDesc reduceDesc;
  cudnnDataType_t compType = cudnnComputeType(input->dataType());
  // SUM/PROD propagate NaN, matching the rows' kReduceNanPropagatesPolicy. MAX/MIN/AMAX skip NaN
  // (CUDNN_NOT_PROPAGATE_NAN), which is not the first-NaN-exact policy those rows pin (ADR-0182);
  // kCudnnReduceSemantics declares the skip, so CudnnReducePrimitive::capability declines them for a
  // floating accumulator through reduceMonoidLegality.
  const bool skipToIdentity = reduceOp == CUDNN_REDUCE_TENSOR_MIN || reduceOp == CUDNN_REDUCE_TENSOR_MAX ||
                              reduceOp == CUDNN_REDUCE_TENSOR_AMAX;
  cudnnNanPropagation_t nanOpt = skipToIdentity ? CUDNN_NOT_PROPAGATE_NAN : CUDNN_PROPAGATE_NAN;
  cudnnReduceTensorIndices_t indices = CUDNN_REDUCE_TENSOR_NO_INDICES;
  cudnnIndicesType_t indicesType = CUDNN_32BIT_INDICES;
  reduceDesc.set(reduceOp, compType, nanOpt, indices, indicesType);

  size_t wsSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetReductionWorkspaceSize),
                          cudnnGetReductionWorkspaceSize(*handle, reduceDesc, xDesc, yDesc, &wsSize));
  VendorWorkspace ws(context, wsSize, "reduceTensorCUDNN workspace");
  void* wsData = ws.data();

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* alpha = cudnnScalingFactor(input->dataType(), alpha32, alpha64);
  const void* beta = cudnnScalingFactor(input->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({output}, {input});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnReduceTensor),
                          cudnnReduceTensor(*handle, reduceDesc, nullptr, 0, wsData, wsSize, alpha, xDesc,
                                            input->specialBuffer(), beta, yDesc, output->specialBuffer()));
  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
// swish(beta, x) = x * sigmoid(beta * x) via cuDNN's CUDNN_ACTIVATION_SWISH (8.0+), beta set
// EXPLICITLY (cuDNN >= 8.2) through cudnnSetActivationDescriptorSwishBeta rather than relying on
// the descriptor default. silu(x) is this function at swishBeta=1.0 -- lifted from the deleted
// hand-written PLATFORM_IMPL(silu, ENGINE_CUDA) in transform.cu, same descriptor sequence, now
// reached only through the ELEMENTWISE/1 "activation" == SILU row below (fixed beta=1.0) or ==
// SWISH row (ADR-0159 G18 part 3: generic runtime beta, offered.activationAlpha).
// Both declare approximateTranscendental=true exactly the way oneDNN's ELU/SOFTPLUS rows do (a
// vendor transcendental, sigmoid, is in the loop): a report fact that selects the parity tolerance.
#if CUDNN_VERSION >= 8000
static void activationSwishCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, double swishBeta) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  CudnnTensor x, z;
  setCudnnElementwiseTensors({input, output}, {&x, &z});

  ActivationDesc actDesc;
  actDesc.set(CUDNN_ACTIVATION_SWISH, CUDNN_PROPAGATE_NAN, swishBeta);
#if CUDNN_VERSION >= 8200
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetActivationDescriptorSwishBeta),
                          cudnnSetActivationDescriptorSwishBeta(actDesc, swishBeta));
#endif

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;

  NDArray::prepareSpecialUse({output}, {input});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnActivationForward),
      cudnnActivationForward(*handle, actDesc, activationScale(output, alpha32, alpha64), x, input->specialBuffer(),
                             activationScale(output, beta32, beta64), z, output->specialBuffer()));
  NDArray::registerSpecialUse({output}, {input});
}
#endif

namespace {
// ADR-0159 B6 item 4: the RELU/SIGMOID/TANH arms below all reach cuDNN through the ONE uniform
// activationCUDNN(ctx, x, z, mode, coef) call with coef defaulted to 0.0 (VendorActivationParamRule::FIXED,
// fixedParam0 == 0.0 -- the same default the deleted per-case switch relied on implicitly). This table
// is a verbatim transcription of that switch's three mapped cases; zero behavior change. SILU and
// SWISH (ADR-0159 G18 part 3) are deliberately NOT rows here: both reach
// activationSwishCUDNN, a DIFFERENT function with its own version gate (#if CUDNN_VERSION >= 8000)
// and descriptor sequence (CUDNN_ACTIVATION_SWISH + an explicit beta set -- SILU fixed at 1.0, SWISH
// from offered.activationAlpha), so they stay special cases in capability()/run() below rather than
// forcing this table to carry a second dispatch shape for two rows. No row is fusibleAsEpilogue:
// cuDNN's delegated convolution and matmul carry no epilogue (an activation after the vendor
// call is a second vendor call).
using CudnnActivationRow = kernelspec::VendorActivationRow<cudnnActivationMode_t>;

// Scoped enum aliases match mkldnnUtils.cpp's: a stray true/false literal can no longer silently
// land in the wrong column.
using EF = kernelspec::EpilogueFusible;
constexpr CudnnActivationRow kCudnnActivationTable[] = {
    {kernelspec::EpilogueActivation::RELU, CUDNN_ACTIVATION_RELU, kernelspec::VendorActivationParamRule::FIXED, 0.0,
     0.0, EF::NO, 0, 0},
    // CUDNN_ACTIVATION_CLIPPED_RELU's lower bound is hardwired at 0 and its coef is the ceiling; the
    // standalone capability() checks offered.clampLow == 0.0 before this row is read.
    {kernelspec::EpilogueActivation::CLAMP, CUDNN_ACTIVATION_CLIPPED_RELU,
     kernelspec::VendorActivationParamRule::CLAMP_HIGH, 0.0, 0.0, EF::NO, 0, 0},
    {kernelspec::EpilogueActivation::SIGMOID, CUDNN_ACTIVATION_SIGMOID, kernelspec::VendorActivationParamRule::FIXED,
     0.0, 0.0, EF::NO, 0, 0},
    {kernelspec::EpilogueActivation::TANH, CUDNN_ACTIVATION_TANH, kernelspec::VendorActivationParamRule::FIXED, 0.0,
     0.0, EF::NO, 0, 0},
};
constexpr size_t kCudnnActivationTableCount = sizeof(kCudnnActivationTable) / sizeof(kCudnnActivationTable[0]);
}  // namespace

//////////////////////////////////////////////////////////////////////////
// ── CudnnActivationPrimitive: ELEMENTWISE/1 ─────────────────────────────
// Mechanical restatement of activations.cu's deleted CudnnActivationExecutor:
// same two admission checks (dtype/layout, then the resolved "activation"
// attribute restricted to RELU/SIGMOID/TANH/SILU), same vendor call.
//
// ADR-0159: decodes through the central kernelspec::decodeOfferedActivation (every
// ELEMENTWISE/1 ACTIVATION call carries its five attributes regardless of which this primitive
// actually reads) rather than this file's own partial "activation"-only lookup, so cuDNN shares
// ONE decode with every other delegation backend instead of a second, narrower copy that could
// silently drift from the others' admitted attribute shape.
//
// ADR-0159 B6 item 4: the RELU/SIGMOID/TANH leg below reads kCudnnActivationTable instead of
// restating the mode-enum switch inline (see the table's doc comment above); SILU stays a direct
// special case for the reason explained there.

namespace {
// The offered ELEMENTWISE/1 activation of `call`, decoded once per call through its DelegationCallState.
const kernelspec::OfferedActivationRegion& cudnnOfferedActivation(const kernelspec::ResolvedProgramCall& call,
                                                                  kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::OfferedActivationRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeOfferedActivationRegion(c); });
}
}  // namespace

std::string CudnnActivationPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                  const std::vector<NDArray*>& inputs,
                                                  const std::vector<NDArray*>& outputs,
                                                  kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 1 || outputs.size() != 1)
    return "cuDNN ELEMENTWISE activation needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (z == nullptr) return "cuDNN activation: no output";
  const std::string operands = activationCudnnOperandRejection({x, z});
  if (!operands.empty()) return operands;

  const kernelspec::OfferedActivationRegion& region = cudnnOfferedActivation(call, state);
  if (!region.ok()) return region.reason;
  const kernelspec::EpilogueDescriptor& offered = region.offered;
#if CUDNN_VERSION >= 8000
  if (offered.activation == kernelspec::EpilogueActivation::SILU ||
      offered.activation == kernelspec::EpilogueActivation::SWISH)
    return std::string();
#endif
  // CUDNN_ACTIVATION_CLIPPED_RELU cannot express a nonzero lower bound (the vendor lacks that op).
  if (offered.activation == kernelspec::EpilogueActivation::CLAMP && offered.clampLow != 0.0)
    return "cuDNN CLIPPED_RELU requires a zero lower bound";
  if (kernelspec::vendorActivationRowOf(kCudnnActivationTable, kCudnnActivationTableCount, offered.activation) !=
      nullptr)
    return std::string();
  return std::string("cuDNN ELEMENTWISE has no entry for ") +
         kernelspec::epilogueActivationName(offered.activation);
}

Status CudnnActivationPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                     const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                                     kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const kernelspec::OfferedActivationRegion& region = cudnnOfferedActivation(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN ELEMENTWISE run: " + region.reason);
  const kernelspec::EpilogueDescriptor& offered = region.offered;
#if CUDNN_VERSION >= 8000
  if (offered.activation == kernelspec::EpilogueActivation::SILU) {
    activationSwishCUDNN(x->getContext(), x, z, 1.0);
    return Status::OK;
  }
  if (offered.activation == kernelspec::EpilogueActivation::SWISH) {
    activationSwishCUDNN(x->getContext(), x, z, static_cast<double>(offered.activationAlpha));
    return Status::OK;
  }
#endif
  const CudnnActivationRow* row =
      kernelspec::vendorActivationRowOf(kCudnnActivationTable, kCudnnActivationTableCount, offered.activation);
  if (row == nullptr) throw std::runtime_error("cuDNN ELEMENTWISE run: unexpected activation reached after admission");
  double param0, param1;
  kernelspec::vendorActivationParams(*row, offered, param0, param1);
  if (offered.activation == kernelspec::EpilogueActivation::CLAMP) {
    // CLIPPED_RELU picks its own signed zero, flushes subnormals and has its own NaN rule; native's
    // clamp (compare words, clampNan) recomputes those cells (clamp_vendor_fixup.h).
    helpers::clampThroughVendor(x->getContext(), x, z, offered, [&](NDArray* result) {
      activationCUDNN(x->getContext(), x, result, row->code, param0);
    });
    return Status::OK;
  }
  activationCUDNN(x->getContext(), x, z, row->code, param0);
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnActivationGradientPrimitive: ELEMENTWISE_BINARY/1 (ACTIVATION_GRADIENT) ──
// API inputs (x, gradO) -> gradI. Shares activationBpCUDNN with the deleted
// hand-written elu_bp.

namespace {
// The ACTIVATION_GRADIENT region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ElementwiseBinaryRegion& activationGradientRegion(const kernelspec::ResolvedProgramCall& call,
                                                                    kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ElementwiseBinaryRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeActivationGradientRegion(c); });
}
}  // namespace

std::string CudnnActivationGradientPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                          const std::vector<NDArray*>& inputs,
                                                          const std::vector<NDArray*>& outputs,
                                                          kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1)
    return "cuDNN ELEMENTWISE_BINARY activation_gradient needs exactly (x, gradO) and one result";
  NDArray* x = inputs[0];
  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  if (gradI == nullptr) return "cuDNN activation_gradient: no output";
  const std::string operands = activationCudnnOperandRejection({x, gradO, gradI});
  if (!operands.empty()) return operands;

  const kernelspec::ElementwiseBinaryRegion& region = activationGradientRegion(call, state);
  if (!region.ok()) return region.reason;
  switch (region.activation) {
    case kernelspec::EpilogueActivation::ELU:
    case kernelspec::EpilogueActivation::RELU:
    case kernelspec::EpilogueActivation::SIGMOID:
    case kernelspec::EpilogueActivation::TANH:
      return std::string();
    case kernelspec::EpilogueActivation::CLAMP:
      // CUDNN_ACTIVATION_CLIPPED_RELU's lower bound is hardwired at 0 (the vendor lacks a nonzero floor).
      if (region.clampLow != 0.0) return "cuDNN CLIPPED_RELU gradient requires a zero lower bound";
      return std::string();
    default:
      return std::string("cuDNN activation_gradient has no entry for ") +
             kernelspec::epilogueActivationName(region.activation);
  }
}

Status CudnnActivationGradientPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                             const std::vector<NDArray*>& inputs,
                                             const std::vector<NDArray*>& outputs,
                                             kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  const kernelspec::ElementwiseBinaryRegion& region = activationGradientRegion(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN activation_gradient run: " + region.reason);
  cudnnActivationMode_t mode;
  double coef = 0.0;
  switch (region.activation) {
    case kernelspec::EpilogueActivation::ELU:
      mode = CUDNN_ACTIVATION_ELU;
      coef = region.activationAlpha;
      break;
    case kernelspec::EpilogueActivation::RELU:
      mode = CUDNN_ACTIVATION_RELU;
      break;
    case kernelspec::EpilogueActivation::SIGMOID:
      mode = CUDNN_ACTIVATION_SIGMOID;
      break;
    case kernelspec::EpilogueActivation::TANH:
      mode = CUDNN_ACTIVATION_TANH;
      break;
    case kernelspec::EpilogueActivation::CLAMP:
      mode = CUDNN_ACTIVATION_CLIPPED_RELU;
      coef = region.clampHigh;
      break;
    default:
      throw std::runtime_error("cuDNN activation_gradient run: unexpected activation reached after admission");
  }
  // The vendor runs on every element; native's gradient replaces every cell it is not exact on by construction
  // (clamp_vendor_fixup.h's activationGradientVendorFixup), so the result is native's.
  helpers::activationGradientThroughVendor(x->getContext(), x, gradO, gradI, region, [&](NDArray* result) {
    activationBpCUDNN(x->getContext(), x, gradO, result, mode, coef);
  });
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnNormPrimitive: NORM/1 ───────────────────────────────────────────
// Serves forward BATCHNORM (inputs: x, mean, variance, [gamma], [beta];
// output: output 0 only) and SOFTMAX_BP (inputs: x [unused by the vendor
// call, shape placeholder], gradO, softmax output s; output: gradI).
// batchnorm_bp is NOT mapped for cuDNN -- see cudnnPrimitives.h's own
// comment and the preserved "No batchnorm_bp helper" reasoning below.
//
// No batchnorm_bp helper: cudnnBatchNormalizationBackward differentiates
// through the statistics of the CURRENT batch (it recomputes them when no
// saved mean/inverse-variance matching THIS SAME forward call is passed),
// while native batchnorm_bp differentiates the op as defined, with the
// caller's own (possibly unrelated, e.g. running/population) mean and
// variance. The two agree only when the supplied statistics happen to
// equal the batch statistics, which no admission check can know without
// reading the data.

namespace {

// Lifted verbatim from the deleted batchnorm.cu's batchnormCUDNN.
void batchnormForwardCUDNN(const LaunchContext* context, NDArray* input, NDArray* mean, NDArray* variance,
                           NDArray* gamma, NDArray* beta, NDArray* output, const double epsilon,
                           const bool isSpatialMode) {
  const cudnnDataType_t dataType = cudnnDataType(input->dataType());
  const LongType xRank = input->rankOf();

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  auto* xShapePtr = input->getShapeAsVectorInt();
  const std::vector<int> xShape = *xShapePtr;
  delete xShapePtr;

  std::vector<int> paramsShape, paramsStrides;
  if (isSpatialMode) {
    const int iC = static_cast<int>(mean->lengthOf());
    const int stride0 = static_cast<int>(mean->strideAt(0));
    paramsShape = xRank == 4 ? std::vector<int>({1, iC, 1, 1}) : std::vector<int>({1, iC, 1, 1, 1});
    paramsStrides = xRank == 4 ? std::vector<int>({iC * stride0, stride0, 1, 1})
                               : std::vector<int>({iC * stride0, stride0, 1, 1, 1});
  } else {
    auto* meanShapePtr = mean->getShapeAsVector();
    paramsShape = std::vector<int>(meanShapePtr->begin(), meanShapePtr->end());
    delete meanShapePtr;
    paramsStrides = xRank == 4
                    ? std::vector<int>({static_cast<int>(mean->strideAt(0)), static_cast<int>(mean->strideAt(1)),
                                        static_cast<int>(mean->strideAt(2)), static_cast<int>(mean->strideAt(3))})
                    : std::vector<int>({static_cast<int>(mean->strideAt(0)), static_cast<int>(mean->strideAt(1)),
                                        static_cast<int>(mean->strideAt(2)), static_cast<int>(mean->strideAt(3)),
                                        static_cast<int>(mean->strideAt(4))});
  }

  std::vector<int> xStrides = {static_cast<int>(input->strideAt(0)), static_cast<int>(input->strideAt(1)),
                               static_cast<int>(input->strideAt(2)), static_cast<int>(input->strideAt(3))};
  std::vector<int> zStrides = {static_cast<int>(output->strideAt(0)), static_cast<int>(output->strideAt(1)),
                               static_cast<int>(output->strideAt(2)), static_cast<int>(output->strideAt(3))};
  if (xRank > 4) {
    xStrides.push_back(static_cast<int>(input->strideAt(4)));
    zStrides.push_back(static_cast<int>(output->strideAt(4)));
  }

  CudnnTensor x;
  x.set(dataType, xRank, xShape.data(), xStrides.data());
  CudnnTensor z;
  z.set(dataType, xRank, xShape.data(), zStrides.data());
  CudnnTensor params;
  params.set(dataType, xRank, paramsShape.data(), paramsStrides.data());

  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* ptrAlpha =
      cudnnScalingFactor(output->dataType(), alpha32, alpha64);
  const void* ptrBeta =
      cudnnScalingFactor(output->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({output}, {input, mean, variance, gamma, beta});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBatchNormalizationForwardInference),
      cudnnBatchNormalizationForwardInference(*handle, isSpatialMode ? CUDNN_BATCHNORM_SPATIAL
                                                                      : CUDNN_BATCHNORM_PER_ACTIVATION,
                                              ptrAlpha, ptrBeta, x, input->specialBuffer(), z,
                                              output->specialBuffer(), params, gamma->specialBuffer(),
                                              beta->specialBuffer(), mean->specialBuffer(),
                                              variance->specialBuffer(), epsilon));
  NDArray::registerSpecialUse({output}, {input, mean, variance, gamma, beta});
}

}  // namespace

namespace {
// The NORM/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::NormRegion& cudnnNormRegion(const kernelspec::ResolvedProgramCall& call,
                                              kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::NormRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeNormRegion(c); });
}

// softmax / log_softmax forward (NORM/1 SOFTMAX and LOG_SOFTMAX rows): one cudnnSoftmaxForward over axis `dim`
// (descriptor slot 1, setCudnnSoftmaxTensors). An input sharing the output's buffer is read from a dense copy, so the
// vendor never reads an element it already wrote; operands no cuDNN descriptor describes (a strided view of rank > 4)
// run through dense C copies, the output copied back. Staging is an exact element copy and never a decline.
void softmaxForwardCUDNN(NDArray* x, NDArray* z, int dim, bool isLog) {
  const bool aliased = x == z || x->getDataBuffer() == z->getDataBuffer();
  if (aliased || !cudnnSoftmaxDescribable({x, z}, dim)) {
    std::vector<LongType> dims(static_cast<size_t>(x->rankOf()));
    for (int i = 0; i < x->rankOf(); ++i) dims[static_cast<size_t>(i)] = x->sizeAt(i);
    NDArray input('c', dims, x->dataType(), z->getContext());
    input.assign(x);
    if (cudnnSoftmaxDescribable({&input, z}, dim)) {
      softmaxForwardCUDNN(&input, z, dim, isLog);
      return;
    }
    NDArray output('c', dims, z->dataType(), z->getContext());
    softmaxForwardCUDNN(&input, &output, dim, isLog);
    z->assign(&output);
    return;
  }
  auto* context = z->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, vendorOpStream(context)));

  CudnnTensor xDesc, zDesc;
  setCudnnSoftmaxTensors({x, z}, {&xDesc, &zDesc}, dim);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* ptrAlpha = cudnnScalingFactor(z->dataType(), alpha32, alpha64);
  const void* ptrBeta = cudnnScalingFactor(z->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({z}, {x});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnSoftmaxForward),
      cudnnSoftmaxForward(*handle, isLog ? CUDNN_SOFTMAX_LOG : CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL,
                          ptrAlpha, xDesc, x->specialBuffer(), ptrBeta, zDesc, z->specialBuffer()));
  NDArray::registerSpecialUse({z}, {x});
}
}  // namespace

std::string CudnnNormPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                           const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& outputs,
                                           kernelspec::DelegationCallState& state) const {
  const kernelspec::NormRegion& region = cudnnNormRegion(call, state);
  if (!region.ok()) return region.reason;

  switch (region.kind) {
    case kernelspec::NormRegionKind::BATCHNORM: {
      if (inputs.size() < 3 || inputs.size() > 5 || outputs.size() != 1)
        return "cuDNN NORM batchnorm needs (x, mean, variance[, gamma][, beta]) and one output";
      {
        // Which of gamma / beta the operands after the variance are (a three-operand call carries exactly one).
        const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
        if (!terms.ok()) return "cuDNN NORM batchnorm: " + terms.reason;
      }
      // The feature axes (NormRegion::featureAxes, decoded centrally), never
      // region.axes -- for batchnorm that is the reduced complement.
      {
        const auto& features = region.featureAxes;
        const LongType rank = inputs[0]->rankOf();
        const bool spatial = features.size() == 1 && (features[0] == 1 || features[0] == rank - 1);
        const bool perActivation = static_cast<LongType>(features.size()) + 1 == rank && features[0] == 1;
        if (!spatial && !perActivation)
          return "cuDNN NORM batchnorm needs one channel axis at 1 or last (spatial) or every non-batch axis "
                 "(per-activation)";
      }
      // Checked as two separate uniform-dtype groups, not one over the whole
      // `inputs` list: a registered row may pin the data operand's storage
      // dtype (HALF) independently of the moments' accumulator dtype
      // (FLOAT32) -- VendorOperandRule::uniformType (default true) requires
      // every operand in ONE call to share operand 0's dtype, so checking
      // {x, output} and {mean, variance, [gamma, beta]} together would wrongly
      // reject every mixed-precision row this primitive's own cudnnNormRows
      // registers.
      const std::string dataOperands =
          cudnnOperandRejection("cuDNN batchnorm (data)", {inputs[0], outputs[0]}, CudnnFamily::NORM);
      if (!dataOperands.empty()) return dataOperands;
      std::vector<NDArray*> moments(inputs.begin() + 1, inputs.end());
      const std::string momentOperands =
          cudnnOperandRejection("cuDNN batchnorm (moments)", moments, CudnnFamily::NORM);
      if (!momentOperands.empty()) return momentOperands;
      if (inputs[0]->rankOf() != 4 && inputs[0]->rankOf() != 5)
        return "cuDNN NORM batchnorm needs rank 4 or 5 input";
      return std::string();
    }
    case kernelspec::NormRegionKind::SOFTMAX_BP: {
      if (inputs.size() != 3 || outputs.size() != 1)
        return "cuDNN NORM softmax_bp needs (x, gradO, s) and one output";
      if (region.axes.size() != 1) return "cuDNN NORM softmax_bp normalizes one axis";
      const std::string operands =
          cudnnOperandRejection("cuDNN softmax_bp", {inputs[1], inputs[2], outputs[0]}, CudnnFamily::NORM);
      if (!operands.empty()) return operands;
      return cudnnSoftmaxDescribable({inputs[1], inputs[2], outputs[0]}, static_cast<int>(region.axes[0]))
                 ? std::string()
                 : "cuDNN softmax_bp operands are not describable by one strided cuDNN tensor descriptor";
    }
    case kernelspec::NormRegionKind::SOFTMAX:
    case kernelspec::NormRegionKind::LOG_SOFTMAX: {
      const char* name =
          region.kind == kernelspec::NormRegionKind::SOFTMAX ? "cuDNN softmax" : "cuDNN log_softmax";
      if (inputs.size() != 1 || outputs.size() != 1) return std::string(name) + " needs (x) and one output";
      if (region.axes.size() != 1) return std::string(name) + " normalizes one axis";
      const std::string operands = cudnnOperandRejection(name, {inputs[0], outputs[0]}, CudnnFamily::NORM);
      if (!operands.empty()) return operands;
      if (!inputs[0]->isSameShape(outputs[0])) return std::string(name) + ": x and z do not share one shape";
      // softmaxForwardCUDNN stages any layout through dense copies; the one limit is cuDNN's int descriptor extents.
      if (inputs[0]->lengthOf() > static_cast<LongType>(std::numeric_limits<int>::max()))
        return std::string(name) + ": more elements than a cuDNN tensor descriptor addresses (int extents)";
      return std::string();
    }
    default:
      return "cuDNN NORM has no entry for this norm_kind";
  }
}

Status CudnnNormPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  const kernelspec::NormRegion& region = cudnnNormRegion(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN NORM run: " + region.reason);

  switch (region.kind) {
    case kernelspec::NormRegionKind::BATCHNORM: {
      NDArray* input = inputs[0];
      NDArray* mean = inputs[1];
      NDArray* variance = inputs[2];
      NDArray* output = outputs[0];
      // gamma and beta are independent (applyScale / applyOffset); an absent one is the 1 / 0 vector below.
      const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
      if (!terms.ok()) throw std::runtime_error("cuDNN NORM run: " + terms.reason);
      NDArray* gamma = terms.gain ? inputs[terms.gammaOperand()] : nullptr;
      NDArray* beta = terms.offset ? inputs[terms.betaOperand()] : nullptr;

      const int inRank = input->rankOf();
      // cuDNN describes the channel as axis 1; a channels-last request (single axis rank-1)
      // is handed over as a permuted view of the same buffers, mirroring the deleted
      // batchnorm.cu exactly.
      const bool spatial = region.featureAxes.size() == 1;
      const bool needPermute = spatial && region.featureAxes[0] == inRank - 1 && region.featureAxes[0] != 1;
      std::unique_ptr<NDArray> tmpInput, tmpOutput, tmpGamma, tmpBeta;
      NDArray* x = input;
      NDArray* z = output;
      if (needPermute) {
        std::vector<LongType> perm =
            inRank == 4 ? std::vector<LongType>({0, 3, 1, 2}) : std::vector<LongType>({0, 4, 1, 2, 3});
        tmpInput.reset(input->permute(perm, false, false));
        tmpOutput.reset(output->permute(perm, false, false));
        x = tmpInput.get();
        z = tmpOutput.get();
      }
      if (gamma == nullptr) {
        tmpGamma.reset(new NDArray(mean->shapeInfo(), false, mean->getContext()));
        gamma = tmpGamma.get();
        *gamma = 1;
      }
      if (beta == nullptr) {
        tmpBeta.reset(new NDArray(mean->shapeInfo(), false, mean->getContext()));
        beta = tmpBeta.get();
        *beta = 0;
      }
      batchnormForwardCUDNN(x->getContext(), x, mean, variance, gamma, beta, z, region.epsilon, spatial);
      return Status::OK;
    }
    case kernelspec::NormRegionKind::SOFTMAX_BP: {
      NDArray* gradO = inputs[1];
      NDArray* s = inputs[2];
      NDArray* gradI = outputs[0];
      const int dim = static_cast<int>(region.axes[0]);

      auto* context = gradI->getContext();
      auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
      auto stream = vendorOpStream(context);
      CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

      CudnnTensor yDesc, dyDesc, dxDesc;
      setCudnnSoftmaxTensors({s, gradO, gradI}, {&yDesc, &dyDesc, &dxDesc}, dim);

      static const float alpha32 = 1.0f, beta32 = 0.0f;
      static const double alpha64 = 1.0, beta64 = 0.0;
      const void* ptrAlpha =
          cudnnScalingFactor(gradI->dataType(), alpha32, alpha64);
      const void* ptrBeta =
          cudnnScalingFactor(gradI->dataType(), beta32, beta64);

      NDArray::prepareSpecialUse({gradI}, {s, gradO});
      CHECK_CUDNN_FAILURE_MSG(
          STRINGIZE(cudnnSoftmaxBackward),
          cudnnSoftmaxBackward(*handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL, ptrAlpha, yDesc,
                               s->specialBuffer(), dyDesc, gradO->specialBuffer(), ptrBeta, dxDesc,
                               gradI->specialBuffer()));
      NDArray::registerSpecialUse({gradI}, {s, gradO});
      return Status::OK;
    }
    case kernelspec::NormRegionKind::SOFTMAX:
    case kernelspec::NormRegionKind::LOG_SOFTMAX:
      softmaxForwardCUDNN(inputs[0], outputs[0], static_cast<int>(region.axes[0]),
                          region.kind == kernelspec::NormRegionKind::LOG_SOFTMAX);
      return Status::OK;
    default:
      throw std::runtime_error("cuDNN NORM run: unexpected norm_kind reached after admission");
  }
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnLrnPrimitive: NORM/1 LOCAL_RESPONSE ─────────────────────────────
// Lifted from lrn.cu's lrnCUDNN (forward only -- see this class's own doc
// comment in cudnnPrimitives.h for why backward is not mapped), substituting
// the DSP-resolved NormRegion's own window/lrnAlphaTimesWindow/beta/bias for
// EagerInvocation/describeEagerNormArguments's.
namespace {

// Local RAII wrapper: MOVEONLY_DESC_FULL_IMPL is a macro (cudnnUtils.h), not
// a shared type, so every TU that needs an LRN descriptor expands its own
// (lrn.cu's own file-local LRNDesc is the other instance).
struct LRNDesc {
  MOVEONLY_DESC_FULL_IMPL(LRNDesc, LRNDescriptor)
  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetLRNDescriptor), cudnnSetLRNDescriptor(desc, std::forward<Args>(args)...));
  }
};

// cudnnSetLRNDescriptor limits (cudnn_ops.h): CUDNN_LRN_MIN_N 1 <= n <=
// CUDNN_LRN_MAX_N 16, k >= CUDNN_LRN_MIN_K 1e-5, beta >= CUDNN_LRN_MIN_BETA
// 0.01 -- the same bound lrn.cu's own (file-local) lrnCudnnParamsUsable
// checks; duplicated here because MOVEONLY_DESC_FULL_IMPL already
// establishes this is a per-TU macro expansion, not a shared type.
bool lrnCudnnParamsUsable(LongType window, double bias, double beta) {
  return window >= 1 && window <= 16 && bias >= 1e-5 && beta >= 0.01;
}

}  // namespace

std::string CudnnLrnPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                          const std::vector<NDArray*>& inputs,
                                          const std::vector<NDArray*>& outputs,
                                          kernelspec::DelegationCallState& state) const {
  const kernelspec::NormRegion& region = cudnnNormRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.kind != kernelspec::NormRegionKind::LOCAL_RESPONSE) return "cuDNN LRN has no entry for this norm_kind";
  if (inputs.size() != 1 || outputs.size() != 1) return "cuDNN LRN needs one input and one output";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->rankOf() != 4) return "cuDNN LRN needs rank 4";
  // cudnnLRNCrossChannelForward documents no in-place mode; an output
  // sharing storage with the input (lrn is inplaceable, and views can
  // overlap) stays on native, which handles both the exact alias and
  // overlap -- the same reasoning lrn.cu's PLATFORM_CHECK gives.
  if (helpers::lrnSharesStorage(*z, *x)) return "cuDNN LRN needs an output distinct from its input";
  // cudnnLRNCrossChannelForward's window is centred (n = 2*depth+1): an
  // asymmetric native window (an even ONNX LRN size) has no cuDNN form.
  if (region.lrnDepthBefore != region.lrnDepthAfter)
    return "cuDNN LRN has no asymmetric window (depthAfter != depthBefore)";
  const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
  if (!lrnCudnnParamsUsable(window, region.lrnBias, region.lrnBeta))
    return "cuDNN LRN window/bias/beta outside cudnnSetLRNDescriptor's documented range";
  const std::string operands = cudnnOperandRejection("cuDNN LRN", {x, z}, CudnnFamily::LRN);
  if (!operands.empty()) return operands;
  return cudnnSoftmaxDescribable({x, z}, x->rankOf() - 1)
             ? std::string()
             : "cuDNN LRN operands are not describable by one strided cuDNN tensor descriptor";
}

Status CudnnLrnPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                              const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  const kernelspec::NormRegion& region = cudnnNormRegion(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN LRN run: " + region.reason);
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;

  auto* context = z->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  CudnnTensor xDesc, zDesc;
  setCudnnSoftmaxTensors({x, z}, {&xDesc, &zDesc}, x->rankOf() - 1);

  LRNDesc lrnDesc;
  lrnDesc.set(static_cast<unsigned>(window), region.lrnAlphaTimesWindow, region.lrnBeta, region.lrnBias);

  static const float alpha32 = 1.0f, beta32 = 0.0f;
  static const double alpha64 = 1.0, beta64 = 0.0;
  const void* ptrAlpha =
      cudnnScalingFactor(z->dataType(), alpha32, alpha64);
  const void* ptrBeta =
      cudnnScalingFactor(z->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({z}, {x});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnLRNCrossChannelForward),
      cudnnLRNCrossChannelForward(*handle, lrnDesc, CUDNN_LRN_CROSS_CHANNEL_DIM1, ptrAlpha, xDesc, x->specialBuffer(),
                                  ptrBeta, zDesc, z->specialBuffer()));
  NDArray::registerSpecialUse({z}, {x});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnPoolingPrimitive: POOL/1 ────────────────────────────────────────
// Ported off the legacy, deprecated cudnnPoolingForward/cudnnPoolingBackward (cudnn_ops_v9.h:544-552,
// CUDNN_DEPRECATED, no per-dtype support matrix documented anywhere in the installed cudnn-9.10
// headers) onto the backend graph API's CUDNN_BACKEND_RESAMPLE_DESCRIPTOR /
// _OPERATION_RESAMPLE_FWD_DESCRIPTOR / _OPERATION_RESAMPLE_BWD_DESCRIPTOR (cudnn_graph.h:815-817) --
// the same TENSOR -> op desc -> op graph -> finalize -> heuristics -> execution-plan sequence
// CudnnMatmulPrimitive::run() already uses for MATMUL (finalizeSingleOpExecutionPlan(NoThrow), shared
// below), applied to RESAMPLE instead. capability() calls the SAME non-throwing builders run() calls
// (via its cached-build path): a plan that finalizes in capability() is the exact plan run() later
// executes, so admission == build holds by construction (ADR-0141), never a hardcoded per-dtype
// allowlist gating a path that cannot actually prove it.

namespace {
std::string poolAdmissionRejectionCudnn(const kernelspec::WindowRegion& region, NDArray* x) {
  if (region.spatial != 2 && region.spatial != 3) return "cuDNN pooling supports spatial rank 2 or 3 only";
  if (x->rankOf() != region.spatial + 2)
    return "pooling operand rank disagrees with the window region's spatial rank";
  for (int i = 0; i < region.spatial; ++i) {
    if (region.strides[i] < 1) return "cuDNN pooling requires stride >= 1";
    if (region.dilations[i] < 0) return "cuDNN pooling requires dilation >= 0";
    if (region.padsBegin[i] < 0) return "cuDNN pooling requires padding_l >= 0";
  }
  return "";
}

// ── Shared cuDNN backend graph API plumbing ──────────────────────────────
// One cudnnBackendDescriptor_t, RAII-owned (move-only, destructor calls the matching destroy) -- the
// backend graph API creates and destroys every descriptor KIND through the same two functions
// (cudnnBackendCreateDescriptor(type, &desc) / cudnnBackendDestroyDescriptor(desc)), so this wrapper
// takes the type as a create() argument instead of pasting it into a per-type function name the way
// cudnnUtils.h's legacy MOVEONLY_DESC_FULL_IMPL wrappers do. Shared by this primitive (RESAMPLE,
// below) and CudnnMatmulPrimitive (MATMUL, further down this file) -- the one backend-graph-API
// descriptor type both build on; CreateDescriptor is left throwing (CHECK_CUDNN_FAILURE_MSG inside
// create()) since its only failure modes are allocation failure or an invalid type enum -- a hard
// infrastructure fault, never a per-combination vendor rejection a capability() probe should decline.
struct CudnnBackendDescriptor {
  cudnnBackendDescriptor_t desc = nullptr;
  CudnnBackendDescriptor() = default;
  explicit CudnnBackendDescriptor(cudnnBackendDescriptorType_t type) { create(type); }
  void create(cudnnBackendDescriptorType_t type) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendCreateDescriptor), cudnnBackendCreateDescriptor(type, &desc));
  }
  void destroy() {
    if (desc != nullptr)
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendDestroyDescriptor), cudnnBackendDestroyDescriptor(desc));
    desc = nullptr;
  }
  MOVEONLY_DESC_IMPL(CudnnBackendDescriptor)
  operator cudnnBackendDescriptor_t() const { return desc; }
  ~CudnnBackendDescriptor() { destroy(); }
};

constexpr int64_t kVendorBackendTensorAlignment = 16;
constexpr int64_t kVendorBackendMaxEngineCandidates = 8;

// Generic TENSOR descriptor builder for one backend-graph operand: dims/strides/dtype plus the fixed
// facts every tensor in a plain (non-virtual) op shares. byteAlignment states a lower bound the
// caller guarantees, never a hint cuDNN infers -- 16 holds for every buffer this project allocates
// (CUDA allocations are at minimum 256-byte aligned). Non-throwing: returns false on the first failed
// SetAttribute/Finalize so a capability() probe can report a vendor rejection instead of crashing;
// setBackendTensorDescriptor() is the throwing wrapper a cached-build path uses once capability() has
// already proven the combination builds.
bool setBackendTensorDescriptorNoThrow(CudnnBackendDescriptor& desc, int64_t uid, cudnnDataType_t dtype,
                                       const std::vector<int64_t>& dims, const std::vector<int64_t>& strides) {
  desc.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
  const int64_t nbDims = static_cast<int64_t>(dims.size());
  const int8_t isVirtual = 0;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dtype) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, nbDims, dims.data()) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, nbDims, strides.data()) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1,
                               &kVendorBackendTensorAlignment) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &isVirtual) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  return cudnnBackendFinalize(desc) == CUDNN_STATUS_SUCCESS;
}

void setBackendTensorDescriptor(CudnnBackendDescriptor& desc, int64_t uid, cudnnDataType_t dtype,
                                const std::vector<int64_t>& dims, const std::vector<int64_t>& strides) {
  if (!setBackendTensorDescriptorNoThrow(desc, uid, dtype, dims, strides))
    THROW_EXCEPTION(
        "cuDNN backend tensor descriptor: SetAttribute/Finalize failed for a combination capability() already "
        "admitted");
}

// Wraps ONE finalized operation descriptor into a one-op OPERATIONGRAPH, queries engine heuristics,
// and tries each ranked candidate in order until one finalizes an EXECUTION_PLAN -- the
// cudnn_frontend-documented EngineHeur consumption pattern: pre-create N empty ENGINECFG descriptor
// slots, let GetAttribute populate as many as it has ranked candidates for (<= N), then try each in
// order, keeping the first that actually finalizes a plan for THESE shapes/strides (a heuristic's top
// suggestion is not guaranteed to finalize for every operand combination). A candidate whose engine the numerics
// policy rejects (cudnnNumerics.h: non-deterministic, input down-converting or reduced-precision-reducing) is skipped
// like one that fails to finalize, so a combination with no acceptable engine is declined, never run on an engine
// that narrows or reorders. Every step is
// CreateDescriptor/SetAttribute/Finalize/GetAttribute only -- no cudnnBackendExecute, no stream op, no
// sync (ADR-0141/ADR-0155 Section 5) -- so this is capture-safe and callable from a plain
// (non-capturing) capability() probe as well as from run()'s cached-build path: the plan capability()
// proved to exist is the exact plan run() executes. Non-throwing: returns false (planOut/
// workspaceSizeOut left untouched) on any failure.
bool finalizeSingleOpExecutionPlanNoThrow(cudnnHandle_t* handle, cudnnBackendDescriptor_t opHandle,
                                          CudnnBackendDescriptor& opGraphOut, CudnnBackendDescriptor& planOut,
                                          size_t& workspaceSizeOut) {
  opGraphOut.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  if (cudnnBackendSetAttribute(opGraphOut, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, handle) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(opGraphOut, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &opHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendFinalize(opGraphOut) != CUDNN_STATUS_SUCCESS) return false;

  CudnnBackendDescriptor heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
  cudnnBackendDescriptor_t graphHandle = opGraphOut;
  cudnnBackendHeurMode_t heurMode = CUDNN_HEUR_MODE_A;
  if (cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &graphHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &heurMode) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendFinalize(heur) != CUDNN_STATUS_SUCCESS) return false;

  std::vector<CudnnBackendDescriptor> candidates(static_cast<size_t>(kVendorBackendMaxEngineCandidates));
  std::vector<cudnnBackendDescriptor_t> candidateHandles(static_cast<size_t>(kVendorBackendMaxEngineCandidates));
  for (size_t i = 0; i < candidates.size(); ++i) {
    candidates[i].create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    candidateHandles[i] = candidates[i];
  }
  int64_t returned = 0;
  if (cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                               kVendorBackendMaxEngineCandidates, &returned,
                               candidateHandles.data()) != CUDNN_STATUS_SUCCESS)
    return false;

  bool planBuilt = false;
  for (int64_t i = 0; i < returned && !planBuilt; ++i) {
    cudnnBackendDescriptor_t engineCfgHandle = candidateHandles[static_cast<size_t>(i)];
    if (!cudnnEngineConfigNumericsAcceptable(engineCfgHandle)) continue;
    CudnnBackendDescriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    if (cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, handle) !=
        CUDNN_STATUS_SUCCESS)
      continue;
    if (cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &engineCfgHandle) != CUDNN_STATUS_SUCCESS)
      continue;
    if (cudnnBackendFinalize(plan) != CUDNN_STATUS_SUCCESS) continue;
    planOut = std::move(plan);
    planBuilt = true;
  }
  if (!planBuilt) return false;

  int64_t workspaceSize = 0, workspaceCount = 0;
  if (cudnnBackendGetAttribute(planOut, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1,
                               &workspaceCount, &workspaceSize) != CUDNN_STATUS_SUCCESS)
    return false;
  workspaceSizeOut = static_cast<size_t>(workspaceSize);
  return true;
}

// Throwing wrapper for a cached-build path: capability() already proved this exact op finalizes a
// plan, so a failure here is an admission == build invariant violation, not a normal vendor
// rejection -- THROW rather than silently falling back (this project's no-fallback rule).
void finalizeSingleOpExecutionPlan(cudnnHandle_t* handle, cudnnBackendDescriptor_t opHandle,
                                   CudnnBackendDescriptor& opGraphOut, CudnnBackendDescriptor& planOut,
                                   size_t& workspaceSizeOut) {
  if (!finalizeSingleOpExecutionPlanNoThrow(handle, opHandle, opGraphOut, planOut, workspaceSizeOut))
    THROW_EXCEPTION(
        "cuDNN backend graph: no engine config finalized an execution plan for an operation capability() already "
        "admitted");
}

// ADR-0159 B6 item 5: THE one cuDNN data-tensor layout tag (rank-independent
// -- cuDNN's own cudnnChannelFirstAxes/setCudnnTensorFromArray already carry
// the spatial rank through explicit per-axis strides), built on
// kernelspec::vendorBinaryLayoutTag (VendorLayoutMap.h). Replaces the 4
// independent `isNCHW ? CUDNN_TENSOR_NCHW : CUDNN_TENSOR_NHWC` copies the
// conv forward/backward-data/backward-weights builders below each kept.
cudnnTensorFormat_t cudnnDataFormatTag(bool channelsFirst) {
  return kernelspec::vendorBinaryLayoutTag(CUDNN_TENSOR_NCHW, CUDNN_TENSOR_NHWC, channelsFirst);
}

// ── RESAMPLE (pooling) specifics ─────────────────────────────────────────
constexpr int64_t kPoolUidX = 0;
constexpr int64_t kPoolUidY = 1;
constexpr int64_t kPoolUidDX = 2;
constexpr int64_t kPoolUidDY = 3;

cudnnResampleMode_t cudnnResampleModeOf(const kernelspec::WindowRegion& region, bool avg) {
  if (!avg) return CUDNN_RESAMPLE_MAXPOOL;
  return region.excludePad == 1 ? CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING : CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING;
}

// Backend-graph tensor dims/strides for one pooling operand, in `axes` order (cudnnChannelFirstAxes'
// own N,C,spatial... permutation -- the SAME logical axis order setCudnnTensorFromArray already
// presents a physically NCHW OR NHWC array through, via its real per-axis strides, never a reshape
// or copy). Reads kernelspec::VendorTensorLayout exactly like setCudnnTensorFromArray (cudnnUtils.cu)
// does for the legacy descriptor -- the one central per-axis stride source, just producing int64_t
// vectors for the backend API's CUDNN_ATTR_TENSOR_DIMENSIONS/STRIDES instead of populating a legacy
// cudnnTensorDescriptor_t. No padding to a minimum rank: the backend TENSOR descriptor (unlike the
// legacy one) has no minimum-4D quirk, so this uses the real rank (region.spatial + 2) directly.
void poolTensorDimsStrides(NDArray* array, const std::vector<int>& axes, std::vector<int64_t>& dims,
                           std::vector<int64_t>& strides) {
  const kernelspec::VendorTensorLayout layout = kernelspec::vendorTensorLayoutOf(*array);
  const size_t nbDims = axes.size();
  dims.resize(nbDims);
  strides.resize(nbDims);
  for (size_t d = 0; d < nbDims; ++d) {
    const int axis = axes[d];
    dims[d] = static_cast<int64_t>(layout.dims[axis]);
    strides[d] = static_cast<int64_t>(layout.vendorStrides[axis]);
  }
}

// RESAMPLE_DESCRIPTOR: mode/compute/NaN/padding-mode scalars plus the four per-spatial-axis
// CUDNN_TYPE_FRACTION arrays (window/stride/pre-pad/post-pad -- cudnn_graph.h's
// CUDNN_ATTR_RESAMPLE_WINDOW_DIMS/_STRIDES/_PRE_PADDINGS/_POST_PADDINGS are all CUDNN_TYPE_FRACTION,
// confirmed against the NVIDIA cudnn_frontend reference builder ResampleDescBuilder_v8::finalize;
// denominator pinned to 1 -- these are plain integer window/stride/pad values, never a true
// fractional resample ratio). padding_mode is CUDNN_NEG_INF_PAD for MAXPOOL (a padded position must
// never win the max, matching the legacy API's own implicit max-pool padding convention) and
// CUDNN_ZERO_PAD for AVGPOOL (the resample mode's own INCLUDE/EXCLUDE_PADDING variant already encodes
// the divisor convention; the padded value itself contributes 0 either way). NAN_PROPAGATION stays
// CUDNN_PROPAGATE_NAN, the exact value the ported legacy PoolingDesc.set() call always used. compType
// is FLOAT32 for HALF/BFLOAT16/FLOAT32 storage and DOUBLE for DOUBLE storage -- the same
// FLOAT32-accumulate-for-16-bit idiom CudnnMatmulPrimitive::run() already establishes for MATMUL in
// this file (CUDNN_ATTR_MATMUL_COMP_TYPE), a vendor-internal numeric-precision knob orthogonal to the
// kernelspec WindowRegionTuple storage==compute contract windowRegionMapping()/cudnnPoolRows()
// dispatch on (RowDispatch.h's own doc: a pool row's two dtype fields must agree) -- RESAMPLE_COMP_TYPE
// is cuDNN's internal accumulation precision for the resample math, never the framework dispatch dtype.
bool setResampleDescriptorNoThrow(CudnnBackendDescriptor& desc, cudnnResampleMode_t mode, cudnnDataType_t compType,
                                  int spatial, const std::vector<int64_t>& windowDims,
                                  const std::vector<int64_t>& strides, const std::vector<int64_t>& prePad,
                                  const std::vector<int64_t>& postPad) {
  desc.create(CUDNN_BACKEND_RESAMPLE_DESCRIPTOR);
  cudnnResampleMode_t resampleMode = mode;
  cudnnNanPropagation_t nanOpt = CUDNN_PROPAGATE_NAN;
  cudnnPaddingMode_t paddingMode = (mode == CUDNN_RESAMPLE_MAXPOOL) ? CUDNN_NEG_INF_PAD : CUDNN_ZERO_PAD;
  const int64_t spatialDim = static_cast<int64_t>(spatial);
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_MODE, CUDNN_TYPE_RESAMPLE_MODE, 1, &resampleMode) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &compType) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION, CUDNN_TYPE_NAN_PROPOGATION, 1, &nanOpt) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_PADDING_MODE, CUDNN_TYPE_PADDING_MODE, 1, &paddingMode) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS, CUDNN_TYPE_INT64, 1, &spatialDim) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  std::vector<cudnnFraction_t> window(static_cast<size_t>(spatial)), stride(static_cast<size_t>(spatial)),
      pre(static_cast<size_t>(spatial)), post(static_cast<size_t>(spatial));
  for (int i = 0; i < spatial; ++i) {
    window[static_cast<size_t>(i)] = {windowDims[static_cast<size_t>(i)], 1};
    stride[static_cast<size_t>(i)] = {strides[static_cast<size_t>(i)], 1};
    pre[static_cast<size_t>(i)] = {prePad[static_cast<size_t>(i)], 1};
    post[static_cast<size_t>(i)] = {postPad[static_cast<size_t>(i)], 1};
  }
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, CUDNN_TYPE_FRACTION, spatialDim,
                               window.data()) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, CUDNN_TYPE_FRACTION, spatialDim, pre.data()) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_POST_PADDINGS, CUDNN_TYPE_FRACTION, spatialDim,
                               post.data()) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(desc, CUDNN_ATTR_RESAMPLE_STRIDES, CUDNN_TYPE_FRACTION, spatialDim, stride.data()) !=
      CUDNN_STATUS_SUCCESS)
    return false;
  return cudnnBackendFinalize(desc) == CUDNN_STATUS_SUCCESS;
}
}  // namespace

// Forward RESAMPLE plan (xDesc -> yDesc) plus the finalized execution plan and workspace size, built
// once per call fingerprint and reused on every subsequent run() -- mirrors CudnnMatmulArtifact's own
// contract exactly (descriptors + chosen engine's finalized plan + reported workspace SIZE, never a
// device buffer address; the workspace buffer itself is allocated fresh every run() call through
// VendorWorkspace).
struct CudnnPoolingForwardArtifact {
  CudnnBackendDescriptor xDesc, yDesc, resampleDesc, op, opGraph, plan;
  size_t workspaceSize = 0;
};
// Backward RESAMPLE plan. needsRecompute is true for MAXPOOL only: max-pool backward needs to know
// which window position was the max, and this port never persists an index tensor across separate
// ops/calls (see buildPoolingBackwardArtifactNoThrow's own comment) -- instead it recomputes y from x
// through its OWN cached forward-shaped plan (recompute*), exactly mirroring the legacy port's own
// per-call `cudnnPoolingForward` recompute. AVGPOOL backward needs neither x nor y at all (average
// pooling's gradient is a uniform redistribution over the window, independent of the forward values).
struct CudnnPoolingBackwardArtifact {
  bool needsRecompute = false;
  CudnnBackendDescriptor recomputeXDesc, recomputeYDesc, recomputeResampleDesc, recomputeOp, recomputeGraph,
      recomputePlan;
  size_t recomputeWorkspaceSize = 0;
  CudnnBackendDescriptor dxDesc, dyDesc, xDesc, yDesc, resampleDesc, bwdOp, bwdGraph, bwdPlan;
  size_t bwdWorkspaceSize = 0;
};

namespace {
// Shared pre-computation for both forward and backward RESAMPLE descriptor builds: the resample
// mode, the compute dtype (cudnnComputeType, see setResampleDescriptorNoThrow's
// comment), the N,C,spatial... axis order, and the per-spatial-axis window/stride/pad arrays (pre ==
// post == padsBegin, matching the legacy PoolingDesc's own single symmetric pad-per-axis value --
// not a new constraint, the same one the ported legacy code already assumed).
struct PoolResampleParams {
  cudnnResampleMode_t mode;
  cudnnDataType_t ioType, compType;
  std::vector<int> axes;
  std::vector<int64_t> windowDims, strides, prePad, postPad;
};

PoolResampleParams poolResampleParamsOf(const kernelspec::WindowRegion& region, bool avg, NDArray* x) {
  PoolResampleParams p;
  p.mode = cudnnResampleModeOf(region, avg);
  p.ioType = cudnnDataType(x->dataType());
  p.compType = cudnnComputeType(x->dataType());
  p.axes = cudnnChannelFirstAxes(region.spatial + 2, region.channelsFirst);
  p.windowDims.resize(static_cast<size_t>(region.spatial));
  p.strides.resize(static_cast<size_t>(region.spatial));
  p.prePad.resize(static_cast<size_t>(region.spatial));
  p.postPad.resize(static_cast<size_t>(region.spatial));
  for (int i = 0; i < region.spatial; ++i) {
    p.windowDims[static_cast<size_t>(i)] = static_cast<int64_t>(region.kernel[i]);
    p.strides[static_cast<size_t>(i)] = static_cast<int64_t>(region.strides[i]);
    p.prePad[static_cast<size_t>(i)] = static_cast<int64_t>(region.padsBegin[i]);
    p.postPad[static_cast<size_t>(i)] = static_cast<int64_t>(region.padsBegin[i]);
  }
  return p;
}

bool buildPoolingForwardArtifactNoThrow(cudnnHandle_t* handle, const kernelspec::WindowRegion& region, bool avg,
                                        NDArray* x, NDArray* z, CudnnPoolingForwardArtifact& out) {
  const PoolResampleParams p = poolResampleParamsOf(region, avg, x);
  std::vector<int64_t> xDims, xStrides, yDims, yStrides;
  poolTensorDimsStrides(x, p.axes, xDims, xStrides);
  poolTensorDimsStrides(z, p.axes, yDims, yStrides);
  if (!setBackendTensorDescriptorNoThrow(out.xDesc, kPoolUidX, p.ioType, xDims, xStrides)) return false;
  if (!setBackendTensorDescriptorNoThrow(out.yDesc, kPoolUidY, p.ioType, yDims, yStrides)) return false;
  if (!setResampleDescriptorNoThrow(out.resampleDesc, p.mode, p.compType, region.spatial, p.windowDims, p.strides,
                                    p.prePad, p.postPad))
    return false;

  out.op.create(CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR);
  cudnnBackendDescriptor_t xHandle = out.xDesc, yHandle = out.yDesc, rHandle = out.resampleDesc;
  if (cudnnBackendSetAttribute(out.op, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &xHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(out.op, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &yHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(out.op, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &rHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendFinalize(out.op) != CUDNN_STATUS_SUCCESS) return false;

  return finalizeSingleOpExecutionPlanNoThrow(handle, out.op, out.opGraph, out.plan, out.workspaceSize);
}

// Backward RESAMPLE op graph: dxDesc/dyDesc always; for MAXPOOL, ALSO xDesc/yDesc -- the backend
// graph's cudnn>=8.7 "recompute" path (CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC/_YDESC, confirmed
// against the NVIDIA cudnn_frontend reference OperationBuilder: set only `if (xdesc != nullptr)`),
// mirroring the ported legacy code's own behavior exactly: it recomputed a fresh forward y from x via
// a SEPARATE cudnnPoolingForward call every backward run(), because max-pool backward needs to know
// which window position was the max and the legacy API has no persisted index tensor either. This
// port never uses the backend API's IDXDESC path (no persisted index tensor across separate ops).
bool buildPoolingBackwardArtifactNoThrow(cudnnHandle_t* handle, const kernelspec::WindowRegion& region, bool avg,
                                         NDArray* x, NDArray* gradO, NDArray* gradI,
                                         CudnnPoolingBackwardArtifact& out) {
  const PoolResampleParams p = poolResampleParamsOf(region, avg, x);
  std::vector<int64_t> xDims, xStrides, dxDims, dxStrides, dyDims, dyStrides;
  poolTensorDimsStrides(x, p.axes, xDims, xStrides);
  poolTensorDimsStrides(gradI, p.axes, dxDims, dxStrides);
  poolTensorDimsStrides(gradO, p.axes, dyDims, dyStrides);
  const std::vector<int64_t>& yDims = dyDims;    // the recomputed y shares gradO's shape
  const std::vector<int64_t>& yStrides = dyStrides;

  out.needsRecompute = (p.mode == CUDNN_RESAMPLE_MAXPOOL);
  if (out.needsRecompute) {
    if (!setBackendTensorDescriptorNoThrow(out.recomputeXDesc, kPoolUidX, p.ioType, xDims, xStrides)) return false;
    if (!setBackendTensorDescriptorNoThrow(out.recomputeYDesc, kPoolUidY, p.ioType, yDims, yStrides)) return false;
    if (!setResampleDescriptorNoThrow(out.recomputeResampleDesc, p.mode, p.compType, region.spatial, p.windowDims,
                                      p.strides, p.prePad, p.postPad))
      return false;
    out.recomputeOp.create(CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR);
    cudnnBackendDescriptor_t rxHandle = out.recomputeXDesc, ryHandle = out.recomputeYDesc,
                             rrHandle = out.recomputeResampleDesc;
    if (cudnnBackendSetAttribute(out.recomputeOp, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rxHandle) != CUDNN_STATUS_SUCCESS)
      return false;
    if (cudnnBackendSetAttribute(out.recomputeOp, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ryHandle) != CUDNN_STATUS_SUCCESS)
      return false;
    if (cudnnBackendSetAttribute(out.recomputeOp, CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rrHandle) != CUDNN_STATUS_SUCCESS)
      return false;
    if (cudnnBackendFinalize(out.recomputeOp) != CUDNN_STATUS_SUCCESS) return false;
    if (!finalizeSingleOpExecutionPlanNoThrow(handle, out.recomputeOp, out.recomputeGraph, out.recomputePlan,
                                              out.recomputeWorkspaceSize))
      return false;
  }

  if (!setBackendTensorDescriptorNoThrow(out.dxDesc, kPoolUidDX, p.ioType, dxDims, dxStrides)) return false;
  if (!setBackendTensorDescriptorNoThrow(out.dyDesc, kPoolUidDY, p.ioType, dyDims, dyStrides)) return false;
  if (out.needsRecompute) {
    if (!setBackendTensorDescriptorNoThrow(out.xDesc, kPoolUidX, p.ioType, xDims, xStrides)) return false;
    if (!setBackendTensorDescriptorNoThrow(out.yDesc, kPoolUidY, p.ioType, yDims, yStrides)) return false;
  }
  if (!setResampleDescriptorNoThrow(out.resampleDesc, p.mode, p.compType, region.spatial, p.windowDims, p.strides,
                                    p.prePad, p.postPad))
    return false;

  out.bwdOp.create(CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR);
  cudnnBackendDescriptor_t dxHandle = out.dxDesc, dyHandle = out.dyDesc, rHandle = out.resampleDesc;
  if (cudnnBackendSetAttribute(out.bwdOp, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &dxHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (out.needsRecompute) {
    cudnnBackendDescriptor_t xHandle = out.xDesc, yHandle = out.yDesc;
    if (cudnnBackendSetAttribute(out.bwdOp, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &xHandle) != CUDNN_STATUS_SUCCESS)
      return false;
    if (cudnnBackendSetAttribute(out.bwdOp, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 &yHandle) != CUDNN_STATUS_SUCCESS)
      return false;
  }
  if (cudnnBackendSetAttribute(out.bwdOp, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &dyHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendSetAttribute(out.bwdOp, CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                               &rHandle) != CUDNN_STATUS_SUCCESS)
    return false;
  if (cudnnBackendFinalize(out.bwdOp) != CUDNN_STATUS_SUCCESS) return false;

  return finalizeSingleOpExecutionPlanNoThrow(handle, out.bwdOp, out.bwdGraph, out.bwdPlan, out.bwdWorkspaceSize);
}

// The WINDOW/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::WindowRegion& cudnnWindowRegion(const kernelspec::ResolvedProgramCall& call,
                                                  kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::WindowRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeWindowRegion(c); });
}
}  // namespace

std::string CudnnPoolingPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                              const std::vector<NDArray*>& inputs,
                                              const std::vector<NDArray*>& outputs,
                                              kernelspec::DelegationCallState& state) const {
  const kernelspec::WindowRegion& region = cudnnWindowRegion(call, state);
  if (!region.ok()) return region.reason;
  // ADR-0159: the central kernelspec::decodeWindowPoolKind, not `call.entry` string
  // matching -- `backward` is the decoded region's own forwardOnly() negation.
  const kernelspec::WindowPoolKind kind = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly());
  const bool backward = kind.backward;
  if (outputs.size() != 1 || inputs.size() != (backward ? 2u : 1u))
    return "cuDNN POOL needs exactly one result and one (two for backward) data operand(s)";
  NDArray* x = inputs[0];
  if (x->isEmpty() || outputs[0]->isEmpty()) return "pooling operand is empty";
  const std::string rejection = poolAdmissionRejectionCudnn(region, x);
  if (!rejection.empty()) return rejection;
  // CudnnFamily::POOLING is the set cudnnPoolRows registers. BFLOAT16 is gated below by
  // cudnnDeviceComputesBfloat16 (the same SM-generation fact convolution/matmul gate on in this file)
  // and proven per combination by the backend RESAMPLE probe that follows.
  const std::string operands = backward
      ? cudnnOperandRejection("cuDNN pool_bp", {x, inputs[1], outputs[0]}, CudnnFamily::POOLING, region.spatial + 2,
                              region.spatial + 2)
      : cudnnOperandRejection("cuDNN pool", {x, outputs[0]}, CudnnFamily::POOLING, region.spatial + 2,
                              region.spatial + 2);
  if (!operands.empty()) return operands;
  if (x->dataType() == BFLOAT16 && !cudnnDeviceComputesBfloat16(x->getContext()->getDeviceID()))
    return "cuDNN pool: this device does not compute BFLOAT16 (needs sm_80+/Ampere)";

  // The backend graph RESAMPLE probe below is the only capture-safe way to confirm admission: build
  // the SAME op graph run() would build (TENSOR descriptors -> RESAMPLE_DESCRIPTOR -> FWD or BWD
  // operation -> OPERATIONGRAPH -> heuristics -> EXECUTION_PLAN), discard the plan, never execute
  // (ADR-0141/ADR-0155 Section 5). This replaces the dtype-set-membership-only admission the legacy
  // port used (no non-executing, dtype-bearing probe existed for the deprecated legacy API at all)
  // with a REAL vendor probe, exactly as the convolution/matmul primitives in this file already do
  // for their own algorithm/engine searches.
  auto* context = x->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  const bool avg = kind.average;
  if (!backward) {
    CudnnPoolingForwardArtifact probe;
    if (!buildPoolingForwardArtifactNoThrow(handle, region, avg, x, outputs[0], probe))
      return "cuDNN pool: no backend RESAMPLE engine config finalized an execution plan for this operand "
             "combination";
    return "";
  }
  CudnnPoolingBackwardArtifact probe;
  if (!buildPoolingBackwardArtifactNoThrow(handle, region, avg, x, inputs[1], outputs[0], probe))
    return "cuDNN pool_bp: no backend RESAMPLE engine config finalized an execution plan for this operand "
           "combination";
  return "";
}

Status CudnnPoolingPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                  const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  const kernelspec::WindowRegion& region = cudnnWindowRegion(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN POOL run: " + region.reason);
  // ADR-0159: the central kernelspec::decodeWindowPoolKind, not `call.entry` string matching.
  const kernelspec::WindowPoolKind kind = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly());
  const bool avg = kind.average;
  const bool backward = kind.backward;

  NDArray* x = inputs[0];
  auto* context = x->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  if (!backward) {
    NDArray* output = outputs[0];
    CudnnPoolingForwardArtifact& artifact = _forward.getOrBuild(call, [&]() {
      CudnnPoolingForwardArtifact built;
      if (!buildPoolingForwardArtifactNoThrow(handle, region, avg, x, output, built))
        THROW_EXCEPTION(
            "cuDNN pool: backend RESAMPLE build failed for a combination capability() already admitted");
      return built;
    });

    VendorWorkspace ws(context, artifact.workspaceSize, "cuDNN pool workspace");
    void* wsData = ws.data();
    CudnnBackendDescriptor variantPack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    int64_t uids[2] = {kPoolUidX, kPoolUidY};
    void* pointers[2] = {x->specialBuffer(), output->specialBuffer()};
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnBackendSetAttribute),
        cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 2, uids));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                                     CUDNN_TYPE_VOID_PTR, 2, pointers));
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnBackendSetAttribute),
        cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &wsData));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(variantPack));

    NDArray::prepareSpecialUse({output}, {x});
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendExecute), cudnnBackendExecute(*handle, artifact.plan, variantPack));
    NDArray::registerSpecialUse({output}, {x});
    return Status::OK;
  }

  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  CudnnPoolingBackwardArtifact& artifact = _backward.getOrBuild(call, [&]() {
    CudnnPoolingBackwardArtifact built;
    if (!buildPoolingBackwardArtifactNoThrow(handle, region, avg, x, gradO, gradI, built))
      THROW_EXCEPTION(
          "cuDNN pool_bp: backend RESAMPLE build failed for a combination capability() already admitted");
    return built;
  });

  if (artifact.needsRecompute) {
    // cuDNN max-pool backward locates each window's maximum through the forward output y, so y is
    // recomputed into a scratch buffer every call -- this is real per-call work (the VALUES depend
    // on this call's data), never cacheable, unlike the descriptor/plan artifact above.
    std::vector<LongType> yShape;
    for (int i = 0; i < gradO->rankOf(); ++i) yShape.push_back(gradO->sizeAt(i));
    NDArray y('c', yShape, gradO->dataType(), gradO->getContext());

    VendorWorkspace recomputeWs(context, artifact.recomputeWorkspaceSize, "cuDNN pool recompute workspace");
    void* recomputeWsData = recomputeWs.data();
    CudnnBackendDescriptor recomputePack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    int64_t recomputeUids[2] = {kPoolUidX, kPoolUidY};
    void* recomputePointers[2] = {x->specialBuffer(), y.specialBuffer()};
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(recomputePack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                                     CUDNN_TYPE_INT64, 2, recomputeUids));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(recomputePack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                                     CUDNN_TYPE_VOID_PTR, 2, recomputePointers));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(recomputePack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                                     CUDNN_TYPE_VOID_PTR, 1, &recomputeWsData));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(recomputePack));

    NDArray::prepareSpecialUse({&y}, {x});
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendExecute),
                            cudnnBackendExecute(*handle, artifact.recomputePlan, recomputePack));
    NDArray::registerSpecialUse({&y}, {x});

    VendorWorkspace ws(context, artifact.bwdWorkspaceSize, "cuDNN pool_bp workspace");
    void* wsData = ws.data();
    CudnnBackendDescriptor variantPack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    int64_t uids[4] = {kPoolUidDX, kPoolUidDY, kPoolUidX, kPoolUidY};
    void* pointers[4] = {gradI->specialBuffer(), gradO->specialBuffer(), x->specialBuffer(), y.specialBuffer()};
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnBackendSetAttribute),
        cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 4, uids));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                                     CUDNN_TYPE_VOID_PTR, 4, pointers));
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnBackendSetAttribute),
        cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &wsData));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(variantPack));

    NDArray::prepareSpecialUse({gradI}, {x, gradO, &y});
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendExecute),
                            cudnnBackendExecute(*handle, artifact.bwdPlan, variantPack));
    NDArray::registerSpecialUse({gradI}, {x, gradO, &y});
    return Status::OK;
  }

  // average pooling backward does not read y, cuDNN only needs its descriptor
  VendorWorkspace ws(context, artifact.bwdWorkspaceSize, "cuDNN pool_bp workspace");
  void* wsData = ws.data();
  CudnnBackendDescriptor variantPack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
  int64_t uids[2] = {kPoolUidDX, kPoolUidDY};
  void* pointers[2] = {gradI->specialBuffer(), gradO->specialBuffer()};
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBackendSetAttribute),
      cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 2, uids));
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                          cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                                   CUDNN_TYPE_VOID_PTR, 2, pointers));
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBackendSetAttribute),
      cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &wsData));
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(variantPack));

  NDArray::prepareSpecialUse({gradI}, {x, gradO});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendExecute), cudnnBackendExecute(*handle, artifact.bwdPlan, variantPack));
  NDArray::registerSpecialUse({gradI}, {x, gradO});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnConvolutionPrimitive: CONVOLUTION/1 (forward AND backward) ──────
// conv2d/conv2d_bp/conv3dnew/conv3dnew_bp and their depthwise counterparts --
// depthwise differs only in its grouped denseWeights(/*grouped=*/true) weight
// binding and depthMultiplier-driven cudnnSetConvolutionGroupCount call (see
// cudnnOps.cu's cudnnDepthwiseConvolutionRows()). Built on cuDNN's
// generic Nd descriptor setters (ConvolutionDesc::set / FilterDesc::set /
// CudnnTensor::set already wrap cudnnSetConvolutionNdDescriptor /
// cudnnSetFilterNdDescriptor / cudnnSetTensorNdDescriptor), so one code path
// serves both spatial ranks and both directions. A forward call is one
// cudnnConvolutionForward, or one cudnnConvolutionBiasActivationForward when a
// conv2d / conv3dnew call carries a bias operand (see cudnnPrimitives.h's
// class comment). WindowRegion.roles order is "data, weights, bias,
// ..."; roles[2] < 0 means no bias operand. WindowRegion.extended order is
// "pointwise, gradient, dataGradientOutput, weightGradientOutput,
// pointwiseGradientOutput, biasGradientOutput" (gradient indexes inputs,
// the *Output entries index outputs) -- used by runBackward below.

// Built once per call fingerprint, reused on every subsequent run (ADR-0159
// B5 add-on): descriptors + the chosen algorithm + the workspace SIZE, never
// a device buffer address. Every member is one of cudnnUtils.h's own
// move-only RAII descriptor wrappers (MOVEONLY_DESC_FULL_IMPL: a move
// constructor that nulls the source, a destructor that calls the matching
// cudnnDestroy*), so this struct's own compiler-generated move constructor
// and destructor already do the right thing with no code here -- exactly
// the "no smart pointers; raw handles with explicit destroy" contract.
struct CudnnConvolutionArtifact {
  CudnnTensor x, z;
  FilterDesc w;
  ConvolutionDesc conv;
  cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  size_t workspaceSize = 0;
  // The fused conv + bias call's two extra descriptors (cudnnConvolutionBiasActivationForward): the bias as a
  // [1, oC, 1...] tensor and the IDENTITY activation. Set only for a call that carries a bias operand; a plain
  // forward leaves both at their created-but-unset state and never reads them.
  CudnnTensor bias;
  ActivationDesc activation;
};

namespace {
// region.roles/.extended index checks shared by capability() and the run helpers; "" = present
// and in range, matching onednnConvolution.cpp's own in()/out() + capability null checks.
NDArray* roleInput(const std::vector<NDArray*>& inputs, LongType idx) {
  return idx >= 0 && static_cast<size_t>(idx) < inputs.size() ? inputs[static_cast<size_t>(idx)] : nullptr;
}
NDArray* roleOutput(const std::vector<NDArray*>& outputs, LongType idx) {
  return idx >= 0 && static_cast<size_t>(idx) < outputs.size() ? outputs[static_cast<size_t>(idx)] : nullptr;
}

// The descriptor set every non-executing convolution probe below asks cuDNN about: the data tensors in the call's own
// layout and strides, the filter in cuDNN's [oC, iC/groups, k...] order, and the convolution descriptor -- built the way
// CudnnConvolutionArtifact's own builder (runForward) builds them (format, filter, window pad base, strides, dilations,
// compute type, FMA math type, group count), but standalone and uncached: a probe runs once per distinct shape at
// admission time, not on the run() hot path. `outputOrGradO` carries the forward-pass OUTPUT shape for every probe
// direction (gradO is always output-shaped), matching cudnnConvolutionAlgoExists's own fixed (x, w, conv, y) roles.
struct CudnnConvProbeDescriptors {
  CudnnTensor x, z;
  FilterDesc w;
  ConvolutionDesc conv;
};

// The data operand's descriptor as run() builds it from what the pad adapter hands over (runForward): the call's own
// array when no axis needs padding beyond the descriptor's one symmetric pad (so its own strides, whatever they are),
// else the adapter's dense C-ordered zero-padded copy -- the array's shape with every spatial extent grown by
// windowPadFrontExtra + windowPadTrailingExtra (WindowPadAdapter::adapt, graph/kernelspec/impl/DelegationBackend.cpp).
// The convolution descriptor's pad is windowPadBase, so only this enlarged extent reproduces the call's output extent for
// an asymmetric SAME or a CAUSAL padding.
void setCudnnAdaptedDataTensor(CudnnTensor& desc, NDArray& input, const kernelspec::WindowRegion& region,
                               const std::vector<int>& dataAxes) {
  const int first = region.channelsFirst ? 2 : 1;
  std::vector<LongType> shape(static_cast<size_t>(input.rankOf()));
  for (int i = 0; i < input.rankOf(); ++i) shape[static_cast<size_t>(i)] = input.sizeAt(i);
  bool enlarged = false;
  for (int axis = 0; axis < region.spatial; ++axis) {
    const LongType extra = region.windowPadFrontExtra(axis) + region.windowPadTrailingExtra(axis);
    if (extra != 0) enlarged = true;
    shape[static_cast<size_t>(first + axis)] += extra;
  }
  if (!enlarged) {
    setCudnnTensorFromArray(desc, cudnnDataType(input.dataType()), input, dataAxes);
    return;
  }
  std::vector<LongType> denseStride(shape.size());
  LongType running = 1;
  for (size_t i = shape.size(); i-- > 0;) {
    denseStride[i] = running;
    running *= shape[i];
  }
  std::vector<int> dims(dataAxes.size()), strides(dataAxes.size());
  for (size_t i = 0; i < dataAxes.size(); ++i) {
    dims[i] = static_cast<int>(shape[static_cast<size_t>(dataAxes[i])]);
    strides[i] = static_cast<int>(denseStride[static_cast<size_t>(dataAxes[i])]);
  }
  desc.set(cudnnDataType(input.dataType()), static_cast<int>(dims.size()), dims.data(), strides.data());
}

// `adaptedData` describes `input` as the pad adapter's output (setCudnnAdaptedDataTensor) instead of as the call's own
// array: true only for a probe of the operand a forward run() will see.
CudnnConvProbeDescriptors cudnnConvProbeDescriptors(NDArray* input, NDArray* weights, NDArray* outputOrGradO,
                                                    const kernelspec::WindowRegion& region, bool adaptedData = false) {
  CudnnConvProbeDescriptors probe;
  const bool isNCHW = region.channelsFirst;
  const int spatial = region.spatial;
  const int channelAxis = isNCHW ? 1 : input->rankOf() - 1;
  const LongType oC = outputOrGradO->sizeAt(channelAxis);
  const cudnnTensorFormat_t format = cudnnDataFormatTag(isNCHW);
  const std::vector<int> dataAxes = cudnnChannelFirstAxes(spatial + 2, isNCHW);
  if (adaptedData)
    setCudnnAdaptedDataTensor(probe.x, *input, region, dataAxes);
  else
    setCudnnTensorFromArray(probe.x, cudnnDataType(input->dataType()), *input, dataAxes);
  setCudnnTensorFromArray(probe.z, cudnnDataType(outputOrGradO->dataType()), *outputOrGradO, dataAxes);
  const LongType iC = input->sizeAt(channelAxis);
  std::vector<LongType> weightShape(static_cast<size_t>(weights->rankOf()));
  for (int i = 0; i < weights->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = weights->sizeAt(i);
  const kernelspec::WindowWeights ww = kernelspec::windowWeights(region, weightShape, region.depthMultiplier != 0);
  const LongType groups = ww.groups > 0 ? ww.groups : 1;
  std::vector<int> filterDims(static_cast<size_t>(spatial + 2));
  filterDims[0] = static_cast<int>(oC);
  filterDims[1] = static_cast<int>(iC / groups);
  for (int i = 0; i < spatial; ++i) filterDims[2 + i] = static_cast<int>(region.kernel[i]);
  probe.w.set(cudnnDataType(weights->dataType()), format, spatial + 2, filterDims.data());
  std::vector<int> padA(spatial), strideA(spatial), dilationA(spatial);
  for (int i = 0; i < spatial; ++i) {
    padA[i] = static_cast<int>(region.windowPadBase(i));
    strideA[i] = static_cast<int>(region.strides[i]);
    dilationA[i] = static_cast<int>(region.dilations[i]);
  }
  probe.conv.set(spatial, padA.data(), strideA.data(), dilationA.data(), CUDNN_CROSS_CORRELATION,
                 cudnnComputeType(outputOrGradO->dataType()));
  setCudnnConvMathType(probe.conv);
  if (groups > 1)
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionGroupCount),
                            cudnnSetConvolutionGroupCount(probe.conv, static_cast<int>(groups)));
  return probe;
}

// Vendor-authoritative BFLOAT16 admission for convolution (ADR-0159 Section B6):
// cudnnConvolutionAlgoExists (cudnnUtils.cu) against the cudnnConvProbeDescriptors set above.
// `outputOrGradO` carries the forward-pass OUTPUT shape for every `direction`
// (gradO is always output-shaped), matching cudnnConvolutionAlgoExists's own fixed (x, w, conv, y)
// roles. DECONV reaches this too (cudnnDeconvolutionRows registers every CudnnFamily::CONVOLUTION
// storage): capability() below passes this function the SAME role-swapped (z, w, x) pair runDeconv
// Forward/Backward's own geometry build already uses -- deconv forward is conv BACKWARD_DATA with
// z (deconv's real output) playing the forward-pass "input" role and x (deconv's real input)
// playing the forward-pass "output/gradO" role; deconv backward's gradI is a plain FORWARD conv of
// gradO (gradO plays "input", x plays "output") and gradW is BACKWARD_WEIGHTS over the same pair.
bool cudnnConvBflat16AlgoExists(NDArray* input, NDArray* weights, NDArray* outputOrGradO,
                                const kernelspec::WindowRegion& region, CudnnConvProbeDirection direction) {
  const CudnnConvProbeDescriptors probe = cudnnConvProbeDescriptors(input, weights, outputOrGradO, region);
  auto* handle = reinterpret_cast<cudnnHandle_t*>(input->getContext()->getCuDnnHandle());
  return cudnnConvolutionAlgoExists(*handle, direction, probe.x, probe.w, probe.conv, probe.z);
}

// The ONE place the fused convolution + bias call chooses its algorithm. cudnnConvolutionBiasActivationForward with
// CUDNN_ACTIVATION_IDENTITY (cudnn_cnn.h; the activation a bias-only epilogue needs, since RELU would clamp) is legal
// only with CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM: any other algorithm, the auto-tuned cudnnConvForwardAlgo
// pick included, is CUDNN_STATUS_NOT_SUPPORTED. The choice is therefore fixed rather than searched. The admission probe
// (cudnnFusedConvolutionBiasRejection) and runForward's artifact build both call this function, so admission and
// execution cannot name different algorithms, and a central determinism policy for cuDNN algorithm selection has exactly
// one call site to wrap here.
cudnnConvolutionFwdAlgo_t cudnnFusedConvolutionAlgo() { return CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM; }

// "" when one cudnnConvolutionBiasActivationForward can run this forward call, otherwise the first reason it cannot.
// Every check is a fact about the call or a non-executing cuDNN query: this is the only place an unsupported contract is
// declined, because the run() that follows an admission never falls back to a second path.
std::string cudnnFusedConvolutionBiasRejection(const kernelspec::ResolvedProgramCall& call, NDArray* x, NDArray* w,
                                               NDArray* z, NDArray* bias, const kernelspec::WindowRegion& region) {
  // oneDNN's NVIDIA backend declines the fused call for grouped convolution with the comment "cuDNN has a correctness
  // issue for fusion of group conv"; the dense convolution is the only expansion registered with a bias row.
  if (region.expansion != kernelspec::ConvolutionExpansion::CONV_IM2COL_GEMM || region.depthMultiplier != 0)
    return "cuDNN convolution+bias: the fused call is registered for the dense, ungrouped convolution only";
  if (bias == nullptr) return "cuDNN convolution+bias: the bias operand is missing";
  // The fused call's documented dtype table (cudnnUtils.h) is CudnnFamily::CONVOLUTION's: data, weights, result and
  // bias in one type, which cudnnOperandRejection holds all four operands to.
  const std::string operands =
      cudnnOperandRejection("cuDNN convolution+bias", {x, w, z, bias}, CudnnFamily::CONVOLUTION);
  if (!operands.empty()) return operands;
  const int channelAxis = region.channelsFirst ? 1 : z->rankOf() - 1;
  if (!kernelspec::matmulBiasBindable(bias, z->dataType(), z->sizeAt(channelAxis)))
    return "cuDNN convolution+bias: the bias must be a dense rank-1 operand of the output's dtype with one value per "
           "output channel";
  // windowPadAdapter bakes an asymmetric-SAME remainder or a causal front deficit into a dense, enlarged copy of the data
  // operand, and run() describes that copy to cuDNN with 32-bit extents and strides: the probe below describes the same
  // copy, so it has to fit the same way.
  const int firstSpatial = region.channelsFirst ? 2 : 1;
  LongType enlargedElements = 1;
  for (int i = 0; i < x->rankOf(); ++i) {
    LongType extent = x->sizeAt(i);
    if (i >= firstSpatial && i < firstSpatial + region.spatial)
      extent += region.windowPadFrontExtra(i - firstSpatial) + region.windowPadTrailingExtra(i - firstSpatial);
    enlargedElements *= extent;
  }
  if (enlargedElements > static_cast<LongType>(std::numeric_limits<int>::max()))
    return "cuDNN convolution+bias: the padded data operand has more elements than a cuDNN descriptor can stride";
  // The verdict is a pure function of the resolved call (its fingerprint carries every operand's dtype, shape and strides,
  // the window's pads, strides and dilations, and the device), so a call asks cuDNN once per thread, exactly as the
  // artifact cache of runForward builds its descriptors once, instead of creating four descriptors and running the
  // Algorithm_v7 query on every eager execution.
  static kernelspec::DelegationArtifactCache<std::string> algorithmVerdicts;
  return algorithmVerdicts.getOrBuild(call, [&]() {
    const CudnnConvProbeDescriptors probe = cudnnConvProbeDescriptors(x, w, z, region, /*adaptedData=*/true);
    auto* handle = reinterpret_cast<cudnnHandle_t*>(x->getContext()->getCuDnnHandle());
    return cudnnConvolutionForwardAlgoUsable(*handle, cudnnFusedConvolutionAlgo(), probe.x, probe.w, probe.conv,
                                             probe.z);
  });
}

// DECONV_GEMM_COL2IM(_BP): cuDNN has no deconvolution primitive, so run() routes
// a deconv-shaped region to runDeconvForward/runDeconvBackward instead of the regular (possibly
// depthwise) runForward/runBackward below. Declared here (moved up from its own anonymous
// namespace below run()) so capability() above -- which now needs it for deconv-aware
// BFLOAT16/DOUBLE role mapping -- can call it; still internal-linkage, same translation unit.
bool isDeconvExpansion(kernelspec::ConvolutionExpansion e) {
  return e == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM ||
         e == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM_BP;
}
}  // namespace

std::string CudnnConvolutionPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs,
                                                   kernelspec::DelegationCallState& state) const {
  const kernelspec::WindowRegion& region = cudnnWindowRegion(call, state);
  if (!region.ok()) return region.reason;
  // Depthwise (ADR-0159 gap G19 closed): `region.depthMultiplier != 0` no longer
  // declines outright. `denseWeights(/*grouped=*/true)`, bound to the depthwise row's weight slot
  // (cudnnOps.cu's cudnnDepthwiseConvolutionRows), already declines via its own admit() whenever
  // windowWeights() cannot resolve a grouped permutation for the weight operand's actual shape --
  // the SAME division of labor the non-grouped rows above already rely on for denseWeights(false).
  // The one depthwise-specific invariant that adapter does NOT check (it only sees the weight
  // operand, not the data/output pair) is validated directly below.
  if (region.spatial != 2 && region.spatial != 3) return "cuDNN CONVOLUTION supports spatial rank 2 or 3 only";
  if (region.roles.size() < 2 || region.roles[0] < 0 || region.roles[1] < 0)
    return "cuDNN CONVOLUTION region has no data/weights role";
  NDArray* x = roleInput(inputs, region.roles[0]);
  NDArray* w = roleInput(inputs, region.roles[1]);
  if (x == nullptr || w == nullptr) return "cuDNN CONVOLUTION: missing data/weights operand";
  if (x->rankOf() != region.spatial + 2 || w->rankOf() != region.spatial + 2)
    return "cuDNN CONVOLUTION operand rank disagrees with the window region's spatial rank";
  if (region.depthMultiplier != 0) {
    const int channelAxis = region.channelsFirst ? 1 : x->rankOf() - 1;
    const LongType iC = x->sizeAt(channelAxis);
    if (outputs.size() > 0 && outputs[0] != nullptr &&
        outputs[0]->sizeAt(region.channelsFirst ? 1 : outputs[0]->rankOf() - 1) != iC * region.depthMultiplier)
      return "cuDNN CONVOLUTION depthwise needs output channels == input channels * depth multiplier";
  }
  // Weight layout (ADR-0159): kernelspec::denseWeights(/*grouped=*/false),
  // bound to this row's weight INPUT slot (cudnnOps.cu's cudnnConvolutionRows), bakes a
  // non-canonical wFormat-0 ([k...,iC,oC]) weight array into a dense scratch copy in cuDNN's own
  // canonical order ([oC,iC,k...] for NCHW, [oC,k...,iC] for NHWC -- native's wFormat 1 / 2
  // respectively) before run() ever builds the filter descriptor -- generalizing the hand-written
  // conv2d.cu's own forward PLATFORM_IMPL repack. `w` itself therefore no longer needs checking
  // here; denseWeights()'s own admit() already declines whenever windowWeights() cannot resolve a
  // permutation. A weight-GRADIENT OUTPUT (gradW, backward only) is NOT covered by that adapter
  // (read-only by design -- see its own doc comment in DelegationBackend.h), so gradW's layout is
  // still checked below, only when a backward call actually requests it.
  // Padding (ADR-0159): kernelspec::
  // windowPadAdapter(), bound to this row's data input (and, for a backward row, its
  // data-gradient OUTPUT) slot, bakes BOTH the common asymmetric-SAME trailing-pad remainder
  // (padsEnd > padsBegin, generalizing the hand-written conv2d.cu's own
  // checkConv2dCUDNNPadAsymmetric) AND the CAUSAL-shaped front deficit (padsBegin > padsEnd,
  // generalizing checkConv2dCUDNNPadCausal) into a zero-padded scratch copy, via
  // WindowRegion::windowPadFrontExtra/windowPadTrailingExtra. The descriptor's own symmetric pad
  // argument above now reads windowPadBase(i) (= min(padsBegin[i], padsEnd[i])), not
  // padsBegin[i], so no padding shape this row decodes is declined here anymore.

  if (region.forwardOnly()) {
    if (outputs.size() != 1 || outputs[0] == nullptr) return "cuDNN CONVOLUTION forward needs exactly one result";
    NDArray* z = outputs[0];
    if (z->rankOf() != region.spatial + 2)
      return "cuDNN CONVOLUTION output rank disagrees with the window region's spatial rank";
    const std::string operands =
        cudnnOperandRejection("cuDNN convolution", {x, w, z}, CudnnFamily::CONVOLUTION);
    if (!operands.empty()) return operands;
    // A forward call that binds a bias operand is a conv2d / conv3dnew "_bias" row (cudnnOps.cu): its bias add is part
    // of the ONE cudnnConvolutionBiasActivationForward it runs, so it is admitted by that call's own contract. The
    // bias-free rows run cudnnConvolutionForward and need nothing more. Depthwise and deconvolution register no bias
    // row (cudnnOps.cu's header says why), so a biased call of either never resolves to this primitive; the rejection
    // declines any other expansion regardless.
    const bool biased = region.roles.size() > 2 && region.roles[2] >= 0;
    if (x->dataType() == BFLOAT16) {
      if (!cudnnDeviceComputesBfloat16(x->getContext()->getDeviceID()))
        return "cuDNN convolution: this device does not compute BFLOAT16 (needs sm_80+/Ampere)";
      // Device-generation support is necessary but not sufficient: cuDNN's own per-shape
      // Algorithm_v7 heuristic (cudnnConvBflat16AlgoExists) still has to report a usable
      // algorithm for this exact descriptor set -- the same class of per-shape gap
      // miopen_bridge::convolutionSolverUsable closes for MIOpen. DECONV forward is conv
      // BACKWARD_DATA with the data roles swapped (runDeconvForward's own doc comment): z (deconv's
      // real output) plays the forward-pass "input" role, x (deconv's real input) plays the
      // forward-pass "output/gradO" role -- the exact pair cudnnConvolutionAlgoExists's own fixed
      // (x, w, conv, y) role contract expects regardless of direction. A biased call skips this
      // "some algorithm exists" question: the fused call runs one fixed algorithm, and
      // cudnnFusedConvolutionBiasRejection below asks about exactly that one.
      if (!biased) {
        const bool deconv = isDeconvExpansion(region.expansion);
        NDArray* probeInput = deconv ? z : x;
        NDArray* probeOutput = deconv ? x : z;
        const CudnnConvProbeDirection probeDirection =
            deconv ? CudnnConvProbeDirection::BACKWARD_DATA : CudnnConvProbeDirection::FORWARD;
        if (!cudnnConvBflat16AlgoExists(probeInput, w, probeOutput, region, probeDirection))
          return "cuDNN convolution: cuDNN's Algorithm_v7 heuristic has no usable BFLOAT16 algorithm for this shape";
      }
    }
    if (!biased) return "";
    return cudnnFusedConvolutionBiasRejection(call, x, w, z, roleInput(inputs, region.roles[2]), region);
  }

  // Backward: region.extended = {pointwise, gradient (gradO's INPUT index), dataGradientOutput,
  // weightGradientOutput, pointwiseGradientOutput, biasGradientOutput}; the *Output entries are
  // OUTPUT indices (ADR-0159; mirrors onednnConvolution.cpp's own
  // OneDnnConvolutionPrimitive capability()/runConv exactly, cuDNN backward calls substituted for
  // dnnl's).
  if (region.extended.size() < 6) return "cuDNN CONVOLUTION backward region has incomplete extended roles";
  NDArray* gradO = roleInput(inputs, region.extended[1]);
  if (gradO == nullptr || gradO->isEmpty()) return "cuDNN CONVOLUTION backward has no upstream gradient (gradO)";
  if (gradO->rankOf() != region.spatial + 2)
    return "cuDNN CONVOLUTION gradO rank disagrees with the window region's spatial rank";
  NDArray* gradI = roleOutput(outputs, region.extended[2]);
  NDArray* gradW = roleOutput(outputs, region.extended[3]);
  NDArray* gradB = roleOutput(outputs, region.extended[5]);
  if (gradI == nullptr && gradW == nullptr) return "cuDNN CONVOLUTION backward names no gradient output";
  if (gradI != nullptr && gradI->rankOf() != region.spatial + 2)
    return "cuDNN CONVOLUTION gradI rank disagrees with the window region's spatial rank";
  if (gradW != nullptr) {
    if (gradW->rankOf() != region.spatial + 2)
      return "cuDNN CONVOLUTION gradW rank disagrees with the window region's spatial rank";
    // gradW shares the ONE FilterDesc built for `w` (same shape/layout) and is NOT covered by
    // the weight-input denseWeights() adapter (read-only by design -- its own doc comment in
    // DelegationBackend.h), so -- unlike `w` itself above, which the adapter now bakes
    // regardless of its original layout -- a backward call that also requests gradW still needs
    // BOTH `w`'s ORIGINAL layout and gradW's own buffer already dense in cuDNN's canonical order.
    const bool weightLayoutMatchesData =
        (region.channelsFirst && region.weightLayout == 1) || (!region.channelsFirst && region.weightLayout == 2);
    if (!weightLayoutMatchesData)
      return "cuDNN CONVOLUTION needs a weight array already dense in cuDNN's own canonical order "
             "(wFormat 1 for NCHW / 2 for NHWC) when a weight-gradient output is requested "
             "(denseWeights() adapts the weight INPUT but not a weight-gradient OUTPUT)";
    if (!cudnnIsDenseC(w))
      return "cuDNN CONVOLUTION needs a dense (packed) weight array matching its declared layout "
             "when a weight-gradient output is requested";
    if (!cudnnIsDenseC(gradW))
      return "cuDNN CONVOLUTION needs a dense (packed) gradW array matching the weight layout";
  }
  std::vector<NDArray*> operands = {x, w, gradO};
  if (gradI != nullptr) operands.push_back(gradI);
  if (gradW != nullptr) operands.push_back(gradW);
  if (gradB != nullptr) operands.push_back(gradB);
  const std::string rejection =
      cudnnOperandRejection("cuDNN convolution_bp", operands, CudnnFamily::CONVOLUTION);
  if (!rejection.empty()) return rejection;
  if (x->dataType() == BFLOAT16) {
    if (!cudnnDeviceComputesBfloat16(x->getContext()->getDeviceID()))
      return "cuDNN convolution_bp: this device does not compute BFLOAT16 (needs sm_80+/Ampere)";
    // Same per-shape algorithm-existence probe as the forward branch, separately for each
    // requested gradient (cuDNN's backward-data and backward-filter algorithm sets differ). DECONV
    // backward decomposes into a plain FORWARD conv of gradO for gradI (gradO plays "input", x
    // plays "output" -- gradI has x's shape) plus BACKWARD_WEIGHTS over the same (gradO, x) pair for
    // gradW (runDeconvBackward's own doc comment); plain conv/depthwise keep the unswapped
    // (x, w, gradO) triple and BACKWARD_DATA/BACKWARD_WEIGHTS directions, unchanged.
    const bool deconv = isDeconvExpansion(region.expansion);
    NDArray* bwInput = deconv ? gradO : x;
    NDArray* bwOutput = deconv ? x : gradO;
    const CudnnConvProbeDirection gradIDirection =
        deconv ? CudnnConvProbeDirection::FORWARD : CudnnConvProbeDirection::BACKWARD_DATA;
    if (gradI != nullptr && !cudnnConvBflat16AlgoExists(bwInput, w, bwOutput, region, gradIDirection))
      return "cuDNN convolution_bp: cuDNN's Algorithm_v7 heuristic has no usable BFLOAT16 algorithm for gradI";
    if ((gradW != nullptr || gradB != nullptr) &&
        !cudnnConvBflat16AlgoExists(bwInput, w, bwOutput, region, CudnnConvProbeDirection::BACKWARD_WEIGHTS))
      return "cuDNN convolution_bp: cuDNN's Algorithm_v7 heuristic has no usable BFLOAT16 algorithm for gradW/gradB";
  }
  return "";
}

Status CudnnConvolutionPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                      const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                                      kernelspec::DelegationCallState& state) {
  const kernelspec::WindowRegion& region = cudnnWindowRegion(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN CONVOLUTION run: " + region.reason);
  if (isDeconvExpansion(region.expansion))
    return region.forwardOnly() ? runDeconvForward(call, region, inputs, outputs)
                                : runDeconvBackward(call, region, inputs, outputs);
  if (region.forwardOnly()) return runForward(call, region, inputs, outputs);
  return runBackward(call, region, inputs, outputs);
}

Status CudnnConvolutionPrimitive::runForward(const kernelspec::ResolvedProgramCall& call,
                                             const kernelspec::WindowRegion& region,
                                             const std::vector<NDArray*>& inputs,
                                             const std::vector<NDArray*>& outputs) {
  NDArray* input = inputs[static_cast<size_t>(region.roles[0])];
  NDArray* weights = inputs[static_cast<size_t>(region.roles[1])];
  NDArray* output = outputs[0];
  const int spatial = region.spatial;
  const bool isNCHW = region.channelsFirst;
  // A conv2d / conv3dnew "_bias" row (cudnnOps.cu) binds its bias as API operand roles[2]. capability() admitted it
  // through cudnnFusedConvolutionBiasRejection, so it is a dense rank-1 [oC] array of the output's dtype, and the call
  // below is ONE cudnnConvolutionBiasActivationForward rather than cudnnConvolutionForward.
  const bool biased = region.roles.size() > 2 && region.roles[2] >= 0;
  NDArray* bias = biased ? inputs[static_cast<size_t>(region.roles[2])] : nullptr;

  auto* context = input->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  // oC/iC come from the output/input arrays' own channel axis, never the weight array's shape:
  // cuDNN's FilterDesc parameter order is always [oC, iC, k...] regardless of `format` (format
  // only changes how that logical order is laid out in memory), exactly as the deleted conv2d.cu
  // read oC/iC off input/output through getSizesAndIndexesConv2d rather than off the weights.
  const int channelAxis = isNCHW ? 1 : input->rankOf() - 1;
  const LongType oC = output->sizeAt(channelAxis);

  // ADR-0159 B5: descriptors + chosen algorithm + workspace SIZE are built once per call
  // fingerprint and reused on every replay -- cudnnConvForwardAlgo is already
  // capture-safe (DebugHelper::streamIsBeingCaptured gates Find* vs. the Get*_v7 heuristic
  // internally), so a cache hit issues no cuDNN API calls at all here beyond cudnnSetStream.
  CudnnConvolutionArtifact& artifact = _artifacts.getOrBuild(call, [&]() {
    CudnnConvolutionArtifact built;
    const cudnnTensorFormat_t format = cudnnDataFormatTag(isNCHW);
    const std::vector<int> dataAxes = cudnnChannelFirstAxes(spatial + 2, isNCHW);
    setCudnnTensorFromArray(built.x, cudnnDataType(input->dataType()), *input, dataAxes);
    setCudnnTensorFromArray(built.z, cudnnDataType(output->dataType()), *output, dataAxes);

    const LongType iC = input->sizeAt(channelAxis);
    // Depthwise (ADR-0159 gap G19): `groups` is `windowWeights()`'s own contract --
    // the weights' iC extent for a grouped row, 1 for a plain (non-grouped) one (RowDispatch.h's
    // own doc comment on WindowWeights). cuDNN's grouped-conv filter descriptor is [K=oC,
    // C/groups, k...] regardless of group count; the `denseWeights(/*grouped=*/true)` adapter
    // bound to this row's weight slot (cudnnOps.cu's cudnnDepthwiseConvolutionRows) already
    // bakes the weight buffer into dense [groups, mC, k...] order -- the SAME flat memory layout
    // cuDNN's own grouped-filter convention expects (group g's mC contiguous output channels at
    // offset g*mC), so no separate reshape of the buffer itself is needed here, only the
    // descriptor's declared C/groups dimension.
    std::vector<LongType> weightShape(static_cast<size_t>(weights->rankOf()));
    for (int i = 0; i < weights->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = weights->sizeAt(i);
    const kernelspec::WindowWeights ww = kernelspec::windowWeights(region, weightShape, region.depthMultiplier != 0);
    const LongType groups = ww.groups > 0 ? ww.groups : 1;
    std::vector<int> filterDims(static_cast<size_t>(spatial + 2));
    filterDims[0] = static_cast<int>(oC);
    filterDims[1] = static_cast<int>(iC / groups);
    for (int i = 0; i < spatial; ++i) filterDims[2 + i] = static_cast<int>(region.kernel[i]);
    built.w.set(cudnnDataType(weights->dataType()), format, spatial + 2, filterDims.data());

    // windowPadBase(i), not padsBegin[i] (ADR-0159): the
    // SYMMETRIC pad this descriptor applies to BOTH sides of `input`/`z`'s already-adapted
    // (windowPadAdapter-enlarged) extent. The two coincide for the pre-existing asymmetric-SAME
    // trailing-remainder shape (padsBegin <= padsEnd); CAUSAL (padsBegin > padsEnd) needs
    // windowPadBase == padsEnd (typically 0) so the front deficit windowPadAdapter baked into
    // `input`'s own enlarged buffer is not ALSO re-applied here as a redundant symmetric pad.
    std::vector<int> padA(spatial), strideA(spatial), dilationA(spatial);
    for (int i = 0; i < spatial; ++i) {
      padA[i] = static_cast<int>(region.windowPadBase(i));
      strideA[i] = static_cast<int>(region.strides[i]);
      dilationA[i] = static_cast<int>(region.dilations[i]);
    }
    built.conv.set(spatial, padA.data(), strideA.data(), dilationA.data(), CUDNN_CROSS_CORRELATION,
                   cudnnComputeType(output->dataType()));
    setCudnnConvMathType(built.conv);
    if (groups > 1)
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionGroupCount),
                              cudnnSetConvolutionGroupCount(built.conv, static_cast<int>(groups)));

    // A biased call runs the fused call's one legal algorithm (cudnnFusedConvolutionAlgo); a plain call keeps the
    // searched choice.
    built.algo = biased ? cudnnFusedConvolutionAlgo()
                        : cudnnConvForwardAlgo(*handle, built.x, built.w, built.conv, built.z);
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnGetConvolutionForwardWorkspaceSize),
        cudnnGetConvolutionForwardWorkspaceSize(*handle, built.x, built.w, built.conv, built.z, built.algo,
                                                &built.workspaceSize));
    if (biased) {
      // The bias as the API's [1, oC, 1...] tensor: one value per output channel, unit stride, spatial + 2 dimensions
      // like z (a fixed 4D descriptor would be wrong for conv3dnew's 5D). NCHW describes it for both data layouts
      // because only the channel extent is not 1.
      std::vector<int> biasShape(static_cast<size_t>(spatial + 2), 1);
      biasShape[1] = static_cast<int>(oC);
      built.bias.setEx(CUDNN_TENSOR_NCHW, cudnnDataType(bias->dataType()), spatial + 2, biasShape.data());
      // IDENTITY: a bias-only epilogue must not clamp (RELU would). cuDNN allows it only with the algorithm above, and
      // answers CUDNN_STATUS_NOT_SUPPORTED to any activation descriptor whose NaN option is not CUDNN_NOT_PROPAGATE_NAN
      // (the call's documented NOT_SUPPORTED list; oneDNN's NVIDIA backend builds the same descriptor). The option does
      // nothing for IDENTITY, so a NaN in the data still reaches the result through the convolution's own arithmetic.
      built.activation.set(CUDNN_ACTIVATION_IDENTITY, CUDNN_NOT_PROPAGATE_NAN, 1.0);
    }
    return built;
  });

  // Workspace is never cached (ADR-0159 B5 point 3): the SIZE is, the buffer
  // address always comes fresh from the pool/LaunchContext path.
  VendorWorkspace ws(context, artifact.workspaceSize, "cuDNN convolution workspace");
  void* wsData = ws.data();

  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha1 =
      cudnnScalingFactor(output->dataType(), alpha32, alpha64);
  const void* betaZero =
      cudnnScalingFactor(output->dataType(), beta32, beta64);

  if (!biased) {
    NDArray::prepareSpecialUse({output}, {input, weights});
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionForward),
        cudnnConvolutionForward(*handle, alpha1, artifact.x, input->specialBuffer(), artifact.w,
                                weights->specialBuffer(), artifact.conv, artifact.algo, wsData,
                                artifact.workspaceSize, betaZero, artifact.z, output->specialBuffer()));
    NDArray::registerSpecialUse({output}, {input, weights});
    return Status::OK;
  }

  // y = IDENTITY(alpha1 * conv(x, w) + alpha2 * z + bias) with alpha1 = 1 and alpha2 = 0, so y = conv(x, w) + bias in the
  // compute type (cudnnComputeType: FLOAT for HALF, BFLOAT16 and FLOAT32 data, DOUBLE for DOUBLE) and stored once.
  // cuDNN needs a valid z descriptor / pointer pair even
  // when its scale is zero; z = y with a zero scale is the call oneDNN's NVIDIA backend issues for its own conv + bias
  // (cudnn_convolution_impl.hpp passes its output as z). The output is write-only here: it is not named as an input of
  // the prepare/register pair below.
  NDArray::prepareSpecialUse({output}, {input, weights, bias});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnConvolutionBiasActivationForward),
      cudnnConvolutionBiasActivationForward(*handle, alpha1, artifact.x, input->specialBuffer(), artifact.w,
                                            weights->specialBuffer(), artifact.conv, artifact.algo, wsData,
                                            artifact.workspaceSize, betaZero, artifact.z, output->specialBuffer(),
                                            artifact.bias, bias->specialBuffer(), artifact.activation, artifact.z,
                                            output->specialBuffer()));
  NDArray::registerSpecialUse({output}, {input, weights, bias});
  return Status::OK;
}

// Built once per call fingerprint, reused on every subsequent run (ADR-0159 B5 add-on), the
// backward analogue of CudnnConvolutionArtifact: gradI/gradW's descriptors + the chosen
// backward-data/backward-filter algorithms + their workspace SIZEs. `dw` describes BOTH `weights`
// and `gradW` (same shape/layout, exactly as the deleted conv2dBpCUDNN's own single FilterDesc
// `dw` did) -- there is no separate weights-only descriptor. `hasDataGrad`/`hasWeightGrad` record
// which of gradI/gradW this call actually asked for (conv2d_bp's own gradW-only / gradI-only
// shape, mirroring onednnConvolution.cpp's BackwardArtifact).
struct CudnnConvolutionBackwardArtifact {
  CudnnTensor x, dx, dz;
  FilterDesc dw;
  ConvolutionDesc conv;
  cudnnConvolutionBwdDataAlgo_t dataAlgo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
  cudnnConvolutionBwdFilterAlgo_t filterAlgo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
  size_t dataWorkspaceSize = 0;
  size_t filterWorkspaceSize = 0;
  bool hasDataGrad = false;
  bool hasWeightGrad = false;
};

Status CudnnConvolutionPrimitive::runBackward(const kernelspec::ResolvedProgramCall& call,
                                              const kernelspec::WindowRegion& region,
                                              const std::vector<NDArray*>& inputs,
                                              const std::vector<NDArray*>& outputs) {
  NDArray* input = inputs[static_cast<size_t>(region.roles[0])];
  NDArray* weights = inputs[static_cast<size_t>(region.roles[1])];
  NDArray* gradO = inputs[static_cast<size_t>(region.extended[1])];
  NDArray* gradI = roleOutput(outputs, region.extended[2]);
  NDArray* gradW = roleOutput(outputs, region.extended[3]);
  NDArray* gradB = roleOutput(outputs, region.extended[5]);
  const int spatial = region.spatial;
  const bool isNCHW = region.channelsFirst;

  auto* context = input->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const int channelAxis = isNCHW ? 1 : input->rankOf() - 1;
  const LongType oC = gradO->sizeAt(channelAxis);
  const LongType iC = input->sizeAt(channelAxis);

  CudnnConvolutionBackwardArtifact& artifact = _backwardArtifacts.getOrBuild(call, [&]() {
    CudnnConvolutionBackwardArtifact built;
    built.hasDataGrad = gradI != nullptr;
    built.hasWeightGrad = gradW != nullptr;
    const cudnnTensorFormat_t format = cudnnDataFormatTag(isNCHW);
    const std::vector<int> dataAxes = cudnnChannelFirstAxes(spatial + 2, isNCHW);
    setCudnnTensorFromArray(built.x, cudnnDataType(input->dataType()), *input, dataAxes);
    setCudnnTensorFromArray(built.dz, cudnnDataType(gradO->dataType()), *gradO, dataAxes);
    if (built.hasDataGrad) setCudnnTensorFromArray(built.dx, cudnnDataType(gradI->dataType()), *gradI, dataAxes);

    // Depthwise (ADR-0159 gap G19): see runForward's own doc comment on `groups` --
    // identical contract, `gradW` sharing the ONE `dw` filter descriptor built for `weights`
    // (same shape/layout either way, matching this function's own pre-existing comment above).
    std::vector<LongType> weightShape(static_cast<size_t>(weights->rankOf()));
    for (int i = 0; i < weights->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = weights->sizeAt(i);
    const kernelspec::WindowWeights ww = kernelspec::windowWeights(region, weightShape, region.depthMultiplier != 0);
    const LongType groups = ww.groups > 0 ? ww.groups : 1;
    std::vector<int> filterDims(static_cast<size_t>(spatial + 2));
    filterDims[0] = static_cast<int>(oC);
    filterDims[1] = static_cast<int>(iC / groups);
    for (int i = 0; i < spatial; ++i) filterDims[2 + i] = static_cast<int>(region.kernel[i]);
    const DataType filterType = built.hasWeightGrad ? gradW->dataType() : weights->dataType();
    built.dw.set(cudnnDataType(filterType), format, spatial + 2, filterDims.data());

    // windowPadBase(i), not padsBegin[i] -- see runForward's own doc comment above (same rule,
    // same CAUSAL generalization, applied to the backward row's input/gradI pair).
    std::vector<int> padA(spatial), strideA(spatial), dilationA(spatial);
    for (int i = 0; i < spatial; ++i) {
      padA[i] = static_cast<int>(region.windowPadBase(i));
      strideA[i] = static_cast<int>(region.strides[i]);
      dilationA[i] = static_cast<int>(region.dilations[i]);
    }
    built.conv.set(spatial, padA.data(), strideA.data(), dilationA.data(), CUDNN_CROSS_CORRELATION,
                   cudnnComputeType(gradO->dataType()));
    setCudnnConvMathType(built.conv);
    if (groups > 1)
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionGroupCount),
                              cudnnSetConvolutionGroupCount(built.conv, static_cast<int>(groups)));

    if (built.hasWeightGrad) {
      built.filterAlgo = cudnnConvBackwardFilterAlgo(*handle, built.x, built.dz, built.conv, built.dw);
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionBackwardFilterWorkspaceSize),
                              cudnnGetConvolutionBackwardFilterWorkspaceSize(
                                  *handle, built.x, built.dz, built.conv, built.dw, built.filterAlgo,
                                  &built.filterWorkspaceSize));
    }
    if (built.hasDataGrad) {
      built.dataAlgo = cudnnConvBackwardDataAlgo(*handle, built.dw, built.dz, built.conv, built.dx);
      CHECK_CUDNN_FAILURE_MSG(
          STRINGIZE(cudnnGetConvolutionBackwardDataWorkspaceSize),
          cudnnGetConvolutionBackwardDataWorkspaceSize(*handle, built.dw, built.dz, built.conv, built.dx,
                                                       built.dataAlgo, &built.dataWorkspaceSize));
    }
    return built;
  });

  VendorWorkspace wsFilter(context, artifact.filterWorkspaceSize, "cuDNN backward-filter workspace");
  void* wsFilterData = wsFilter.data();
  VendorWorkspace wsData_(context, artifact.dataWorkspaceSize, "cuDNN backward-data workspace");
  void* wsDataData = wsData_.data();

  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      cudnnScalingFactor(gradO->dataType(), alpha32, alpha64);
  const void* beta =
      cudnnScalingFactor(gradO->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
  if (gradB != nullptr) {
    std::vector<int> bShape(static_cast<size_t>(spatial + 2), 1);
    bShape[1] = static_cast<int>(oC);
    CudnnTensor db;
    db.setEx(CUDNN_TENSOR_NCHW, cudnnDataType(gradB->dataType()), spatial + 2, bShape.data());
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardBias),
        cudnnConvolutionBackwardBias(*handle, alpha, artifact.dz, gradO->specialBuffer(), beta, db,
                                     gradB->specialBuffer()));
  }
  if (gradW != nullptr) {
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardFilter),
        cudnnConvolutionBackwardFilter(*handle, alpha, artifact.x, input->specialBuffer(), artifact.dz,
                                       gradO->specialBuffer(), artifact.conv, artifact.filterAlgo, wsFilterData,
                                       artifact.filterWorkspaceSize, beta, artifact.dw, gradW->specialBuffer()));
  }
  if (gradI != nullptr) {
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardData),
        cudnnConvolutionBackwardData(*handle, alpha, artifact.dw, weights->specialBuffer(), artifact.dz,
                                     gradO->specialBuffer(), artifact.conv, artifact.dataAlgo, wsDataData,
                                     artifact.dataWorkspaceSize, beta, artifact.dx, gradI->specialBuffer()));
  }
  NDArray::registerSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// DECONV_GEMM_COL2IM forward: deconv2d/deconv3d's own op, serviced by
// cudnnConvolutionBackwardData with the data roles swapped (x=deconv's own
// input plays the "dy" argument, z=output plays "dx"), ported from the
// deleted deconv2d.cu's deconv2dCUDNN. The filter descriptor is
// [K=iC, C=oC, k...] (deconv's own input/output channel counts, in that
// order) -- see cudnnPrimitives.h's runDeconvForward doc comment for why
// denseWeights(false) already bakes any wFormat into exactly this layout for
// a DECONV region, with no separate weight adapter needed.
struct CudnnDeconvForwardArtifact {
  CudnnTensor x, z;
  FilterDesc w;
  ConvolutionDesc conv;
  cudnnConvolutionBwdDataAlgo_t algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
  size_t workspaceSize = 0;
};

Status CudnnConvolutionPrimitive::runDeconvForward(const kernelspec::ResolvedProgramCall& call,
                                                    const kernelspec::WindowRegion& region,
                                                    const std::vector<NDArray*>& inputs,
                                                    const std::vector<NDArray*>& outputs) {
  NDArray* input = inputs[static_cast<size_t>(region.roles[0])];
  NDArray* weights = inputs[static_cast<size_t>(region.roles[1])];
  NDArray* output = outputs[0];
  const int spatial = region.spatial;
  const bool isNCHW = region.channelsFirst;

  auto* context = input->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const int channelAxis = isNCHW ? 1 : input->rankOf() - 1;
  const LongType iC = input->sizeAt(channelAxis);
  const LongType oC = output->sizeAt(channelAxis);

  CudnnDeconvForwardArtifact& artifact = _deconvForwardArtifacts.getOrBuild(call, [&]() {
    CudnnDeconvForwardArtifact built;
    const cudnnTensorFormat_t format = cudnnDataFormatTag(isNCHW);
    const std::vector<int> dataAxes = cudnnChannelFirstAxes(spatial + 2, isNCHW);
    // `x` plays cudnnConvolutionBackwardData's "dy" argument (descriptor built from deconv's
    // own input, which denseWeights/windowPadAdapter never touch), `z` plays "dx" (built from
    // deconv's own output).
    setCudnnTensorFromArray(built.x, cudnnDataType(input->dataType()), *input, dataAxes);
    setCudnnTensorFromArray(built.z, cudnnDataType(output->dataType()), *output, dataAxes);

    std::vector<int> filterDims(static_cast<size_t>(spatial + 2));
    filterDims[0] = static_cast<int>(iC);
    filterDims[1] = static_cast<int>(oC);
    for (int i = 0; i < spatial; ++i) filterDims[2 + i] = static_cast<int>(region.kernel[i]);
    built.w.set(cudnnDataType(weights->dataType()), format, spatial + 2, filterDims.data());

    std::vector<int> padA(spatial), strideA(spatial), dilationA(spatial);
    for (int i = 0; i < spatial; ++i) {
      padA[i] = static_cast<int>(region.padsBegin[i]);
      strideA[i] = static_cast<int>(region.strides[i]);
      dilationA[i] = static_cast<int>(region.dilations[i]);
    }
    built.conv.set(spatial, padA.data(), strideA.data(), dilationA.data(), CUDNN_CROSS_CORRELATION,
                   cudnnComputeType(output->dataType()));
    setCudnnConvMathType(built.conv);

    built.algo = cudnnConvBackwardDataAlgo(*handle, built.w, built.x, built.conv, built.z);
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnGetConvolutionBackwardDataWorkspaceSize),
        cudnnGetConvolutionBackwardDataWorkspaceSize(*handle, built.w, built.x, built.conv, built.z, built.algo,
                                                     &built.workspaceSize));
    return built;
  });

  VendorWorkspace ws(context, artifact.workspaceSize, "cuDNN convolution workspace");
  void* wsData = ws.data();

  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      cudnnScalingFactor(output->dataType(), alpha32, alpha64);
  const void* beta =
      cudnnScalingFactor(output->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({output}, {input, weights});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnConvolutionBackwardData),
      cudnnConvolutionBackwardData(*handle, alpha, artifact.w, weights->specialBuffer(), artifact.x,
                                   input->specialBuffer(), artifact.conv, artifact.algo, wsData,
                                   artifact.workspaceSize, beta, artifact.z, output->specialBuffer()));
  NDArray::registerSpecialUse({output}, {input, weights});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// DECONV_GEMM_COL2IM_BP backward: deconv2d_bp/deconv3d_bp, ported from the deleted deconv2d.cu's
// deconv2dBpCUDNN. By the forward/backward transpose duality (deconv's forward borrows regular
// conv's backward-data above), deconv's OWN backward borrows regular conv's FORWARD/backward-
// filter instead: gradI = cudnnConvolutionForward(x=gradO, w=weights, y=gradI) (the SAME
// [iC,oC,k...] filter descriptor the forward direction built), gradW = cudnnConvolutionBackward-
// Filter(x=gradO, dy=input, dw=gradW), gradB = cudnnConvolutionBackwardBias(gradO). All three
// read/write gradO/input/gradI/gradW/gradB directly; there is no "x plays dy" renaming needed
// here because gradO already has the shape backward-data's `dz`/forward's `x` argument needs.
struct CudnnDeconvBackwardArtifact {
  CudnnTensor dz, x, dx;
  FilterDesc w;
  ConvolutionDesc conv;
  cudnnConvolutionFwdAlgo_t fwdAlgo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  cudnnConvolutionBwdFilterAlgo_t filterAlgo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
  size_t fwdWorkspaceSize = 0;
  size_t filterWorkspaceSize = 0;
  bool hasDataGrad = false;
  bool hasWeightGrad = false;
};

Status CudnnConvolutionPrimitive::runDeconvBackward(const kernelspec::ResolvedProgramCall& call,
                                                     const kernelspec::WindowRegion& region,
                                                     const std::vector<NDArray*>& inputs,
                                                     const std::vector<NDArray*>& outputs) {
  NDArray* input = inputs[static_cast<size_t>(region.roles[0])];
  NDArray* weights = inputs[static_cast<size_t>(region.roles[1])];
  NDArray* gradO = inputs[static_cast<size_t>(region.extended[1])];
  NDArray* gradI = roleOutput(outputs, region.extended[2]);
  NDArray* gradW = roleOutput(outputs, region.extended[3]);
  NDArray* gradB = roleOutput(outputs, region.extended[5]);
  const int spatial = region.spatial;
  const bool isNCHW = region.channelsFirst;

  auto* context = input->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const int channelAxis = isNCHW ? 1 : input->rankOf() - 1;
  const LongType iC = input->sizeAt(channelAxis);
  const LongType oC = gradO->sizeAt(channelAxis);

  CudnnDeconvBackwardArtifact& artifact = _deconvBackwardArtifacts.getOrBuild(call, [&]() {
    CudnnDeconvBackwardArtifact built;
    built.hasDataGrad = gradI != nullptr;
    built.hasWeightGrad = gradW != nullptr;
    const cudnnTensorFormat_t format = cudnnDataFormatTag(isNCHW);
    const std::vector<int> dataAxes = cudnnChannelFirstAxes(spatial + 2, isNCHW);
    setCudnnTensorFromArray(built.dz, cudnnDataType(gradO->dataType()), *gradO, dataAxes);
    setCudnnTensorFromArray(built.x, cudnnDataType(input->dataType()), *input, dataAxes);
    if (built.hasDataGrad) setCudnnTensorFromArray(built.dx, cudnnDataType(gradI->dataType()), *gradI, dataAxes);

    std::vector<int> filterDims(static_cast<size_t>(spatial + 2));
    filterDims[0] = static_cast<int>(iC);
    filterDims[1] = static_cast<int>(oC);
    for (int i = 0; i < spatial; ++i) filterDims[2 + i] = static_cast<int>(region.kernel[i]);
    // Shared by both the gradI read of `weights` and the gradW write, exactly as
    // CudnnConvolutionBackwardArtifact::dw prioritizes gradW's dtype when a weight-gradient is
    // actually requested (this function's regular-conv analogue, directly above).
    const DataType filterType = built.hasWeightGrad ? gradW->dataType() : weights->dataType();
    built.w.set(cudnnDataType(filterType), format, spatial + 2, filterDims.data());

    std::vector<int> padA(spatial), strideA(spatial), dilationA(spatial);
    for (int i = 0; i < spatial; ++i) {
      padA[i] = static_cast<int>(region.padsBegin[i]);
      strideA[i] = static_cast<int>(region.strides[i]);
      dilationA[i] = static_cast<int>(region.dilations[i]);
    }
    built.conv.set(spatial, padA.data(), strideA.data(), dilationA.data(), CUDNN_CROSS_CORRELATION,
                   cudnnComputeType(gradO->dataType()));
    setCudnnConvMathType(built.conv);

    if (built.hasDataGrad) {
      built.fwdAlgo = cudnnConvForwardAlgo(*handle, built.dz, built.w, built.conv, built.dx);
      CHECK_CUDNN_FAILURE_MSG(
          STRINGIZE(cudnnGetConvolutionForwardWorkspaceSize),
          cudnnGetConvolutionForwardWorkspaceSize(*handle, built.dz, built.w, built.conv, built.dx, built.fwdAlgo,
                                                  &built.fwdWorkspaceSize));
    }
    if (built.hasWeightGrad) {
      built.filterAlgo = cudnnConvBackwardFilterAlgo(*handle, built.dz, built.x, built.conv, built.w);
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionBackwardFilterWorkspaceSize),
                              cudnnGetConvolutionBackwardFilterWorkspaceSize(
                                  *handle, built.dz, built.x, built.conv, built.w, built.filterAlgo,
                                  &built.filterWorkspaceSize));
    }
    return built;
  });

  VendorWorkspace wsFwd(context, artifact.fwdWorkspaceSize, "cuDNN deconv-forward workspace");
  void* wsFwdData = wsFwd.data();
  VendorWorkspace wsFilter(context, artifact.filterWorkspaceSize, "cuDNN deconv-filter workspace");
  void* wsFilterData = wsFilter.data();

  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      cudnnScalingFactor(gradO->dataType(), alpha32, alpha64);
  const void* beta =
      cudnnScalingFactor(gradO->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
  if (gradB != nullptr) {
    std::vector<int> bShape(static_cast<size_t>(spatial + 2), 1);
    bShape[1] = static_cast<int>(oC);
    CudnnTensor db;
    db.setEx(CUDNN_TENSOR_NCHW, cudnnDataType(gradB->dataType()), spatial + 2, bShape.data());
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardBias),
        cudnnConvolutionBackwardBias(*handle, alpha, artifact.dz, gradO->specialBuffer(), beta, db,
                                     gradB->specialBuffer()));
  }
  if (gradW != nullptr) {
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionBackwardFilter),
        cudnnConvolutionBackwardFilter(*handle, alpha, artifact.dz, gradO->specialBuffer(), artifact.x,
                                       input->specialBuffer(), artifact.conv, artifact.filterAlgo, wsFilterData,
                                       artifact.filterWorkspaceSize, beta, artifact.w, gradW->specialBuffer()));
  }
  if (gradI != nullptr) {
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnConvolutionForward),
        cudnnConvolutionForward(*handle, alpha, artifact.dz, gradO->specialBuffer(), artifact.w,
                                weights->specialBuffer(), artifact.conv, artifact.fwdAlgo, wsFwdData,
                                artifact.fwdWorkspaceSize, beta, artifact.dx, gradI->specialBuffer()));
  }
  NDArray::registerSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnOpTensorPrimitive: ELEMENTWISE_BINARY/1 ────────────────────────
// Serves add / subtract / multiply (two FULL operands) and biasadd (a FULL
// operand plus a per-channel BROADCAST operand), all through ONE
// cudnnOpTensor call built from decodeElementwiseBinaryRegion's own aligned
// shape/strides -- this primitive never re-derives a channel axis.

namespace {
// Builds a cuDNN tensor descriptor directly from the region's own aligned
// shape/strides (already in cuDNN's broadcast convention: a broadcast axis
// reads at extent 1), padded with leading unit dimensions to cuDNN's
// 4-dimension minimum, exactly as reduceTensorCUDNN pads below kMinDims.
void setAlignedTensor(CudnnTensor& desc, cudnnDataType_t dataType, const std::vector<LongType>& shape,
                     const std::vector<LongType>& strides) {
  constexpr int kMinDims = 4;
  const int rank = static_cast<int>(shape.size());
  const int nbDims = rank < kMinDims ? kMinDims : rank;
  const int pad = nbDims - rank;
  std::vector<int> dims(nbDims, 1), strideInts(nbDims, 1);
  for (int i = 0; i < rank; ++i) {
    dims[pad + i] = static_cast<int>(shape[i]);
    strideInts[pad + i] = static_cast<int>(strides[i]);
  }
  // Leading padded unit axes take the outermost real axis's own extent * stride as their stride
  // (packed, never aliasing an element) -- the same convention reduceTensorCUDNN's own padding uses.
  for (int i = pad - 1; i >= 0; --i) strideInts[i] = dims[i + 1] * strideInts[i + 1];
  desc.set(dataType, nbDims, dims.data(), strideInts.data());
}

std::string opTensorModeName(cudnnOpTensorOp_t op) {
  switch (op) {
    case CUDNN_OP_TENSOR_ADD:
      return "ADD";
    case CUDNN_OP_TENSOR_MUL:
      return "MUL";
    default:
      return "UNSUPPORTED";
  }
}

// The ELEMENTWISE_BINARY/1 region of `call`, decoded once per call through its DelegationCallState.
const kernelspec::ElementwiseBinaryRegion& opTensorRegion(const kernelspec::ResolvedProgramCall& call,
                                                          kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ElementwiseBinaryRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeElementwiseBinaryRegion(c); });
}
}  // namespace

std::string CudnnOpTensorPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                               const std::vector<NDArray*>& inputs,
                                               const std::vector<NDArray*>& outputs,
                                               kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1)
    return "cuDNN ELEMENTWISE_BINARY op_tensor needs exactly two data operands and one result";
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* c = outputs[0];
  if (c == nullptr) return "cuDNN op_tensor: no output";

  const std::string operands = cudnnOperandRejection("cuDNN op_tensor", {a, b, c}, CudnnFamily::OP_TENSOR, 1, 5);
  if (!operands.empty()) return operands;

  const kernelspec::ElementwiseBinaryRegion& region = opTensorRegion(call, state);
  if (!region.ok()) return region.reason;
  switch (region.op) {
    case kernelspec::ExprOp::ADD:
    case kernelspec::ExprOp::SUB:
    case kernelspec::ExprOp::MUL:
      return std::string();
    default:
      return "cuDNN op_tensor has no entry for this ELEMENTWISE_BINARY op";
  }
}

Status CudnnOpTensorPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                   const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  NDArray* a = inputs[0];
  NDArray* b = inputs[1];
  NDArray* c = outputs[0];
  const kernelspec::ElementwiseBinaryRegion& region = opTensorRegion(call, state);
  if (!region.ok()) throw std::runtime_error("cuDNN ELEMENTWISE_BINARY run: " + region.reason);

  auto* context = c->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(a->dataType());
  CudnnTensor aDesc, bDesc, cDesc;
  setAlignedTensor(aDesc, dataType, region.alignedShape0, region.alignedStrides0);
  setAlignedTensor(bDesc, dataType, region.alignedShape1, region.alignedStrides1);
  setCudnnTensorFromArray(cDesc, dataType, *c);

  // SUB: native's a - b == cudnnOpTensor's ADD(a, -b) (alpha2 = -1); negation is exact.
  const cudnnOpTensorOp_t opType = region.op == kernelspec::ExprOp::MUL ? CUDNN_OP_TENSOR_MUL : CUDNN_OP_TENSOR_ADD;
  const float alpha2Value = region.op == kernelspec::ExprOp::SUB ? -1.0f : 1.0f;

  OpTensorDesc opDesc;
  const cudnnDataType_t compType = cudnnComputeType(a->dataType());
  opDesc.set(opType, compType, CUDNN_PROPAGATE_NAN);

  const float alpha1_32 = 1.0f, alpha2_32 = alpha2Value, beta_32 = 0.0f;
  const double alpha1_64 = 1.0, alpha2_64 = alpha2Value, beta_64 = 0.0;
  const void* pAlpha1 = cudnnScalingFactor(a->dataType(), alpha1_32, alpha1_64);
  const void* pAlpha2 = cudnnScalingFactor(a->dataType(), alpha2_32, alpha2_64);
  const void* pBeta = cudnnScalingFactor(a->dataType(), beta_32, beta_64);

  NDArray::prepareSpecialUse({c}, {a, b});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnOpTensor),
                          cudnnOpTensor(*handle, opDesc, pAlpha1, aDesc, a->specialBuffer(), pAlpha2, bDesc,
                                        b->specialBuffer(), pBeta, cDesc, c->specialBuffer()));
  NDArray::registerSpecialUse({c}, {a, b});
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnReducePrimitive: REDUCE/1 ──────────────────────────────────────
// Mechanical restatement of reduce.cu's deleted CudnnReduceExecutor.
//
// cudnnReduceTensor's semantics, decided centrally by
// kernelspec::reduceMonoidLegality for every row cudnnReduceRows() registers:
//  - fold order: cuDNN reduces in its own (partial-sum tree) order, never
//    native's sequential one, so nativeFoldOrder is false. A floating SUM/PROD
//    (add, avg, mul, norm1, norm2) is LIBRARY_ORDER (ADR-0180) and admits only
//    under the reassociated-folds permission.
//  - NaN: reduceTensorCUDNN launches MAX/MIN/AMAX with CUDNN_NOT_PROPAGATE_NAN,
//    which skips a NaN element, while the rows pin the first-NaN-exact policy
//    native's reduce_max/min/norm_max follow (ADR-0182). The declared rule is
//    therefore SKIPS_TO_IDENTITY, and those rows decline for a floating
//    accumulator.
const kernelspec::LibraryReduceSemantics kCudnnReduceSemantics{kernelspec::LibraryNanRule::SKIPS_TO_IDENTITY,
                                                               kernelspec::LibraryTieRule::UNPROVEN,
                                                               /*nativeFoldOrder=*/false};

std::string CudnnReducePrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                             const std::vector<NDArray*>& inputs,
                                             const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    return "cuDNN REDUCE needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (z == nullptr) return "cuDNN reduce: no output";

  const auto* monoid = kernelspec::callAttribute(call, "monoid");
  if (monoid == nullptr || monoid->integers.size() != 1) return "the central reduce region has no monoid attribute";
  const auto* accumulator = kernelspec::callAttribute(call, "accumulator");
  if (accumulator == nullptr || accumulator->integers.size() != 1)
    return "the central reduce region has no accumulator attribute";
  const auto* nanPolicy = kernelspec::callAttribute(call, "nan_policy");
  const bool nanFirst = nanPolicy != nullptr && nanPolicy->text == kernelspec::kReduceNanFirstExactPolicy;
  const std::string legality =
      kernelspec::reduceMonoidLegality(static_cast<kernelspec::ReduceMonoid>(monoid->integers[0]),
                                       static_cast<DataType>(accumulator->integers[0]), kCudnnReduceSemantics, nanFirst);
  if (!legality.empty()) return "cuDNN reduce: " + legality;

  const std::string operands = reduceCudnnOperandRejection(x, z);
  if (!operands.empty()) return operands;

  const auto* reduce = kernelspec::callAttribute(call, "reduce");
  if (reduce == nullptr || reduce->integers.size() != 3) return "the central reduce region is incomplete";
  const bool identity = reduce->integers[1] != 0;
  if (identity) return "empty axes input keeps the native copy";

  const auto* axes = kernelspec::callAttribute(call, "axes");
  if (axes == nullptr) return "the central reduce region has no axes attribute";
  return "";
}

Status CudnnReducePrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                 const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const auto* reduce = kernelspec::callAttribute(call, "reduce");
  const auto* axes = kernelspec::callAttribute(call, "axes");
  if (reduce == nullptr || reduce->integers.size() != 3 || axes == nullptr)
    throw std::runtime_error("cuDNN REDUCE run: resolved call is missing its central reduce/axes region after admission");

  const bool keepDims = reduce->integers[0] != 0;
  const std::vector<LongType> dimensions(axes->integers.begin(), axes->integers.end());
  // ADR-0159: cudnnOps.cu's cudnnReduceRows() registers exactly one (monoid, finalize)
  // pair per entry -- PROD/IDENTITY for "reduce_tensor_mul", SUM/IDENTITY for "reduce_tensor_add",
  // SUM/DIVIDE_BY_COUNT for "reduce_tensor_avg" -- so the central "monoid"/"reduce_finalize"
  // attributes (RowDispatch.cpp's REDUCE/1 projection) determine the same op `call.entry` used to,
  // without re-deriving it from the entry string.
  const auto* monoid = kernelspec::callAttribute(call, "monoid");
  const auto* finalize = kernelspec::callAttribute(call, "reduce_finalize");
  if (monoid == nullptr || monoid->integers.size() != 1 || finalize == nullptr || finalize->integers.size() != 1)
    throw std::runtime_error("cuDNN REDUCE run: resolved call is missing its central monoid/reduce_finalize attributes");
  const auto reduceMonoid = static_cast<kernelspec::ReduceMonoid>(monoid->integers[0]);
  const auto finalizeShape = static_cast<kernelspec::ReduceFinalizeShape>(finalize->integers[0]);
  // reduce_premap (ADR-0159 Section 5 G16): reduce_tensor_norm1/norm2 are
  // SUM/IDENTITY and SUM/SQRT respectively -- norm1 shares monoid+finalize
  // with reduce_tensor_add's bare-map row, so only reduce_premap tells them
  // apart; read centrally rather than re-derived from `call.entry`.
  const auto* premapAttr = kernelspec::callAttribute(call, "reduce_premap");
  const auto premap = premapAttr != nullptr && premapAttr->integers.size() == 1
                           ? static_cast<kernelspec::ReducePreMap>(premapAttr->integers[0])
                           : kernelspec::ReducePreMap::NONE;
  cudnnReduceTensorOp_t op;
  if (reduceMonoid == kernelspec::ReduceMonoid::SUM && premap == kernelspec::ReducePreMap::ABS &&
      finalizeShape == kernelspec::ReduceFinalizeShape::IDENTITY) {
    op = CUDNN_REDUCE_TENSOR_NORM1;
  } else if (reduceMonoid == kernelspec::ReduceMonoid::SUM && premap == kernelspec::ReducePreMap::SQUARE &&
             finalizeShape == kernelspec::ReduceFinalizeShape::SQRT) {
    op = CUDNN_REDUCE_TENSOR_NORM2;
  } else if (reduceMonoid == kernelspec::ReduceMonoid::MAX && premap == kernelspec::ReducePreMap::ABS &&
             finalizeShape == kernelspec::ReduceFinalizeShape::IDENTITY) {
    // reduce_tensor_norm_max (ADR-0159 Section 5 G16): MAX monoid,
    // ABS premap -- reduce_norm_max.cpp's own reduceAlongDimension(reduce::NormMax, ...),
    // max of absolute values, exactly cuDNN's AMAX reduce op.
    op = CUDNN_REDUCE_TENSOR_AMAX;
  } else if (reduceMonoid == kernelspec::ReduceMonoid::MAX && premap == kernelspec::ReducePreMap::NONE &&
             finalizeShape == kernelspec::ReduceFinalizeShape::IDENTITY) {
    // reduce_tensor_max: bare MAX monoid, no premap -- reduce_max.cpp's own
    // reduceAlongDimension(reduce::Max, ...), plain max over the axis.
    op = CUDNN_REDUCE_TENSOR_MAX;
  } else if (reduceMonoid == kernelspec::ReduceMonoid::MIN && premap == kernelspec::ReducePreMap::NONE &&
             finalizeShape == kernelspec::ReduceFinalizeShape::IDENTITY) {
    // reduce_tensor_min: bare MIN monoid, no premap -- reduce_min.cpp's own
    // reduceAlongDimension(reduce::Min, ...), plain min over the axis.
    op = CUDNN_REDUCE_TENSOR_MIN;
  } else if (reduceMonoid == kernelspec::ReduceMonoid::PROD) {
    op = CUDNN_REDUCE_TENSOR_MUL;
  } else if (finalizeShape == kernelspec::ReduceFinalizeShape::DIVIDE_BY_COUNT) {
    op = CUDNN_REDUCE_TENSOR_AVG;
  } else {
    op = CUDNN_REDUCE_TENSOR_ADD;
  }
  reduceTensorCUDNN(x->getContext(), x, z, dimensions, op, keepDims);
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── CudnnIndexReducePrimitive: REDUCE/1 index-output (ARGMAX/ARGMIN) ────
// cudnnReduceTensor's `indices` parameter is a SEPARATE buffer from `C`
// (the reduced value): C must still be a real, dense scratch tensor of the
// input's own storage type and the reduced shape, even though nothing
// downstream ever reads it -- the index output `z` is bound to `indices`,
// never to `C`. Dims/strides construction here mirrors reduceTensorCUDNN's
// own general multi-axis loop, specialized to exactly one axis (capability()
// guarantees it), which is why it does not call that shared function.
//
// ADR-0159 G16: the position cuDNN keeps is a
// library FACT, stated once here and decided centrally by
// kernelspec::reduceMonoidLegality (ReduceContract.h), never re-argued in
// run(). Native IndexMax/IndexMin keep the LOWEST position on a tie and skip
// a NaN element (an all-NaN slice is position 0). cuDNN documents neither
// rule for CUDNN_REDUCE_TENSOR_FLATTENED_INDICES: cudnnReduceTensor reduces a
// slice in parallel and merges partial (value, index) pairs in an
// implementation-defined order, so a tie between elements held by different
// partials can return either position, and the index written for an all-NaN
// slice under CUDNN_NOT_PROPAGATE_NAN is unstated. Both rules are therefore
// UNPROVEN, and a device-resident operand cannot be scanned for NaN/ties on
// the host without a sync (the same reason CUDA vendors never take a
// value-dependent admission). The row stays registered -- the region, the
// output-index translation and the launch are complete -- and admits the
// moment a parity receipt proves FIRST / SKIPS_TO_IDENTITY for this library.
// That receipt is measured, not argued: cudnnFlattenedIndicesProbe (below)
// runs this launch on the shared crafted tie/NaN slices and the catalog
// report's LIBRARY_SEMANTICS lines compare it with this declaration;
// CudnnDerivedDelegationParityTest fails on PROMOTE (measured a rule this
// leaves UNPROVEN) or CONTRADICTED. A promotion must be scoped to the cuDNN
// versions it was measured on (CUDNN_VERSION), since the merge order is not
// a documented contract.
const kernelspec::LibraryReduceSemantics kCudnnIndexReduceSemantics{
    kernelspec::LibraryNanRule::UNPROVEN, kernelspec::LibraryTieRule::UNPROVEN};

std::string CudnnIndexReducePrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    return "cuDNN index REDUCE needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (z == nullptr) return "cuDNN index reduce: no output";

  const auto* monoid = kernelspec::callAttribute(call, "monoid");
  if (monoid == nullptr || monoid->integers.size() != 1) return "the central reduce region has no monoid attribute";
  const auto reduceMonoid = static_cast<kernelspec::ReduceMonoid>(monoid->integers[0]);
  if (reduceMonoid != kernelspec::ReduceMonoid::ARGMAX && reduceMonoid != kernelspec::ReduceMonoid::ARGMIN)
    return "cuDNN index reduce only implements the ARGMAX/ARGMIN monoids";
  const auto* accumulator = kernelspec::callAttribute(call, "accumulator");
  if (accumulator == nullptr || accumulator->integers.size() != 1)
    return "the central reduce region has no accumulator attribute";
  const std::string legality = kernelspec::reduceMonoidLegality(
      reduceMonoid, static_cast<DataType>(accumulator->integers[0]), kCudnnIndexReduceSemantics);
  if (!legality.empty()) return "cuDNN FLATTENED_INDICES: " + legality;

  const std::string valueRejection = cudnnOperandRejection("cuDNN index reduce (value)", {x}, CudnnFamily::INDEX_REDUCE);
  if (!valueRejection.empty()) return valueRejection;
  // The API output is the op's own declared index type; the core translates
  // it to and from cuDNN's 32-bit index buffer (cudnnOps.cu binds
  // kernelspec::denseAs(INT32) on the result), so run() only ever writes a
  // dense INT32 tensor.
  if (z->dataType() != INT32 && z->dataType() != INT64)
    return "cuDNN index reduce: the index output must be INT32 or INT64";
  if (x->lengthOf() > static_cast<LongType>(DataTypeUtils::max<int>()))
    return "cuDNN index reduce: a position must fit cuDNN's 32-bit index";

  const auto* reduce = kernelspec::callAttribute(call, "reduce");
  if (reduce == nullptr || reduce->integers.size() != 3) return "the central reduce region is incomplete";
  if (reduce->integers[1] != 0) return "empty axes input keeps the native copy";

  const auto* axes = kernelspec::callAttribute(call, "axes");
  // Scoped to exactly one reduced axis: cuDNN's flattened index over more
  // than one axis is a distinct semantic question from native's per-axis
  // index, not attempted by this entry (see the class's own doc comment).
  if (axes == nullptr || axes->integers.size() != 1) return "cuDNN index reduce only implements a single reduced axis";
  return "";
}

namespace {

// The one cudnnReduceTensor FLATTENED_INDICES launch: shared by run() (after
// central admission) and by cudnnFlattenedIndicesProbe below (which measures
// the library's tie/NaN behaviour and so must run the SAME launch, not a copy).
void launchFlattenedIndexReduce(NDArray* x, NDArray* z, LongType axis, kernelspec::ReduceMonoid reduceMonoid) {
  const cudnnReduceTensorOp_t op =
      reduceMonoid == kernelspec::ReduceMonoid::ARGMAX ? CUDNN_REDUCE_TENSOR_MAX : CUDNN_REDUCE_TENSOR_MIN;

  auto context = x->getContext();
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = vendorOpStream(context);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const cudnnDataType_t dataType = cudnnDataType(x->dataType());
  const int rank = x->rankOf();
  constexpr int kMaxDims = 8;
  constexpr int kMinDims = 4;
  if (rank < 1 || rank > kMaxDims) throw std::runtime_error("cuDNN index reduce: input rank must be in [1, 8]");
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) throw std::runtime_error("cuDNN index reduce: reduction axis out of range");

  // The bound denseAs(INT32) adapter (cudnnOps.cu) is the one place the op's
  // declared index type meets cuDNN's: cuDNN writes only 32-bit indices.
  const LongType extent = x->sizeAt(static_cast<int>(axis));
  if (z->dataType() != INT32 || extent <= 0 || z->lengthOf() != x->lengthOf() / extent)
    throw std::runtime_error("cuDNN index reduce: the core did not present a dense INT32 index result");

  const int nbDims = rank < kMinDims ? kMinDims : rank;
  const int pad = nbDims - rank;
  int xDims[kMaxDims], xStrides[kMaxDims], yDims[kMaxDims], yStrides[kMaxDims];
  // C (the reduced VALUE, the scratch below) is a dense C-order tensor over
  // yDims; cuDNN writes one index per element of C in that same element
  // order, which is exactly the dense INT32 result's own C order (keepDims
  // or not -- a unit axis changes no element position).
  for (int i = nbDims - 1; i >= 0; --i) {
    const int innerX = i == nbDims - 1 ? 1 : xDims[i + 1] * xStrides[i + 1];
    const int innerY = i == nbDims - 1 ? 1 : yDims[i + 1] * yStrides[i + 1];
    const int a = i - pad;
    if (a < 0) {
      xDims[i] = 1;
      xStrides[i] = innerX;
      yDims[i] = 1;
      yStrides[i] = innerY;
      continue;
    }
    xDims[i] = static_cast<int>(x->sizeAt(a));
    xStrides[i] = xDims[i] == 1 ? innerX : static_cast<int>(x->strideAt(a));
    yDims[i] = a == static_cast<int>(axis) ? 1 : xDims[i];
    yStrides[i] = innerY;
  }

  CudnnTensor xDesc;
  xDesc.set(dataType, nbDims, xDims, xStrides);
  CudnnTensor yDesc;
  yDesc.set(dataType, nbDims, yDims, yStrides);

  ReduceTensorDesc reduceDesc;
  const cudnnDataType_t compType = cudnnComputeType(x->dataType());
  // CUDNN_NOT_PROPAGATE_NAN: the closer match to native's skip-NaN-to-identity
  // rule; whether it IS native's rule is kCudnnIndexReduceSemantics' fact,
  // decided in capability(), never here.
  const cudnnNanPropagation_t nanOpt = CUDNN_NOT_PROPAGATE_NAN;
  const cudnnReduceTensorIndices_t indices = CUDNN_REDUCE_TENSOR_FLATTENED_INDICES;
  reduceDesc.set(op, compType, nanOpt, indices, CUDNN_32BIT_INDICES);

  size_t indicesSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetReductionIndicesSize),
                          cudnnGetReductionIndicesSize(*handle, reduceDesc, xDesc, yDesc, &indicesSize));
  if (indicesSize > static_cast<size_t>(z->lengthOf()) * sizeof(int32_t))
    throw std::runtime_error("cuDNN index reduce: cuDNN asks for more index bytes than the INT32 result holds");
  size_t wsSize = 0;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetReductionWorkspaceSize),
                          cudnnGetReductionWorkspaceSize(*handle, reduceDesc, xDesc, yDesc, &wsSize));
  VendorWorkspace ws(context, wsSize, "cuDNN index-reduce workspace");
  void* wsData = ws.data();

  // The reduced VALUE cudnnReduceTensor still writes to `C` even though
  // ARGMAX/ARGMIN only declares the index as its output -- a real, dense
  // scratch tensor of the input's own type and the reduced (yDims) shape.
  std::vector<LongType> scratchShape(static_cast<size_t>(nbDims));
  for (int i = 0; i < nbDims; ++i) scratchShape[static_cast<size_t>(i)] = yDims[i];
  NDArray scratch('c', scratchShape, x->dataType(), context);

  const float alpha32 = 1.0f, beta32 = 0.0f;
  const double alpha64 = 1.0, beta64 = 0.0;
  const void* pAlpha = cudnnScalingFactor(x->dataType(), alpha32, alpha64);
  const void* pBeta = cudnnScalingFactor(x->dataType(), beta32, beta64);

  NDArray::prepareSpecialUse({z, &scratch}, {x});
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnReduceTensor),
      cudnnReduceTensor(*handle, reduceDesc, z->specialBuffer(), indicesSize, wsData, wsSize, pAlpha, xDesc,
                        x->specialBuffer(), pBeta, yDesc, scratch.specialBuffer()));
  NDArray::registerSpecialUse({z, &scratch}, {x});
}

template <typename T>
NDArray* probeMatrix(const kernelspec::IndexReduceProbeBatch& batch, LaunchContext* context) {
  std::vector<T> host;
  host.reserve(batch.slices.size() * static_cast<size_t>(batch.length));
  for (const auto& slice : batch.slices)
    for (double v : slice.values) host.push_back(static_cast<T>(v));
  return NDArrayFactory::create<T>('c', {static_cast<LongType>(batch.slices.size()), batch.length}, host, context);
}

// The probe matrix for one CudnnFamily::INDEX_REDUCE storage type; a type the family adds needs its case here.
NDArray* probeMatrixOf(DataType storage, const kernelspec::IndexReduceProbeBatch& batch, LaunchContext* context) {
  switch (storage) {
    case FLOAT32:
      return probeMatrix<float>(batch, context);
    case DOUBLE:
      return probeMatrix<double>(batch, context);
    default:
      THROW_EXCEPTION("cuDNN FLATTENED_INDICES probe: no probe matrix for this INDEX_REDUCE storage type");
      return nullptr;
  }
}

// ADR-0159 G16: measures what FLATTENED_INDICES actually returns on the shared
// crafted tie/NaN slices (kernelspec::indexReduceProbeBatches), on this device
// with this cuDNN, repeated so a run-to-run difference is caught. The verdict
// against kCudnnIndexReduceSemantics is the core's (LibrarySemanticsProbe.cpp);
// CudnnDerivedDelegationParityTest fails on PROMOTE / CONTRADICTED. This runs
// only when the KernelSpec catalog report is formatted, never on an op path.
std::vector<kernelspec::LibrarySemanticsMeasurement> cudnnFlattenedIndicesProbe() {
  constexpr int kRepeats = 4;
  LaunchContext* context = LaunchContext::defaultContext();
  std::vector<kernelspec::LibrarySemanticsMeasurement> measurements;
  for (kernelspec::ReduceMonoid monoid : {kernelspec::ReduceMonoid::ARGMAX, kernelspec::ReduceMonoid::ARGMIN}) {
    const std::vector<kernelspec::IndexReduceProbeBatch> batches = kernelspec::indexReduceProbeBatches(monoid);
    for (DataType storage : cudnnFamilyStorage(CudnnFamily::INDEX_REDUCE)) {
      std::vector<std::vector<int64_t>> observed;
      for (int repeat = 0; repeat < kRepeats; ++repeat) {
        for (const auto& batch : batches) {
          NDArray* x = probeMatrixOf(storage, batch, context);
          std::vector<LongType> zShape = {static_cast<LongType>(batch.slices.size())};
          NDArray z('c', zShape, INT32, context);
          try {
            launchFlattenedIndexReduce(x, &z, 1, monoid);
          } catch (...) {
            delete x;
            throw;
          }
          delete x;
          std::vector<int64_t> positions(batch.slices.size());
          for (size_t s = 0; s < positions.size(); ++s) positions[s] = z.e<int>(static_cast<LongType>(s));
          observed.push_back(std::move(positions));
        }
      }
      kernelspec::LibrarySemanticsMeasurement m;
      m.library = "cudnn";
      m.primitive = "FLATTENED_INDICES";
      m.version = std::to_string(static_cast<unsigned long long>(cudnnGetVersion()));
      m.monoid = monoid;
      m.storage = storage;
      m.declared = kCudnnIndexReduceSemantics;
      kernelspec::classifyIndexReduceProbe(monoid, batches, observed, m);
      measurements.push_back(std::move(m));
    }
  }
  return measurements;
}

}  // namespace

Status CudnnIndexReducePrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                      const std::vector<NDArray*>& outputs) {
  const auto* reduce = kernelspec::callAttribute(call, "reduce");
  const auto* axes = kernelspec::callAttribute(call, "axes");
  const auto* monoid = kernelspec::callAttribute(call, "monoid");
  if (reduce == nullptr || reduce->integers.size() != 3 || axes == nullptr || axes->integers.size() != 1 ||
      monoid == nullptr || monoid->integers.size() != 1)
    throw std::runtime_error(
        "cuDNN index REDUCE run: resolved call is missing its central reduce/axes/monoid region after admission");
  launchFlattenedIndexReduce(inputs[0], outputs[0], axes->integers[0],
                             static_cast<kernelspec::ReduceMonoid>(monoid->integers[0]));
  return Status::OK;
}

// Registered from this translation unit's static initializer.
[[maybe_unused]] const bool cudnnFlattenedIndicesProbeRegistered =
    kernelspec::registerLibrarySemanticsProbe("cudnn", &cudnnFlattenedIndicesProbe);

//////////////////////////////////////////////////////////////////////////
// ── CudnnMatmulPrimitive: CONTRACT/1 via the cuDNN backend graph API ────
// cudnn_graph.h's cudnnBackendCreateDescriptor family -- the legacy API every other primitive in this
// file uses (cudnn_ops.h) has no GEMM entry point, so this is the one primitive in this file built on
// the newer descriptor graph instead. See cudnnPrimitives.h for the row/cache contract.

bool cudnnMatmulComputesHalf() {
  return hasCapability(cudnn::CudnnVersionProvider::getInfo().capabilities, HelperCapability::FLOAT16_COMPUTE);
}

bool cudnnDeviceComputesBfloat16(int deviceId) {
  cudaDeviceProp props;
  const cudaError_t status = cudaGetDeviceProperties(&props, deviceId);
  if (status != cudaSuccess) {
    // Device-capability detection, same class of one-time admission-time query as the
    // Triton/NVRTC/PTX lanes' device profile helpers; not reached from a launch path.
    DebugHelper::clearExpectedCudaError(status,
        "cudnnPrimitives.cu: cudnnDeviceComputesBfloat16 cudaGetDeviceProperties failed");
    return false;
  }
  // The ONE sm -> capability derivation the Triton and NVRTC/PTX GPU-JIT lanes already share
  // (DeviceProfile.h); a host-side property query (no stream or device synchronization), the same
  // query JitGraphBackendCommon.cu's jitDeviceProfile makes for the same reason.
  kernelspec::DeviceProfile profile;
  kernelspec::applyCudaSmCapabilities(props.major, props.minor, profile);
  return profile.bf16;
}

namespace {

constexpr int64_t kMatmulUidA = 0;
constexpr int64_t kMatmulUidB = 1;
constexpr int64_t kMatmulUidC = 2;

// CudnnBackendDescriptor, setBackendTensorDescriptor(NoThrow), and finalizeSingleOpExecutionPlan
// (NoThrow) are shared with CudnnPoolingPrimitive (RESAMPLE, this file's POOL/1 section above) --
// defined once there since it is the earlier section in this translation unit; declared once (not
// duplicated) is the contract the F4 porting task asked for.

// Fills dims/strides left-padded to at least 3 and to broadcastShape's own rank, the same way
// reduceTensorCUDNN (above) pads a legacy cuDNN Nd descriptor: innermost real axis first, each
// synthetic or genuinely-size-1 outer entry's stride composed from the one inside it, so the padded
// tensor is still a correct, contiguous-in-the-padded-axes description of the SAME array -- never a
// reshape or copy -- UNLESS a batch axis (every axis before the trailing M/K or K/N pair) also
// broadcasts against a LARGER extent on broadcastShape (the call's own output, which never broadcasts
// against itself: its every batch axis already equals its own), in which case the dim is inflated to
// that extent with a zero stride instead. That is the one broadcast encoding an ordinary
// CUDNN_BACKEND_TENSOR_DESCRIPTOR has: cudnn_graph.h names no "broadcast" attribute anywhere, and
// CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT -- the attribute that once named
// irregular per-tensor batch striding -- is CUDNN_DEPRECATED_ENUM precisely because an ordinary
// descriptor's own CUDNN_ATTR_TENSOR_STRIDES already expresses it. A rank-mismatched batch prefix
// (this array has no axis at all at a given batch position) is handled the same way a plain 2D
// operand's implicit batch of one already was: left-padded with a synthetic size-1 axis, which then
// broadcasts like any other size-1 batch axis. transposedLastTwo(0)/(1) already folded any transpose
// into the shape/strides this reads, so there is no separate transpose flag to apply here.
// CudnnMatmulPrimitive::capability() is the only gate that admits a batch axis that neither matches
// nor broadcasts; run() never reaches one.
void backendTensorDimsStrides(NDArray* array, NDArray* broadcastShape, std::vector<int64_t>& dims,
                              std::vector<int64_t>& strides) {
  const int nbDims = std::max({3, array->rankOf(), broadcastShape->rankOf()});
  const int pad = nbDims - array->rankOf();
  const int zPad = nbDims - broadcastShape->rankOf();
  dims.assign(static_cast<size_t>(nbDims), 1);
  strides.assign(static_cast<size_t>(nbDims), 1);
  for (int i = nbDims - 1; i >= 0; --i) {
    const int64_t inner = i == nbDims - 1 ? 1 : dims[i + 1] * strides[i + 1];
    const int axis = i - pad;
    const int64_t size = axis < 0 ? 1 : static_cast<int64_t>(array->sizeAt(axis));
    const int broadcastAxis = i - zPad;
    const int64_t broadcastSize = broadcastAxis < 0 ? 1 : static_cast<int64_t>(broadcastShape->sizeAt(broadcastAxis));
    if (i < nbDims - 2 && size == 1 && broadcastSize > 1) {
      dims[i] = broadcastSize;
      strides[i] = 0;
    } else {
      dims[i] = size;
      strides[i] = (axis < 0 || size == 1) ? inner : static_cast<int64_t>(array->strideAt(axis));
    }
  }
}

}  // namespace

// Built once per call fingerprint, reused on every subsequent run: the finalized TENSOR/MATMUL/
// OPERATION_MATMUL/OPERATIONGRAPH descriptors and the chosen engine config's finalized
// EXECUTION_PLAN, plus its reported workspace SIZE (never a buffer address -- the workspace buffer
// itself is allocated fresh every run() call through VendorWorkspace, mirroring
// CudnnConvolutionArtifact's own contract above). Every member is a CudnnBackendDescriptor
// (move-only, destructor calls cudnnBackendDestroyDescriptor), so this struct's own
// compiler-generated move constructor and destructor already do the right thing with no code here.
struct CudnnMatmulArtifact {
  CudnnBackendDescriptor aDesc, bDesc, cDesc, matmulDesc, matmulOp, opGraph, plan;
  size_t workspaceSize = 0;
};

std::string CudnnMatmulPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                             const std::vector<NDArray*>& inputs,
                                             const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 2 || outputs.size() != 1) return "cuDNN matmul needs two operands and one result";
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* z = outputs[0];
  if (z == nullptr) return "cuDNN matmul: no output";
  if (x->isEmpty() || y->isEmpty()) return "cuDNN matmul operand is empty";
  // The backend graph API models A/B/C as [...batch, M, K] / [...batch, K, N] / [...batch, M, N]: at
  // least the two matrix dims, with every batch axis (every axis before the trailing pair) either
  // matched exactly across all three or broadcast -- one side's real size 1 against the other's
  // larger extent, rank-mismatched prefixes left-padded with an implicit 1, numpy/matmul-style.
  // backendTensorDimsStrides (below) encodes a broadcast batch axis as a zero-stride tensor-
  // descriptor axis, the one broadcast encoding an ordinary CUDNN_BACKEND_TENSOR_DESCRIPTOR has (see
  // its own comment). transposedLastTwo(0)/(1) (the operand bindings cudnnMatmulRows() registers
  // with) already folded any transpose into these shapes/strides before capability()/run() ever see
  // them.
  if (x->rankOf() < 2 || y->rankOf() < 2) return "cuDNN matmul needs operand rank >= 2";
  const int xBatch = x->rankOf() - 2, yBatch = y->rankOf() - 2, zBatch = z->rankOf() - 2;
  if (zBatch != std::max(xBatch, yBatch))
    return "cuDNN matmul: result batch rank does not match the broadcast of its operands";
  for (int i = 0; i < zBatch; i++) {
    const int xAxis = i - (zBatch - xBatch), yAxis = i - (zBatch - yBatch);
    const LongType xSize = xAxis < 0 ? 1 : x->sizeAt(xAxis);
    const LongType ySize = yAxis < 0 ? 1 : y->sizeAt(yAxis);
    if (xSize != ySize && xSize != 1 && ySize != 1)
      return "cuDNN matmul: batch dims neither match nor broadcast (one operand's size must be 1)";
    const LongType broadcast = xSize == 1 ? ySize : xSize;
    if (z->sizeAt(i) != broadcast)
      return "cuDNN matmul: result batch dim does not match the broadcast of its operands";
  }
  const DataType left = x->dataType(), right = y->dataType(), result = z->dataType();
  if (left != right || left != result) return "cuDNN matmul: operands and result must share one storage dtype";
  if (!cudnnFamilyStores(CudnnFamily::MATMUL, left))
    return "cuDNN matmul has no " + DataTypeUtils::asString(left) + " CONTRACT/1 row";
  if (left == HALF && !cudnnMatmulComputesHalf()) return "cuDNN matmul: this build/runtime does not compute HALF";
  if (left == BFLOAT16 && !cudnnDeviceComputesBfloat16(x->getContext()->getDeviceID()))
    return "cuDNN matmul: this device does not compute BFLOAT16 (needs sm_80+/Ampere)";
  return cudnnOperandRejection("cuDNN matmul", {x, y, z}, CudnnFamily::MATMUL, 2, CUDNN_DIM_MAX);
}

Status CudnnMatmulPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                 const std::vector<NDArray*>& outputs) {
  NDArray* x = inputs[0];
  NDArray* y = inputs[1];
  NDArray* z = outputs[0];
  auto handle = reinterpret_cast<cudnnHandle_t*>(x->getContext()->getCuDnnHandle());
  auto stream = vendorOpStream(x->getContext());
  CHECK_CUDNN_FAILURE(cudnnSetStream(*handle, stream));

  CudnnMatmulArtifact& artifact = _cache.getOrBuild(call, [&]() {
    CudnnMatmulArtifact built;
    const cudnnDataType_t ioType = cudnnDataType(x->dataType());
    // The compute type the row resolved: cudnnMatmulRows() (cudnnOps.cu) registers each storage with
    // kernelspec::matmulGemmAccumulator, the accumulator native's GEMM uses, and the CONTRACT/1 mapping
    // constrains the call to it (compute_type).
    const cudnnDataType_t computeType = cudnnDataType(static_cast<DataType>(kernelspec::callInts(call, "compute_type").at(0)));

    std::vector<int64_t> aDims, aStrides, bDims, bStrides, cDims, cStrides;
    backendTensorDimsStrides(x, z, aDims, aStrides);
    backendTensorDimsStrides(y, z, bDims, bStrides);
    backendTensorDimsStrides(z, z, cDims, cStrides);
    setBackendTensorDescriptor(built.aDesc, kMatmulUidA, ioType, aDims, aStrides);
    setBackendTensorDescriptor(built.bDesc, kMatmulUidB, ioType, bDims, bStrides);
    setBackendTensorDescriptor(built.cDesc, kMatmulUidC, ioType, cDims, cStrides);

    built.matmulDesc.create(CUDNN_BACKEND_MATMUL_DESCRIPTOR);
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(built.matmulDesc, CUDNN_ATTR_MATMUL_COMP_TYPE,
                                                     CUDNN_TYPE_DATA_TYPE, 1, &computeType));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(built.matmulDesc));

    built.matmulOp.create(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR);
    cudnnBackendDescriptor_t aHandle = built.aDesc, bHandle = built.bDesc, cHandle = built.cDesc,
                            mmHandle = built.matmulDesc;
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(built.matmulOp, CUDNN_ATTR_OPERATION_MATMUL_ADESC,
                                                     CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &aHandle));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(built.matmulOp, CUDNN_ATTR_OPERATION_MATMUL_BDESC,
                                                     CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &bHandle));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(built.matmulOp, CUDNN_ATTR_OPERATION_MATMUL_CDESC,
                                                     CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cHandle));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendSetAttribute),
                            cudnnBackendSetAttribute(built.matmulOp, CUDNN_ATTR_OPERATION_MATMUL_DESC,
                                                     CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &mmHandle));
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(built.matmulOp));

    // Shared with CudnnPoolingPrimitive's RESAMPLE build (this file's POOL/1 section above): builds
    // the one-op OPERATIONGRAPH, queries engine heuristics, and tries each ranked candidate in order
    // until one finalizes an EXECUTION_PLAN -- see finalizeSingleOpExecutionPlan's own doc comment
    // for the cudnn_frontend-documented EngineHeur consumption pattern this implements.
    cudnnBackendDescriptor_t opHandle = built.matmulOp;
    finalizeSingleOpExecutionPlan(handle, opHandle, built.opGraph, built.plan, built.workspaceSize);
    return built;
  });

  VendorWorkspace ws(x->getContext(), artifact.workspaceSize, "cuDNN matmul workspace");
  void* wsData = ws.data();

  CudnnBackendDescriptor variantPack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
  int64_t uids[3] = {kMatmulUidA, kMatmulUidB, kMatmulUidC};
  void* pointers[3] = {x->specialBuffer(), y->specialBuffer(), z->specialBuffer()};
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBackendSetAttribute),
      cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, uids));
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBackendSetAttribute),
      cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, pointers));
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnBackendSetAttribute),
      cudnnBackendSetAttribute(variantPack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &wsData));
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendFinalize), cudnnBackendFinalize(variantPack));

  NDArray::prepareSpecialUse({z}, {x, y});
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnBackendExecute), cudnnBackendExecute(*handle, artifact.plan, variantPack));
  NDArray::registerSpecialUse({z}, {x, y});
  return Status::OK;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
