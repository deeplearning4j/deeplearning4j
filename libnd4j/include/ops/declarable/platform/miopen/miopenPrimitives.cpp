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
// ADR-0159 Section 3a: MIOpen composed-backend primitives. See
// miopenPrimitives.h for the design note. The body below is a mechanical
// restatement of the deleted activationsDerived.cpp's MiopenElementwiseExecutor
// (DelegationMappedExecutor -> kernelspec::VendorPrimitive); no numerics or
// admission changed.
//

#include "miopenPrimitives.h"

#if defined(HAVE_MIOPEN)

#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/kernelspec/BatchnormAffineTerms.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <array/NDArrayFactory.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/LibrarySemanticsProbe.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/RecurrentActivationIds.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/VendorActivationMap.h>
#include <ops/declarable/helpers/clamp_vendor_fixup.h>
#include <ops/declarable/helpers/lrn.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "miopenUtils.h"

namespace sd {
namespace ops {
namespace platforms {

using kernelspec::EpilogueActivation;
using kernelspec::EpilogueDescriptor;

// ADR-0159 B6 item 4: RELU/SIGMOID/TANH/CLAMP each reach MIOpen through the one uniform
// miopen_bridge::activationForward(deviceId, stream, tensor, src, dst, mode, param0, param1, param2)
// call, with param2 always the literal 0.0 the deleted switch hardcoded on every arm (not modeled
// since it never varies). kMiopenActivationTable (miopenUtils.h) is the one translation table.

namespace {
// The offered ELEMENTWISE/1 activation of `call`, decoded once per call through its DelegationCallState.
const kernelspec::OfferedActivationRegion& offeredActivationRegion(const kernelspec::ResolvedProgramCall& call,
                                                                   kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::OfferedActivationRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeOfferedActivationRegion(c); });
}
}  // namespace

std::string MiopenActivationPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs,
                                                   kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 1 || outputs.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    return "MIOpen ELEMENTWISE needs exactly one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];

  // ADR-0159: central kernelspec::decodeOfferedActivation, not this file's own copy --
  // the local copy omitted "clamp_bound_inputs" (a value-baked CLAMP bound, clipbyvalue's
  // dynamic min/max tensors), so a value-baked clamp through MIOpen saw clampLow/clampHigh's
  // default 0.0/0.0 instead of being resolved (or declined) by resolveValueBakedClamp.
  const kernelspec::OfferedActivationRegion& region = offeredActivationRegion(call, state);
  if (!region.ok()) return region.reason;
  const EpilogueDescriptor& offered = region.offered;

  // Mechanical restatement of activationOperandsUsable (the deleted
  // activations.cpp): one dtype in MiopenFamily::ACTIVATION, same
  // shape/order, both operands packed, length within the int descriptor.
  const bool layout = x->isSameShape(z) && x->ordering() == z->ordering() && isPackedLegacyShape(x->shapeInfo()) &&
                      isPackedLegacyShape(z->shapeInfo());
  if (!layout) return "MIOpen ELEMENTWISE needs same shape/order, packed operands";
  const std::string operands =
      miopenOperandRejection("MIOPEN ELEMENTWISE", {x, z}, MiopenFamily::ACTIVATION);
  if (!operands.empty()) return operands;
  if (x->lengthOf() > static_cast<LongType>(INT_MAX)) return "MIOpen ELEMENTWISE: length exceeds the int descriptor";

  // miopenActivationCLIPPEDRELU's lower bound is hardwired at 0; a CLAMP whose classifier-reported
  // lower bound is not exactly 0 (e.g. hardtanh, clip_by_value with a nonzero floor) cannot be
  // expressed, so this check stays outside the table (it is an admission decision, not an
  // enum/parameter translation). SIGMOID/TANH's approximate-transcendental flag is a report fact.
  if (offered.activation == EpilogueActivation::CLAMP && offered.clampLow != 0.0)
    return "MIOpen CLIPPEDRELU requires a zero lower bound";
  if (kernelspec::vendorActivationRowOf(kMiopenActivationTable, kMiopenActivationTableCount, offered.activation) !=
      nullptr)
    return std::string();
  return std::string("MIOpen ELEMENTWISE has no entry for ") + kernelspec::epilogueActivationName(offered.activation);
}

Status MiopenActivationPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                      const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                                      kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const kernelspec::OfferedActivationRegion& region = offeredActivationRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen ELEMENTWISE run: " + region.reason);
  const EpilogueDescriptor& offered = region.offered;

  const auto tensor = miopenTensor4D(x->dataType(), 1, static_cast<int>(x->lengthOf()), 1, 1);
  LaunchContext* context = x->getContext();

  const MiopenActivationRow* row =
      kernelspec::vendorActivationRowOf(kMiopenActivationTable, kMiopenActivationTableCount, offered.activation);
  if (row == nullptr) throw std::runtime_error("MIOpen ELEMENTWISE run: unexpected activation reached after admission");
  double param0, param1;
  kernelspec::vendorActivationParams(*row, offered, param0, param1);

  auto forward = [&](NDArray* result) {
    NDArray::prepareSpecialUse({result}, {x});
    checkMIOpenBridge(miopen_bridge::activationForward(context->getDeviceID(),
                                                        miopenBridgeStream(vendorOpStream(context)), tensor,
                                                        x->specialBuffer(), result->specialBuffer(), row->code,
                                                        param0, param1, 0.0),
                      "activationForward");
    NDArray::registerSpecialUse({result}, {x});
  };
  if (offered.activation == EpilogueActivation::CLAMP) {
    // CLIPPEDRELU picks its own signed zero, flushes subnormals and has its own NaN rule; native's
    // clamp (compare words, clampNan) recomputes those cells (clamp_vendor_fixup.h).
    helpers::clampThroughVendor(context, x, z, offered, forward);
    return Status::OK;
  }
  forward(z);
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── MiopenActivationGradientPrimitive: ELEMENTWISE_BINARY/1 (ACTIVATION_GRADIENT) ──
// API inputs (x, gradO) -> gradI. The cuDNN-parity counterpart of CudnnActivationGradientPrimitive.

namespace {
// The activation-gradient region this call decodes to, decoded once per call through `state`
// (capability() and run() both read it).
const kernelspec::ElementwiseBinaryRegion& activationGradientRegion(const kernelspec::ResolvedProgramCall& call,
                                                                    kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::ElementwiseBinaryRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeActivationGradientRegion(c); });
}
}  // namespace

std::string MiopenActivationGradientPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                           const std::vector<NDArray*>& inputs,
                                                           const std::vector<NDArray*>& outputs,
                                                           kernelspec::DelegationCallState& state) const {
  if (inputs.size() != 2 || outputs.size() != 1)
    return "MIOpen activation_gradient needs exactly (x, gradO) and one result";
  NDArray* x = inputs[0];
  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  if (gradI == nullptr) return "MIOpen activation_gradient: no output";
  // One flat Tensor4D describes all three: same shape and order, packed (the same layout rule as
  // the forward MiopenActivationPrimitive).
  const bool layout = x->isSameShape(gradO) && x->isSameShape(gradI) && x->ordering() == gradO->ordering() &&
                      x->ordering() == gradI->ordering() && isPackedLegacyShape(x->shapeInfo()) &&
                      isPackedLegacyShape(gradO->shapeInfo()) && isPackedLegacyShape(gradI->shapeInfo());
  if (!layout) return "MIOpen activation_gradient needs same shape/order, packed operands";
  const std::string operands =
      miopenOperandRejection("MIOPEN ACTIVATION_GRADIENT", {x, gradO, gradI}, MiopenFamily::ACTIVATION_GRADIENT);
  if (!operands.empty()) return operands;
  if (x->lengthOf() > static_cast<LongType>(INT_MAX))
    return "MIOpen activation_gradient: length exceeds the int descriptor";

  const kernelspec::ElementwiseBinaryRegion& region = activationGradientRegion(call, state);
  if (!region.ok()) return region.reason;
  switch (region.activation) {
    case EpilogueActivation::ELU:
    case EpilogueActivation::RELU:
    case EpilogueActivation::SIGMOID:
    case EpilogueActivation::TANH:
      return std::string();
    case EpilogueActivation::CLAMP:
      // miopenActivationCLIPPEDRELU's lower bound is hardwired at 0 (the vendor lacks a nonzero floor).
      if (region.clampLow != 0.0) return "MIOpen CLIPPEDRELU gradient requires a zero lower bound";
      return std::string();
    default:
      return std::string("MIOpen activation_gradient has no entry for ") +
             kernelspec::epilogueActivationName(region.activation);
  }
}

Status MiopenActivationGradientPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                              const std::vector<NDArray*>& inputs,
                                              const std::vector<NDArray*>& outputs,
                                              kernelspec::DelegationCallState& state) {
  NDArray* x = inputs[0];
  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  const kernelspec::ElementwiseBinaryRegion& region = activationGradientRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen activation_gradient run: " + region.reason);
  // The same (mode, alpha, beta) translation as the forward kMiopenActivationTable: TANH is
  // beta * tanh(alpha * x) with both 1, CLIPPED_RELU's ceiling is alpha, ELU's alpha is the op's own.
  miopen_bridge::ActivationMode mode;
  double alpha = 0.0, beta = 0.0;
  switch (region.activation) {
    case EpilogueActivation::ELU:
      mode = miopen_bridge::ActivationMode::ELU;
      alpha = region.activationAlpha;
      break;
    case EpilogueActivation::RELU:
      mode = miopen_bridge::ActivationMode::RELU;
      break;
    case EpilogueActivation::SIGMOID:
      mode = miopen_bridge::ActivationMode::LOGISTIC;
      break;
    case EpilogueActivation::TANH:
      mode = miopen_bridge::ActivationMode::TANH;
      alpha = 1.0;
      beta = 1.0;
      break;
    case EpilogueActivation::CLAMP:
      mode = miopen_bridge::ActivationMode::CLIPPED_RELU;
      alpha = region.clampHigh;
      break;
    default:
      throw std::runtime_error("MIOpen activation_gradient run: unexpected activation reached after admission");
  }

  const auto tensor = miopenTensor4D(x->dataType(), 1, static_cast<int>(x->lengthOf()), 1, 1);
  LaunchContext* context = x->getContext();
  const bool graphCaptureActive = vendorCaptureActive(context);
  // The vendor runs on every element; native's gradient replaces every cell it is not exact on by construction
  // (clamp_vendor_fixup.h's activationGradientVendorFixup), so the result is native's.
  helpers::activationGradientThroughVendor(context, x, gradO, gradI, region, [&](NDArray* result) {
    NDArray::prepareSpecialUse({result}, {x, gradO});
    checkMIOpenBridge(miopen_bridge::activationBackward(context->getDeviceID(),
                                                        miopenBridgeStream(vendorOpStream(context)), tensor,
                                                        x->specialBuffer(), gradO->specialBuffer(),
                                                        result->specialBuffer(), mode, alpha, beta, 0.0,
                                                        graphCaptureActive),
                      "activationBackward");
    NDArray::registerSpecialUse({result}, {x, gradO});
  });
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── Shared softmax-backward free functions ──────────────────────────────────
// Called by MiopenNormPrimitive::run's NORM/1 SOFTMAX_BP and LOG_SOFTMAX_BP cases
// (miopenSoftmaxTensor, softmaxBpMIOpen, logSoftmaxBpMIOpen).

// `dimension` is the central decode's axis, already wrapped into [0, rank).
miopen_bridge::Tensor4D miopenSoftmaxTensor(NDArray* input, int dimension) {
  const auto shape = input->shapeOf();
  const int rank = input->rankOf();
  if (dimension < 0 || dimension >= rank) {
    THROW_EXCEPTION("MIOpen softmax dimension is outside the input rank");
  }

  LongType outerSize = 1;
  LongType innerSize = 1;
  for (int index = 0; index < dimension; ++index) outerSize *= shape[index];
  for (int index = dimension + 1; index < rank; ++index) innerSize *= shape[index];

  return miopenTensor4D(input->dataType(), static_cast<int>(outerSize), static_cast<int>(shape[dimension]), 1,
                       static_cast<int>(innerSize));
}

// MIOpen's backward reads the forward result y: softmax(x) for SOFTMAX_BP (the
// op's own softmax output operand), log_softmax(x) for the log form. Never the
// raw pre-softmax input (which only gives the shape).
// miopenSoftmaxTensor is a PACKED [outer, C, 1, inner] Tensor4D (no strides) while miopenOperandRule admits
// strided views, so every operand goes through MIOpenOperand: a packed C-order array is handed over in place, any
// other layout through an exact packed copy (gradI written back after the call).
void softmaxBpMIOpen(const LaunchContext* context, NDArray* forwardOutput, NDArray* gradO, NDArray* gradI,
                     int dimension, bool isLog) {
  using Access = MIOpenOperand::Access;
  const auto tensor = miopenSoftmaxTensor(forwardOutput, dimension);
  const auto order = miopenIdentityOrder(forwardOutput->rankOf());

  NDArray::prepareSpecialUse({gradI}, {forwardOutput, gradO});
  MIOpenOperand y(forwardOutput, order, Access::READ);
  MIOpenOperand dy(gradO, order, Access::READ);
  MIOpenOperand dx(gradI, order, Access::WRITE);
  checkMIOpenBridge(miopen_bridge::softmaxBackward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                   tensor, y.buffer(), dy.buffer(), dx.buffer(), isLog),
                    "softmaxBackward");
  dx.markWritten();
  NDArray::registerSpecialUse({gradI}, {forwardOutput, gradO});
  dx.writeBack();
}

// log_softmax_bp's NORM/1 row (MiopenNormPrimitive::run, LOG_SOFTMAX_BP case). Unlike
// SOFTMAX_BP, the native op's own authored program (NormContract.cpp's logSoftmaxBpProgram)
// RECOMPUTES s = softmax(x) itself and never reads a caller-supplied forward output --
// NormRegion.cpp's projectNormRegion documents the op's third input ("softmaxOut") as
// "wired-but-dead" and explicitly withholds it from every vendor mapping (the `inputs =
// min(params,1)+1` special case), matching generic/nn/logSoftmax.cpp's own comment that
// input 2 "is never read: native recomputes s = softmax(input) itself". A correct MIOpen
// row therefore cannot reuse softmaxBpMIOpen(forwardOutput=inputs[2], ...) the way the
// (now deleted) hand-written log_softmax_bp did when it trusted that stale third operand.
// MIOpen's LOG backward reads y = log_softmax(x), so the row runs MIOpen's own LOG forward
// into scratch first: the paired forward whose destination the backward primitive reads,
// which ADR-0184's implementation note ("One row is one vendor op") admits as a prerequisite.
void logSoftmaxBpMIOpen(LaunchContext* context, NDArray* x, NDArray* gradO, NDArray* gradI, int dimension) {
  using Access = MIOpenOperand::Access;
  const auto tensor = miopenSoftmaxTensor(x, dimension);
  std::vector<LongType> dims(static_cast<size_t>(x->rankOf()));
  for (int i = 0; i < x->rankOf(); ++i) dims[static_cast<size_t>(i)] = x->sizeAt(i);

  // y = log_softmax(x) in a packed C-order scratch: the descriptor is packed, never x's own (view) strides.
  NDArray logS('c', dims, x->dataType(), context);
  NDArray::prepareSpecialUse({&logS}, {x});
  {
    MIOpenOperand xOperand(x, miopenIdentityOrder(x->rankOf()), Access::READ);
    checkMIOpenBridge(miopen_bridge::softmaxForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                    tensor, xOperand.buffer(), logS.specialBuffer(),
                                                    /*logSoftmax=*/true),
                      "softmaxForward");
  }
  NDArray::registerSpecialUse({&logS}, {x});

  softmaxBpMIOpen(context, &logS, gradO, gradI, dimension, /*isLog=*/true);
}

namespace {
// softmax / log_softmax forward (NORM/1 SOFTMAX and LOG_SOFTMAX rows): one miopenSoftmaxForward_V2 (ACCURATE /
// LOG) over the packed [outer, C, 1, inner] fold of the normalized axis. MIOpenOperand stages a non-packed operand
// through an exact packed copy (z written back); an input sharing the output's buffer is read from a dense copy, so
// the vendor never reads an element it already wrote. Staging is never a decline.
void softmaxForwardMIOpen(NDArray* x, NDArray* z, int dimension, bool isLog) {
  if (x == z || x->getDataBuffer() == z->getDataBuffer()) {
    std::vector<LongType> dims(static_cast<size_t>(x->rankOf()));
    for (int i = 0; i < x->rankOf(); ++i) dims[static_cast<size_t>(i)] = x->sizeAt(i);
    NDArray input('c', dims, x->dataType(), z->getContext());
    input.assign(x);
    softmaxForwardMIOpen(&input, z, dimension, isLog);
    return;
  }
  using Access = MIOpenOperand::Access;
  auto* context = z->getContext();
  const auto tensor = miopenSoftmaxTensor(x, dimension);
  const auto order = miopenIdentityOrder(x->rankOf());

  NDArray::prepareSpecialUse({z}, {x});
  MIOpenOperand xOperand(x, order, Access::READ);
  MIOpenOperand zOperand(z, order, Access::WRITE);
  checkMIOpenBridge(miopen_bridge::softmaxForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                  tensor, xOperand.buffer(), zOperand.buffer(), isLog),
                    "softmaxForward");
  zOperand.markWritten();
  NDArray::registerSpecialUse({z}, {x});
  zOperand.writeBack();
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
// ── MiopenNormPrimitive: NORM/1 ───────────────────────────────────────────
// Serves forward BATCHNORM, SOFTMAX / LOG_SOFTMAX forward, SOFTMAX_BP and LOG_SOFTMAX_BP. See miopenPrimitives.h's own
// comment for why there is no batchnorm_bp entry.

namespace {

// MIOpen batchnorm requires NCHW/NC layout and one channel axis, axis 1
// (rank 4 or 2); there is no channels-last permute path here, unlike
// cuDNN's -- the deleted batchnorm.cpp's own PLATFORM_IMPL never built one
// either (it hardcoded isNCHW=true and declined every other axis in CHECK).
miopen_bridge::Tensor4D miopenBatchnormTensor(NDArray* input, int& channels) {
  const auto shape = input->shapeOf();
  const auto rank = input->rankOf();
  if (rank == 4) {
    channels = static_cast<int>(shape[1]);
    return miopenTensor4D(input->dataType(), static_cast<int>(shape[0]), channels, static_cast<int>(shape[2]),
                         static_cast<int>(shape[3]));
  }
  // rank == 2 (admitted by capability() below)
  channels = static_cast<int>(shape[1]);
  return miopenTensor4D(input->dataType(), static_cast<int>(shape[0]), channels, 1, 1);
}

// `featureAxes` is NormRegion::featureAxes (the kept channel axes), never the
// region's reduced `axes`.
bool miopenBatchnormChannelAxis(const std::vector<LongType>& featureAxes) {
  return featureAxes.size() == 1 && featureAxes[0] == 1;
}

// One miopenBatchNormalizationForwardInference over the supplied mean and variance; an absent
// gamma/beta is the caller's ones/zeros stand-in (MiopenNormPrimitive::run).
void batchnormForwardMIOpen(const LaunchContext* context, NDArray* input, NDArray* mean, NDArray* variance,
                            NDArray* gamma, NDArray* beta, NDArray* output, double epsilon) {
  int channels = 0;
  const auto tensor = miopenBatchnormTensor(input, channels);
  const auto parameterTensor = miopenTensor4D(input->dataType(), 1, channels, 1, 1);

  NDArray::prepareSpecialUse({output}, {input, mean, variance, gamma, beta});
  checkMIOpenBridge(miopen_bridge::batchNormForwardInference(
                        context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)), tensor, parameterTensor,
                        input->specialBuffer(), output->specialBuffer(), gamma->specialBuffer(),
                        beta->specialBuffer(), mean->specialBuffer(), variance->specialBuffer(), epsilon),
                    "batchNormForwardInference");
  NDArray::registerSpecialUse({output}, {input, mean, variance, gamma, beta});
}

}  // namespace

namespace {
// The norm region this call decodes to, decoded once per call through `state` (capability() and
// run() of MiopenNormPrimitive, MiopenLrnPrimitive and MiopenLrnBackwardPrimitive all read it).
const kernelspec::NormRegion& normRegion(const kernelspec::ResolvedProgramCall& call,
                                         kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::NormRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeNormRegion(c); });
}
}  // namespace

std::string MiopenNormPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                            const std::vector<NDArray*>& inputs,
                                            const std::vector<NDArray*>& outputs,
                                            kernelspec::DelegationCallState& state) const {
  const kernelspec::NormRegion& region = normRegion(call, state);
  if (!region.ok()) return region.reason;

  switch (region.kind) {
    case kernelspec::NormRegionKind::BATCHNORM: {
      if (inputs.size() < 3 || inputs.size() > 5 || outputs.size() != 1)
        return "MIOpen NORM batchnorm needs (x, mean, variance[, gamma][, beta]) and one output";
      {
        // Which of gamma / beta the operands after the variance are (a three-operand call carries exactly one).
        const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
        if (!terms.ok()) return "MIOpen NORM batchnorm: " + terms.reason;
      }
      if (!miopenBatchnormChannelAxis(region.featureAxes))
        return "MIOpen NORM batchnorm normalizes one channel axis, axis 1 (no channels-last permute, no "
               "per-activation mode)";
      if (inputs[0]->rankOf() != 2 && inputs[0]->rankOf() != 4)
        return "MIOpen NORM batchnorm needs rank 2 or 4 input (no 3-D/5-D Tensor4D path)";
      // Two separate uniform-dtype groups (data vs. moments), not one over
      // the whole `inputs` list -- see CudnnNormPrimitive::capability's own
      // comment: MIOpenOperandRule::uniformType (default true) would
      // otherwise require mean/variance/gamma/beta to share x's dtype,
      // wrongly rejecting any mixed storage/accumulator row this backend
      // registers in the future.
      const std::string dataOperands =
          miopenOperandRejection("MIOpen batchnorm (data)", {inputs[0], outputs[0]}, MiopenFamily::NORM);
      if (!dataOperands.empty()) return dataOperands;
      std::vector<NDArray*> moments(inputs.begin() + 1, inputs.end());
      const std::string momentOperands =
          miopenOperandRejection("MIOpen batchnorm (moments)", moments, MiopenFamily::NORM);
      if (!momentOperands.empty()) return momentOperands;
      return std::string();
    }
    case kernelspec::NormRegionKind::SOFTMAX_BP: {
      if (inputs.size() != 3 || outputs.size() != 1)
        return "MIOpen NORM softmax_bp needs (x, gradO, s) and one output";
      if (region.axes.size() != 1) return "MIOpen NORM softmax_bp normalizes one axis";
      const std::string operands =
          miopenOperandRejection("MIOpen softmax_bp", {inputs[1], inputs[2], outputs[0]}, MiopenFamily::NORM);
      if (!operands.empty()) return operands;
      // One MIOpen tensor descriptor per operand of one shape: a gradO that only broadcasts to s (the scalar
      // seed of a non-scalar loss) is native's, as cuDNN's/oneDNN's softmax_bp rows also decline it.
      if (!inputs[1]->isSameShape(inputs[2]) || !outputs[0]->isSameShape(inputs[2]))
        return "MIOpen softmax_bp: gradO, s and gradI do not share one shape";
      return std::string();
    }
    case kernelspec::NormRegionKind::LOG_SOFTMAX_BP: {
      // normRegionMapping's own LOG_SOFTMAX_BP special case (NormRegion.cpp:
      // "const int inputs = kind == NormRegionKind::LOG_SOFTMAX_BP ? std::min(params, 1) + 1 : params + 1")
      // caps this row's operands at (x, gradO) -- log_softmax_bp's third native operand
      // (the "softmaxOut" input) is "wired-but-dead" (NormRegion.cpp's projectNormRegion
      // comment: native overwrites it without reading it) and is NEVER handed to a vendor
      // mapping, unlike SOFTMAX_BP's genuinely-read third operand above.
      if (inputs.size() != 2 || outputs.size() != 1)
        return "MIOpen NORM log_softmax_bp needs (x, gradO) and one output";
      if (region.axes.size() != 1) return "MIOpen NORM log_softmax_bp normalizes one axis";
      const std::string operands =
          miopenOperandRejection("MIOpen log_softmax_bp", {inputs[0], inputs[1], outputs[0]}, MiopenFamily::NORM);
      if (!operands.empty()) return operands;
      if (!inputs[1]->isSameShape(inputs[0]) || !outputs[0]->isSameShape(inputs[0]))
        return "MIOpen log_softmax_bp: x, gradO and gradI do not share one shape";
      return std::string();
    }
    case kernelspec::NormRegionKind::SOFTMAX:
    case kernelspec::NormRegionKind::LOG_SOFTMAX: {
      const char* name =
          region.kind == kernelspec::NormRegionKind::SOFTMAX ? "MIOpen softmax" : "MIOpen log_softmax";
      if (inputs.size() != 1 || outputs.size() != 1) return std::string(name) + " needs (x) and one output";
      if (region.axes.size() != 1) return std::string(name) + " normalizes one axis";
      const std::string operands = miopenOperandRejection(name, {inputs[0], outputs[0]}, MiopenFamily::NORM);
      if (!operands.empty()) return operands;
      if (!outputs[0]->isSameShape(inputs[0])) return std::string(name) + ": x and z do not share one shape";
      // softmaxForwardMIOpen stages any layout; the one limit is the bridge's int Tensor4D extents.
      if (!miopenArrayAddressable(inputs[0]))
        return std::string(name) + ": more elements than an MIOpen tensor descriptor addresses (int extents)";
      return std::string();
    }
    default:
      return "MIOpen NORM has no entry for this norm_kind";
  }
}

Status MiopenNormPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  const kernelspec::NormRegion& region = normRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen NORM run: " + region.reason);

  switch (region.kind) {
    case kernelspec::NormRegionKind::BATCHNORM: {
      NDArray* input = inputs[0];
      NDArray* mean = inputs[1];
      NDArray* variance = inputs[2];
      NDArray* output = outputs[0];
      // gamma and beta are independent (applyScale / applyOffset); an absent one is the 1 / 0 vector below.
      const kernelspec::BatchnormAffineTerms terms = kernelspec::decodeBatchnormAffineTerms(call, inputs.size());
      if (!terms.ok()) throw std::runtime_error("MIOpen NORM run: " + terms.reason);
      std::unique_ptr<NDArray> tmpGamma, tmpBeta;
      NDArray* gamma = terms.gain ? inputs[terms.gammaOperand()] : nullptr;
      NDArray* beta = terms.offset ? inputs[terms.betaOperand()] : nullptr;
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
      batchnormForwardMIOpen(input->getContext(), input, mean, variance, gamma, beta, output, region.epsilon);
      return Status::OK;
    }
    case kernelspec::NormRegionKind::SOFTMAX_BP: {
      NDArray* gradO = inputs[1];
      NDArray* s = inputs[2];
      NDArray* gradI = outputs[0];
      softmaxBpMIOpen(gradI->getContext(), s, gradO, gradI, static_cast<int>(region.axes[0]), /*isLog=*/false);
      return Status::OK;
    }
    case kernelspec::NormRegionKind::LOG_SOFTMAX_BP: {
      NDArray* x = inputs[0];
      NDArray* gradO = inputs[1];
      NDArray* gradI = outputs[0];
      logSoftmaxBpMIOpen(gradI->getContext(), x, gradO, gradI, static_cast<int>(region.axes[0]));
      return Status::OK;
    }
    case kernelspec::NormRegionKind::SOFTMAX:
    case kernelspec::NormRegionKind::LOG_SOFTMAX:
      softmaxForwardMIOpen(inputs[0], outputs[0], static_cast<int>(region.axes[0]),
                           region.kind == kernelspec::NormRegionKind::LOG_SOFTMAX);
      return Status::OK;
    default:
      throw std::runtime_error("MIOpen NORM run: unexpected norm_kind reached after admission");
  }
}

//////////////////////////////////////////////////////////////////////////
// ── MiopenLrnPrimitive: NORM/1 LOCAL_RESPONSE ────────────────────────────
// See miopenPrimitives.h's own doc comment. Forward only; the logical
// [N, C, H, W] order (miopenChannelsFirstOrder(rank, channelsFirst=false))
// matches native's always-last-axis channel convention through
// MIOpenOperand's packed-or-staged buffer -- never a permute or a decline
// the way MiopenNormPrimitive's own BATCHNORM case takes for channels-last.

std::string MiopenLrnPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                           const std::vector<NDArray*>& inputs,
                                           const std::vector<NDArray*>& outputs,
                                           kernelspec::DelegationCallState& state) const {
  const kernelspec::NormRegion& region = normRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.kind != kernelspec::NormRegionKind::LOCAL_RESPONSE) return "MIOpen LRN has no entry for this norm_kind";
  if (inputs.size() != 1 || outputs.size() != 1) return "MIOpen LRN needs one input and one output";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  if (x->rankOf() != 4) return "MIOpen LRN needs rank 4";
  if (region.lrnDepthBefore != region.lrnDepthAfter)
    return "MIOpen LRN has no asymmetric window (depthAfter != depthBefore)";
  // miopenLRNForward documents no in-place mode; an output sharing storage
  // with the input (lrn is inplaceable, and views can overlap) stays on
  // native, which handles both the exact alias and overlap -- the same
  // reasoning the cuDNN/oneDNN LRN primitives give.
  if (helpers::lrnSharesStorage(*z, *x)) return "MIOpen LRN needs an output distinct from its input";
  const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
  if (window < 1) return "MIOpen LRN window must be positive";
  return miopenOperandRejection("MIOpen LRN", {x, z}, MiopenFamily::LRN);
}

Status MiopenLrnPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  using Access = MIOpenOperand::Access;
  const kernelspec::NormRegion& region = normRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen LRN run: " + region.reason);
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  auto* context = x->getContext();
  const auto order = miopenChannelsFirstOrder(x->rankOf(), /*channelsFirst=*/false);
  const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;

  NDArray::prepareSpecialUse({z}, {x});
  MIOpenOperand xOperand(x, order, Access::READ);
  MIOpenOperand zOperand(z, order, Access::WRITE);
  checkMIOpenBridge(miopen_bridge::lrnForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                              xOperand.tensor(), xOperand.buffer(), zOperand.buffer(),
                                              static_cast<int>(window), region.lrnAlphaTimesWindow, region.lrnBeta,
                                              region.lrnBias),
                    "lrnForward");
  zOperand.markWritten();
  NDArray::registerSpecialUse({z}, {x});
  zOperand.writeBack();
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── MiopenLrnBackwardPrimitive: NORM/1 LOCAL_RESPONSE_BP ─────────────────
// See miopenPrimitives.h's own doc comment. The same logical order and
// window rules as MiopenLrnPrimitive; miopen_bridge::lrnBackward recomputes
// the forward output and workspace in stream-ordered scratch.

std::string MiopenLrnBackwardPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs,
                                                   kernelspec::DelegationCallState& state) const {
  const kernelspec::NormRegion& region = normRegion(call, state);
  if (!region.ok()) return region.reason;
  if (region.kind != kernelspec::NormRegionKind::LOCAL_RESPONSE_BP)
    return "MIOpen LRN backward has no entry for this norm_kind";
  if (inputs.size() != 2 || outputs.size() != 1) return "MIOpen LRN backward needs x, gradO and one gradI";
  NDArray* x = inputs[0];
  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  if (x->rankOf() != 4) return "MIOpen LRN needs rank 4";
  if (!x->isSameShape(gradO) || !x->isSameShape(gradI))
    return "MIOpen LRN backward: x, gradO and gradI share one shape";
  if (region.lrnDepthBefore != region.lrnDepthAfter)
    return "MIOpen LRN has no asymmetric window (depthAfter != depthBefore)";
  // miopenLRNBackward documents no in-place mode (lrn_bp is inplaceable).
  if (helpers::lrnSharesStorage(*gradI, *x) || helpers::lrnSharesStorage(*gradI, *gradO))
    return "MIOpen LRN backward needs a gradI distinct from x and gradO";
  const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
  if (window < 1) return "MIOpen LRN window must be positive";
  return miopenOperandRejection("MIOpen LRN backward", {x, gradO, gradI}, MiopenFamily::LRN);
}

Status MiopenLrnBackwardPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                       const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                                       kernelspec::DelegationCallState& state) {
  using Access = MIOpenOperand::Access;
  const kernelspec::NormRegion& region = normRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen LRN backward run: " + region.reason);
  NDArray* x = inputs[0];
  NDArray* gradO = inputs[1];
  NDArray* gradI = outputs[0];
  auto* context = x->getContext();
  const auto order = miopenChannelsFirstOrder(x->rankOf(), /*channelsFirst=*/false);
  const LongType window = region.lrnDepthBefore + region.lrnDepthAfter + 1;
  const bool graphCaptureActive = vendorCaptureActive(context);

  NDArray::prepareSpecialUse({gradI}, {x, gradO});
  MIOpenOperand xOperand(x, order, Access::READ);
  MIOpenOperand gradOOperand(gradO, order, Access::READ);
  MIOpenOperand gradIOperand(gradI, order, Access::WRITE);
  checkMIOpenBridge(miopen_bridge::lrnBackward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                               xOperand.tensor(), gradOOperand.tensor(), gradIOperand.tensor(),
                                               xOperand.buffer(), gradOOperand.buffer(), gradIOperand.buffer(),
                                               static_cast<int>(window), region.lrnAlphaTimesWindow, region.lrnBeta,
                                               region.lrnBias, graphCaptureActive),
                    "lrnBackward");
  gradIOperand.markWritten();
  NDArray::registerSpecialUse({gradI}, {x, gradO});
  gradIOperand.writeBack();
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── MiopenIndexReducePrimitive: REDUCE/1 index output ───────────────────
// See miopenPrimitives.h's own doc comment. The tie/NaN FACT is stated once
// here and decided centrally by kernelspec::reduceMonoidLegality.
namespace {
const kernelspec::LibraryReduceSemantics kMiopenIndexReduceSemantics{
    kernelspec::LibraryNanRule::UNPROVEN, kernelspec::LibraryTieRule::UNPROVEN};
constexpr int kMiopenReduceMinRank = 3;  // the bridge's TensorND floor
}  // namespace

std::string MiopenIndexReducePrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                   const std::vector<NDArray*>& inputs,
                                                   const std::vector<NDArray*>& outputs) const {
  if (inputs.size() != 1 || outputs.size() != 1) return "MIOpen index REDUCE needs one data operand and one result";
  NDArray* x = inputs[0];
  NDArray* z = outputs[0];
  const auto* monoid = kernelspec::callAttribute(call, "monoid");
  const auto* accumulator = kernelspec::callAttribute(call, "accumulator");
  if (monoid == nullptr || monoid->integers.size() != 1 || accumulator == nullptr ||
      accumulator->integers.size() != 1)
    return "the central reduce region has no monoid/accumulator attribute";
  const auto reduceMonoid = static_cast<kernelspec::ReduceMonoid>(monoid->integers[0]);
  if (reduceMonoid != kernelspec::ReduceMonoid::ARGMAX && reduceMonoid != kernelspec::ReduceMonoid::ARGMIN)
    return "MIOpen index reduce only implements the ARGMAX/ARGMIN monoids";
  const std::string legality = kernelspec::reduceMonoidLegality(
      reduceMonoid, static_cast<DataType>(accumulator->integers[0]), kMiopenIndexReduceSemantics);
  if (!legality.empty()) return "MIOpen FLATTENED_INDICES: " + legality;

  const auto* reduce = kernelspec::callAttribute(call, "reduce");
  if (reduce == nullptr || reduce->integers.size() != 3) return "the central reduce region is incomplete";
  if (reduce->integers[1] != 0) return "empty axes input keeps the native copy";
  const auto* axes = kernelspec::callAttribute(call, "axes");
  if (axes == nullptr || axes->integers.size() != 1) return "MIOpen index reduce only implements a single reduced axis";
  if (x->rankOf() < 1 || x->rankOf() > miopen_bridge::kMaxTensorRank)
    return "MIOpen index reduce: input rank must be in [1, 5]";
  if (z->dataType() != INT32 && z->dataType() != INT64)
    return "MIOpen index reduce: the index output must be INT32 or INT64";
  if (x->lengthOf() > static_cast<LongType>(INT_MAX)) return "MIOpen index reduce: length exceeds the int descriptor";
  return miopenOperandRejection("MIOpen index reduce (value)", {x}, MiopenFamily::INDEX_REDUCE);
}

namespace {

// The one miopenReduceTensor FLATTENED_INDICES launch, shared by run() (after
// central admission) and miopenFlattenedIndicesProbe (which must measure the
// SAME launch the row would run).
void launchMiopenIndexReduce(NDArray* x, NDArray* z, LongType axis, kernelspec::ReduceMonoid reduceMonoid) {
  const int rank = x->rankOf();
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) throw std::runtime_error("MIOpen index reduce: reduction axis out of range");
  // denseC() on the operand and denseAs(INT32) on the result (miopenOps.cpp)
  // are the core's translation; anything else here is a binding defect.
  const LongType extent = x->sizeAt(static_cast<int>(axis));
  if (z->dataType() != INT32 || extent <= 0 || z->lengthOf() != x->lengthOf() / extent || x->ordering() != 'c')
    throw std::runtime_error("MIOpen index reduce: the core did not present dense C operands and an INT32 result");

  const int nbDims = rank < kMiopenReduceMinRank ? kMiopenReduceMinRank : rank;
  const int pad = nbDims - rank;
  miopen_bridge::TensorND inputTensor{};
  miopen_bridge::TensorND reducedTensor{};
  inputTensor.dataType = miopenBridgeDataType(x->dataType());
  reducedTensor.dataType = inputTensor.dataType;
  inputTensor.rank = reducedTensor.rank = nbDims;
  for (int i = nbDims - 1; i >= 0; --i) {
    const int a = i - pad;
    inputTensor.dims[i] = a < 0 ? 1 : static_cast<int>(x->sizeAt(a));
    reducedTensor.dims[i] = a == static_cast<int>(axis) ? 1 : inputTensor.dims[i];
    inputTensor.strides[i] = i == nbDims - 1 ? 1 : inputTensor.dims[i + 1] * inputTensor.strides[i + 1];
    reducedTensor.strides[i] = i == nbDims - 1 ? 1 : reducedTensor.dims[i + 1] * reducedTensor.strides[i + 1];
  }

  auto* context = x->getContext();
  const auto op = reduceMonoid == kernelspec::ReduceMonoid::ARGMAX ? miopen_bridge::IndexReduceOp::MAX
                                                                   : miopen_bridge::IndexReduceOp::MIN;
  NDArray::prepareSpecialUse({z}, {x});
  checkMIOpenBridge(miopen_bridge::reduceTensorIndices(
                        context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)), inputTensor,
                        reducedTensor, x->specialBuffer(), z->specialBuffer(),
                        static_cast<size_t>(z->lengthOf()) * sizeof(int32_t), op, vendorCaptureActive(context)),
                    "reduceTensorIndices");
  NDArray::registerSpecialUse({z}, {x});
}

template <typename T>
NDArray* probeMatrix(const kernelspec::IndexReduceProbeBatch& batch, LaunchContext* context) {
  std::vector<T> host;
  host.reserve(batch.slices.size() * static_cast<size_t>(batch.length));
  for (const auto& slice : batch.slices)
    for (double v : slice.values) host.push_back(static_cast<T>(v));
  return NDArrayFactory::create<T>('c', {static_cast<LongType>(batch.slices.size()), batch.length}, host, context);
}

// The probe matrix for one MiopenFamily::INDEX_REDUCE storage type; a type the family adds needs its case here.
NDArray* probeMatrixOf(DataType storage, const kernelspec::IndexReduceProbeBatch& batch, LaunchContext* context) {
  switch (storage) {
    case FLOAT32:
      return probeMatrix<float>(batch, context);
    default:
      THROW_EXCEPTION("MIOpen FLATTENED_INDICES probe: no probe matrix for this INDEX_REDUCE storage type");
      return nullptr;
  }
}

// ADR-0159 G16: measures what miopenReduceTensor's FLATTENED_INDICES returns on
// the shared crafted tie/NaN slices (kernelspec::indexReduceProbeBatches),
// once per MiopenFamily::INDEX_REDUCE storage type, repeated so a run-to-run
// difference is caught. The verdict against kMiopenIndexReduceSemantics is the
// core's (LibrarySemanticsProbe.cpp). Runs only when the KernelSpec catalog
// report is formatted, never on an op path.
std::vector<kernelspec::LibrarySemanticsMeasurement> miopenFlattenedIndicesProbe() {
  constexpr int kRepeats = 4;
  LaunchContext* context = LaunchContext::defaultContext();
  std::vector<kernelspec::LibrarySemanticsMeasurement> measurements;
  for (kernelspec::ReduceMonoid monoid : {kernelspec::ReduceMonoid::ARGMAX, kernelspec::ReduceMonoid::ARGMIN}) {
    const std::vector<kernelspec::IndexReduceProbeBatch> batches = kernelspec::indexReduceProbeBatches(monoid);
    for (DataType storage : miopenFamilyStorage(MiopenFamily::INDEX_REDUCE)) {
      std::vector<std::vector<int64_t>> observed;
      for (int repeat = 0; repeat < kRepeats; ++repeat) {
        for (const auto& batch : batches) {
          NDArray* x = probeMatrixOf(storage, batch, context);
          std::vector<LongType> zShape = {static_cast<LongType>(batch.slices.size())};
          NDArray z('c', zShape, INT32, context);
          try {
            launchMiopenIndexReduce(x, &z, 1, monoid);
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
      m.library = "miopen";
      m.primitive = "FLATTENED_INDICES";
      m.version = "runtime";
      m.monoid = monoid;
      m.storage = storage;
      m.declared = kMiopenIndexReduceSemantics;
      kernelspec::classifyIndexReduceProbe(monoid, batches, observed, m);
      measurements.push_back(std::move(m));
    }
  }
  return measurements;
}

}  // namespace

Status MiopenIndexReducePrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                       const std::vector<NDArray*>& outputs) {
  const auto* axes = kernelspec::callAttribute(call, "axes");
  const auto* monoid = kernelspec::callAttribute(call, "monoid");
  if (axes == nullptr || axes->integers.size() != 1 || monoid == nullptr || monoid->integers.size() != 1)
    throw std::runtime_error("MIOpen index REDUCE run: resolved call is missing its central axes/monoid attributes");
  launchMiopenIndexReduce(inputs[0], outputs[0], axes->integers[0],
                          static_cast<kernelspec::ReduceMonoid>(monoid->integers[0]));
  return Status::OK;
}

// Registered from this translation unit's static initializer.
[[maybe_unused]] const bool miopenFlattenedIndicesProbeRegistered =
    kernelspec::registerLibrarySemanticsProbe("miopen", &miopenFlattenedIndicesProbe);

//////////////////////////////////////////////////////////////////////////
// ── MiopenPoolingPrimitive: POOL/1 ───────────────────────────────────────
// Mirrors CudnnPoolingPrimitive/platform/mkldnn/poolDerived.cpp's own
// WindowRegionTuple table, calling the existing miopen_bridge::poolingForward/
// poolingBackward through miopenUtils.h's MIOpenOperand (handles NHWC/NDHWC
// staging; MIOpen itself only ever sees a packed N,C,spatial... tensor).

namespace {

// MIOpen's PoolingND has no dilation field: dilation != 1 is never
// expressible, exactly as the deleted pooling.cpp's own DILATION_IS_1 check
// declined it.
bool poolingWindowsOverlapMIOpen(const kernelspec::WindowRegion& region) {
  for (int i = 0; i < region.spatial; ++i)
    if (region.strides[i] < region.kernel[i]) return true;
  return false;
}

std::string poolAdmissionRejectionMIOpen(const kernelspec::WindowRegion& region, NDArray* x, NDArray* z) {
  if (region.spatial != 2 && region.spatial != 3) return "MIOpen pooling supports spatial rank 2 or 3 only";
  if (x->rankOf() != region.spatial + 2 || z->rankOf() != region.spatial + 2)
    return "pooling operand rank disagrees with the window region's spatial rank";
  for (int i = 0; i < region.spatial; ++i) {
    if (region.kernel[i] < 1 || region.strides[i] < 1) return "MIOpen pooling requires kernel/stride >= 1";
    // The hand `region.dilations[i] != 1` decline that used to live here (ADR-0159 line 3157,
    // coordinator-ordered deletion) is redundant: every row this capability() can be reached
    // through is already declaratively unit-dilation-only before a ResolvedProgramCall exists --
    // MAX_POOL/MAX_POOL_BP via miopenOps.cpp's explicit `.dilation = WindowDilation::UNIT` on
    // their rank-0 tuples (RowDispatch.cpp:2254's `unitDilation` OR-term), AVG_POOL/AVG_POOL_BP
    // via their fixed rank>0 tuple pinning the `dilations` constraint to all-1s directly
    // (RowDispatch.cpp:2254's `tuple.rank > 0` OR-term, 2256-2257). A non-unit-dilation pooling
    // call therefore never matches any MIOpen pooling row in the first place and never reaches
    // this function; the hand check was pure defense-in-depth, not load-bearing.
    if (region.padsBegin[i] != region.padsEnd[i]) return "MIOpen pooling requires symmetric padding";
    // a window may not lie entirely in padding
    if (region.padsBegin[i] < 0 || region.padsBegin[i] >= region.kernel[i])
      return "MIOpen pooling requires 0 <= pad < kernel";
    if (!miopenFitsInt(region.kernel[i]) || !miopenFitsInt(region.strides[i]) || !miopenFitsInt(region.padsBegin[i]))
      return "MIOpen pooling geometry does not fit int32";
  }
  return "";
}

miopen_bridge::PoolingND poolingDescriptorMIOpen(const kernelspec::WindowRegion& region, bool avg) {
  miopen_bridge::PoolingND pooling{};
  pooling.mode = !avg ? miopen_bridge::PoolingMode::MAX
                      : (region.excludePad == 1 ? miopen_bridge::PoolingMode::AVERAGE_EXCLUDE_PADDING
                                                : miopen_bridge::PoolingMode::AVERAGE_INCLUDE_PADDING);
  pooling.spatialDims = region.spatial;
  for (int i = 0; i < region.spatial; ++i) {
    pooling.kernel[i] = static_cast<int>(region.kernel[i]);
    pooling.pads[i] = static_cast<int>(region.padsBegin[i]);
    pooling.strides[i] = static_cast<int>(region.strides[i]);
  }
  return pooling;
}

// Vendor-authoritative BFLOAT16 admission for pooling (ADR-0159 Section B6): MIOpen's pooling
// descriptor carries no dtype of its own (dtype lives on the tensor descriptors), and pooling has
// no solver-count query the way convolution does, so miopen_bridge::poolingDtypeUsable's
// miopenPoolingGetWorkSpaceSizeV2 probe against a real BFLOAT16 output-tensor descriptor is the
// closest capture-safe, dtype-bearing answer MIOpen exposes -- replacing a hardcoded "BFLOAT16
// never admitted" rule with the vendor's own descriptor/workspace query for this exact shape.
// `x`/`z` are read only for their shapes (channelsFirst-ordered dims) and device/stream, never
// their buffers -- this never executes a kernel.
bool miopenPoolingBflat16Usable(NDArray* x, NDArray* z, const kernelspec::WindowRegion& region, bool avg) {
  const auto order = miopenChannelsFirstOrder(x->rankOf(), region.channelsFirst);
  const miopen_bridge::TensorND inputTensor = miopenPackedTensor(BFLOAT16, miopenOrderedDims(x, order));
  const miopen_bridge::TensorND outputTensor = miopenPackedTensor(BFLOAT16, miopenOrderedDims(z, order));
  const miopen_bridge::PoolingND pooling = poolingDescriptorMIOpen(region, avg);
  LaunchContext* context = x->getContext();
  return miopen_bridge::poolingDtypeUsable(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                           pooling, inputTensor, outputTensor);
}

// Vendor-authoritative DOUBLE admission for pooling, the identical probe as
// miopenPoolingBflat16Usable above against DOUBLE-dtype descriptors: MIOpen's own
// miopenPoolingGetWorkSpaceSizeV2 answer for this exact shape/dtype decides, not a hardcoded
// exclusion -- DOUBLE is "partially supported" per the installed miopen.h's own miopenDataType_t
// doc comment, so it needs the identical capture-safe probe BFLOAT16 already gets.
bool miopenPoolingDoubleUsable(NDArray* x, NDArray* z, const kernelspec::WindowRegion& region, bool avg) {
  const auto order = miopenChannelsFirstOrder(x->rankOf(), region.channelsFirst);
  const miopen_bridge::TensorND inputTensor = miopenPackedTensor(DOUBLE, miopenOrderedDims(x, order));
  const miopen_bridge::TensorND outputTensor = miopenPackedTensor(DOUBLE, miopenOrderedDims(z, order));
  const miopen_bridge::PoolingND pooling = poolingDescriptorMIOpen(region, avg);
  LaunchContext* context = x->getContext();
  return miopen_bridge::poolingDtypeUsable(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                           pooling, inputTensor, outputTensor);
}

}  // namespace

namespace {
// The window region this call decodes to, decoded once per call through `state` (capability() and
// run() of MiopenPoolingPrimitive and MiopenConvolutionPrimitive all read it).
const kernelspec::WindowRegion& windowRegion(const kernelspec::ResolvedProgramCall& call,
                                             kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::WindowRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeWindowRegion(c); });
}
}  // namespace

std::string MiopenPoolingPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                               const std::vector<NDArray*>& inputs,
                                               const std::vector<NDArray*>& outputs,
                                               kernelspec::DelegationCallState& state) const {
  const kernelspec::WindowRegion& region = windowRegion(call, state);
  if (!region.ok()) return region.reason;
  // ADR-0159: the central kernelspec::decodeWindowPoolKind, not `call.entry` string matching.
  const kernelspec::WindowPoolKind kind = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly());
  const bool backward = kind.backward;
  const bool avg = kind.average;
  if (outputs.size() != 1 || inputs.size() != (backward ? 2u : 1u))
    return "MIOpen POOL needs exactly one result and one (two for backward) data operand(s)";
  NDArray* x = inputs[0];
  NDArray* z = backward ? inputs[1] : outputs[0];
  if (!miopenArrayAddressable(x) || !miopenArrayAddressable(z) || (backward && !miopenArrayAddressable(outputs[0])))
    return "MIOpen pooling operand is empty, or not int32-addressable";
  const std::string rejection = poolAdmissionRejectionMIOpen(region, x, z);
  if (!rejection.empty()) return rejection;
  if (backward && !outputs[0]->isSameShape(x)) return "MIOpen pooling gradI must have the input's shape";

  // Dtype admission mirrors the deleted pooling.cpp's own poolingUsable for FLOAT32/HALF exactly:
  // average pooling (forward or backward) is FLOAT32 only; max forward admits FLOAT32/HALF; max
  // backward admits HALF only when no pooling window overlaps another (native accumulates HALF
  // gradients atomically, MIOpen accumulates in float; without overlap there is nothing to
  // accumulate). BFLOAT16 has strictly less precision than HALF, so it inherits that same
  // overlap-exactness restriction on backward, gated additionally on
  // miopenPoolingBflat16Usable's real descriptor/workspace probe (above) -- MIOpen's own answer
  // for whether it has a usable pooling path for this exact BFLOAT16 shape, not a hardcoded
  // exclusion. DOUBLE is gated the same way through miopenPoolingDoubleUsable: it has strictly
  // MORE precision than FLOAT32 (no overlap-exactness concern on backward), so it is probed
  // unconditionally rather than additionally requiring non-overlapping windows.
  const DataType type = x->dataType();
  bool typeOk;
  if (avg)
    typeOk = type == FLOAT32 || (type == BFLOAT16 && miopenPoolingBflat16Usable(x, z, region, avg)) ||
             (type == DOUBLE && miopenPoolingDoubleUsable(x, z, region, avg));
  else if (backward)
    typeOk = type == FLOAT32 ||
             ((type == HALF || type == BFLOAT16) && !poolingWindowsOverlapMIOpen(region) &&
              (type == HALF || miopenPoolingBflat16Usable(x, z, region, avg))) ||
             (type == DOUBLE && miopenPoolingDoubleUsable(x, z, region, avg));
  else
    typeOk = type == FLOAT32 || type == HALF ||
             (type == BFLOAT16 && miopenPoolingBflat16Usable(x, z, region, avg)) ||
             (type == DOUBLE && miopenPoolingDoubleUsable(x, z, region, avg));
  if (!typeOk)
    return "MIOpen pooling dtype contract: average FLOAT32/BFLOAT16/DOUBLE (BFLOAT16/DOUBLE probed), max "
           "FLOAT32/HALF/BFLOAT16/DOUBLE (BFLOAT16/DOUBLE probed), non-overlapping windows required for "
           "HALF/BFLOAT16 on backward";
  if (z->dataType() != type) return "MIOpen pooling needs matching input/output dtype";
  if (backward && outputs[0]->dataType() != type) return "MIOpen pooling needs matching gradI dtype";
  return "";
}

Status MiopenPoolingPrimitive::run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                   const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) {
  using Access = MIOpenOperand::Access;
  const kernelspec::WindowRegion& region = windowRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen POOL run: " + region.reason);
  // ADR-0159: the central kernelspec::decodeWindowPoolKind, not `call.entry` string matching.
  const kernelspec::WindowPoolKind kind = kernelspec::decodeWindowPoolKind(region.excludePad, region.forwardOnly());
  const bool backward = kind.backward;
  const bool avg = kind.average;
  const bool channelsFirst = region.channelsFirst;

  NDArray* x = inputs[0];
  auto* context = x->getContext();
  const auto order = miopenChannelsFirstOrder(x->rankOf(), channelsFirst);
  const auto pooling = poolingDescriptorMIOpen(region, avg);

  if (!backward) {
    NDArray* output = outputs[0];
    NDArray::prepareSpecialUse({output}, {x});
    MIOpenOperand xOperand(x, order, Access::READ);
    MIOpenOperand yOperand(output, order, Access::WRITE);
    checkMIOpenBridge(miopen_bridge::poolingForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                    xOperand.tensor(), yOperand.tensor(), pooling, xOperand.buffer(),
                                                    yOperand.buffer()),
                      "poolingForward");
    yOperand.markWritten();
    NDArray::registerSpecialUse({output}, {x});
    yOperand.writeBack();
  } else {
    NDArray* gradO = inputs[1];
    NDArray* gradI = outputs[0];
    // The deleted pooling.cpp's hand-written PLATFORM_IMPL always read gradI
    // through OUTPUT_NULLIFIED(0) (op_boilerplate.h's getNullifiedZ actively
    // zeros the buffer before returning it) -- this composed-builder row
    // gets a plain NDArray* with no equivalent guarantee from the executor,
    // so it nullifies explicitly instead of assuming the caller already did.
    // MIOpen's pooling backward needs a zeroed destination, exactly as the
    // WRITE_ZEROED access mode below only zeros a STAGED copy (the common
    // case of a packed, unstaged gradI would otherwise see whatever
    // uninitialized content the output buffer already held.
    gradI->nullify();
    NDArray::prepareSpecialUse({gradI}, {x, gradO});
    MIOpenOperand xOperand(x, order, Access::READ);
    MIOpenOperand dyOperand(gradO, order, Access::READ);
    // gradI is now nullified; a staged gradI must start zeroed too -- exactly
    // as the deleted pooling.cpp's own poolingBackwardMIOpen did.
    MIOpenOperand dxOperand(gradI, order, Access::WRITE_ZEROED);
    const bool graphCaptureActive = vendorCaptureActive(context);
    checkMIOpenBridge(miopen_bridge::poolingBackward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                     xOperand.tensor(), dyOperand.tensor(), pooling, xOperand.buffer(),
                                                     dyOperand.buffer(), dxOperand.buffer(), graphCaptureActive),
                      "poolingBackward");
    dxOperand.markWritten();
    NDArray::registerSpecialUse({gradI}, {x, gradO});
    dxOperand.writeBack();
  }
  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// ── MiopenConvolutionPrimitive: CONVOLUTION/1 (forward AND backward) ─────

namespace {
NDArray* roleInput(const std::vector<NDArray*>& inputs, LongType idx) {
  return idx >= 0 && static_cast<size_t>(idx) < inputs.size() ? inputs[static_cast<size_t>(idx)] : nullptr;
}
NDArray* roleOutput(const std::vector<NDArray*>& outputs, LongType idx) {
  return idx >= 0 && static_cast<size_t>(idx) < outputs.size() ? outputs[static_cast<size_t>(idx)] : nullptr;
}

std::string miopenConvRoleRejection(const kernelspec::WindowRegion& region) {
  if (!region.ok()) return region.reason;
  // Depthwise (ADR-0159 gap G19): MiopenConvolutionPrimitive::capability() validates the depthwise-specific invariant
  // (output channels == input channels * depth multiplier) directly; `windowWeights(region,
  // weightShape, /*grouped=*/region.depthMultiplier != 0)` resolves the grouped weight order
  // MIOpen's own `weightsOrder` API parameter already accepts with no physical copy (unlike
  // cuDNN, this row never needed denseWeights() for the plain case either), and
  // `MIOpenConvolutionGeometry::groups` (threaded from the same `ww.groups`) maps directly to
  // `miopenConvolutionForwardNd`/`BackwardNd`'s own `convolution.groups` field.
  if (region.spatial != 2 && region.spatial != 3) return "MIOpen CONVOLUTION supports spatial rank 2 or 3 only";
  if (region.roles.size() < 2 || region.roles[0] < 0 || region.roles[1] < 0)
    return "MIOpen CONVOLUTION region has no data/weights role";
  // Padding (ADR-0159, CAUSAL included): kernelspec::
  // windowPadAdapter(), bound to this row's data input and data-gradient output slots
  // (miopenOps.cpp's miopenConvolutionRows), now bakes BOTH the common asymmetric-SAME
  // trailing-pad remainder (padsEnd > padsBegin) AND the CAUSAL-shaped front deficit (padsBegin >
  // padsEnd) into a zero-padded scratch copy before run() ever sees it, via WindowRegion::
  // windowPadFrontExtra/windowPadTrailingExtra. miopenConvGeometryFromRegion's own pad[i] now
  // reads windowPadBase(i), not padsBegin[i], so no padding shape this row decodes is declined
  // here anymore.
  return "";
}

// MIOpenOperand already stages an arbitrary real layout/permutation through a packed device
// copy (miopenUtils.h's own comment on miopenOperandRejection); no layout admission is needed
// here, only a geometry that MIOpenConvolutionGeometry can express (symmetric pad + a trailing
// extension miopenConvTrailingInputPadding can compute).
bool miopenConvGeometryFromRegion(const kernelspec::WindowRegion& region, NDArray* input, NDArray* outputOrGradO,
                                  bool channelsFirst, MIOpenConvolutionGeometry& geometry,
                                  LongType groups = 1) {
  geometry = MIOpenConvolutionGeometry{};
  geometry.spatialDims = region.spatial;
  const int first = channelsFirst ? 2 : 1;
  for (int i = 0; i < region.spatial; ++i) {
    // windowPadBase(i), not padsBegin[i] (ADR-0159): the
    // SYMMETRIC pad windowPadAdapter's own front/trailing bake assumes this geometry applies. The
    // two coincide for the pre-existing asymmetric-SAME trailing-remainder shape (padsBegin <=
    // padsEnd, so windowPadBase == padsBegin and `extra` below comes out identical to before);
    // CAUSAL (padsBegin > padsEnd) needs windowPadBase == padsEnd (typically 0) so this geometry
    // does not ALSO re-apply the front deficit windowPadAdapter already baked into `input`'s own
    // enlarged buffer as a second, redundant symmetric pad.
    const LongType base = region.windowPadBase(i);
    const LongType in = input->sizeAt(first + i);
    const LongType out = outputOrGradO->sizeAt(first + i);
    const LongType extra =
        miopenConvTrailingInputPadding(in, out, region.kernel[i], region.strides[i], base, region.dilations[i]);
    if (extra < 0) return false;
    geometry.stride[i] = region.strides[i];
    geometry.pad[i] = base;
    geometry.dilation[i] = region.dilations[i];
    geometry.inputPadding[i] = extra;
  }
  // Depthwise (ADR-0159 gap G19): `groups` is `windowWeights()`'s own contract (the
  // weights' iC extent for a grouped row, 1 otherwise -- RowDispatch.h's doc comment), threaded
  // straight into `convolution.groups` (miopenUtils.h ~451), MIOpen's own grouped-convolution
  // descriptor field. The default (1) keeps every existing non-grouped call site unchanged.
  geometry.groups = groups;
  return true;
}

// `windowWeights`' permutation (empty = identity) IS the weightsOrder miopenConvolutionForwardNd/
// BackwardNd already accept directly (MIOpenOperand stages the weights through that order), so
// -- unlike CudnnConvolutionPrimitive, which declines a non-canonical weight layout outright --
// this row supports every weight layout windowWeights can resolve.
std::vector<LongType> miopenConvWeightsOrder(const kernelspec::WindowWeights& ww, int rank) {
  if (!ww.permutation.empty()) return std::vector<LongType>(ww.permutation.begin(), ww.permutation.end());
  std::vector<LongType> identity(static_cast<size_t>(rank));
  for (int i = 0; i < rank; ++i) identity[static_cast<size_t>(i)] = i;
  return identity;
}

// DECONV_GEMM_COL2IM(_BP) (ADR-0159 gap G19): MIOpen has no deconvolution primitive,
// so deconv2d's own forward is serviced by miopenConvolutionBackwardNd (backward-data) with the
// data roles swapped -- the same trick CudnnConvolutionPrimitive::runDeconvForward uses for
// cudnnConvolutionBackwardData, see that function's doc comment in cudnnPrimitives.cu/.h for the
// full reasoning (filter dims [iC, oC, k...], windowWeights() already baking any wFormat into
// that order for a DECONV region with no separate adapter). `miopenConvGeometryFromRegion`'s own
// (input, outputOrGradO) argument order always means (the geometrically larger/regular-direction
// "input" side, the smaller "output" side) regardless of forward/backward -- for deconv that is
// (deconv's own OUTPUT, deconv's own INPUT), the opposite of every non-deconv call site in this
// file, matching onednnConvolution.cpp's buildConvGeometry's own `deconv` bool swap.
bool isDeconvExpansion(kernelspec::ConvolutionExpansion e) {
  return e == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM ||
         e == kernelspec::ConvolutionExpansion::DECONV_GEMM_COL2IM_BP;
}

// Vendor-authoritative BFLOAT16 admission for convolution (ADR-0159 Section B6):
// miopen_bridge::convolutionSolverUsable's non-executing miopenConvolution*GetSolutionCount query
// against the EXACT descriptors run() would build (same weightsOrder/weightsDims computation as
// MiopenConvolutionPrimitive::run(), same geometry) -- MIOpen's own solver database is the single
// admission predicate for this dtype, not a hardcoded exclusion. `x`/`w`/`outputOrGradO` are read
// only for shape/device/stream, never their buffers.
bool miopenConvBflat16Usable(NDArray* x, NDArray* w, NDArray* outputOrGradO, const kernelspec::WindowWeights& ww,
                             const MIOpenConvolutionGeometry& geometry, bool channelsFirst,
                             miopen_bridge::ConvolutionDirection direction) {
  const auto order = miopenChannelsFirstOrder(x->rankOf(), channelsFirst);
  const miopen_bridge::TensorND inputTensor = miopenPackedTensor(BFLOAT16, miopenOrderedDims(x, order));
  const std::vector<LongType> weightsOrder = miopenConvWeightsOrder(ww, w->rankOf());
  const miopen_bridge::TensorND weightsTensor = miopenPackedTensor(BFLOAT16, miopenOrderedDims(w, weightsOrder));
  const miopen_bridge::TensorND outputTensor = miopenPackedTensor(BFLOAT16, miopenOrderedDims(outputOrGradO, order));
  const miopen_bridge::ConvolutionND convolution = miopenConvolutionDescriptor(geometry);
  LaunchContext* context = x->getContext();
  return miopen_bridge::convolutionSolverUsable(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                direction, inputTensor, weightsTensor, outputTensor, convolution);
}

// Vendor-authoritative DOUBLE admission for convolution, the identical probe as
// miopenConvBflat16Usable above (same miopen_bridge::convolutionSolverUsable
// non-executing miopenConvolution*GetSolutionCount query) against DOUBLE-dtype descriptors:
// MIOpen's own solver database decides whether a usable DOUBLE solution exists for this exact
// shape/geometry, not a hardcoded allow/deny. DOUBLE is "partially supported" per the installed
// miopen.h's own miopenDataType_t doc comment, so this probe -- not a source-level assumption --
// is the only correct admission predicate for it, exactly like BFLOAT16.
bool miopenConvDoubleUsable(NDArray* x, NDArray* w, NDArray* outputOrGradO, const kernelspec::WindowWeights& ww,
                            const MIOpenConvolutionGeometry& geometry, bool channelsFirst,
                            miopen_bridge::ConvolutionDirection direction) {
  const auto order = miopenChannelsFirstOrder(x->rankOf(), channelsFirst);
  const miopen_bridge::TensorND inputTensor = miopenPackedTensor(DOUBLE, miopenOrderedDims(x, order));
  const std::vector<LongType> weightsOrder = miopenConvWeightsOrder(ww, w->rankOf());
  const miopen_bridge::TensorND weightsTensor = miopenPackedTensor(DOUBLE, miopenOrderedDims(w, weightsOrder));
  const miopen_bridge::TensorND outputTensor = miopenPackedTensor(DOUBLE, miopenOrderedDims(outputOrGradO, order));
  const miopen_bridge::ConvolutionND convolution = miopenConvolutionDescriptor(geometry);
  LaunchContext* context = x->getContext();
  return miopen_bridge::convolutionSolverUsable(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                direction, inputTensor, weightsTensor, outputTensor, convolution);
}
}  // namespace

std::string MiopenConvolutionPrimitive::capability(const kernelspec::ResolvedProgramCall& call,
                                                    const std::vector<NDArray*>& inputs,
                                                    const std::vector<NDArray*>& outputs,
                                                    kernelspec::DelegationCallState& state) const {
  const kernelspec::WindowRegion& region = windowRegion(call, state);
  const std::string roleRejection = miopenConvRoleRejection(region);
  if (!roleRejection.empty()) return roleRejection;
  NDArray* x = roleInput(inputs, region.roles[0]);
  NDArray* w = roleInput(inputs, region.roles[1]);
  if (x == nullptr || x->isEmpty() || w == nullptr || w->isEmpty())
    return "MIOpen CONVOLUTION: missing data/weights operand";
  if (x->rankOf() != region.spatial + 2 || w->rankOf() != region.spatial + 2)
    return "MIOpen CONVOLUTION operand rank disagrees with the window region's spatial rank";

  std::vector<LongType> weightShape(static_cast<size_t>(w->rankOf()));
  for (int i = 0; i < w->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = w->sizeAt(i);
  const kernelspec::WindowWeights ww = kernelspec::windowWeights(region, weightShape, region.depthMultiplier != 0);
  if (!ww.reason.empty()) return ww.reason;
  if (region.depthMultiplier != 0) {
    const int channelAxis = region.channelsFirst ? 1 : x->rankOf() - 1;
    const LongType iC = x->sizeAt(channelAxis);
    if (outputs.size() > 0 && outputs[0] != nullptr &&
        outputs[0]->sizeAt(region.channelsFirst ? 1 : outputs[0]->rankOf() - 1) != iC * region.depthMultiplier)
      return "MIOpen CONVOLUTION depthwise needs output channels == input channels * depth multiplier";
  }

  const bool deconv = isDeconvExpansion(region.expansion);
  if (deconv && region.spatial != 2)
    return "MIOpen DECONV is scoped to spatial rank 2 this pass";
  MIOpenConvolutionGeometry geometry;
  if (region.forwardOnly()) {
    if (outputs.size() != 1 || outputs[0] == nullptr) return "MIOpen CONVOLUTION forward needs exactly one result";
    NDArray* z = outputs[0];
    if (z->rankOf() != region.spatial + 2)
      return "MIOpen CONVOLUTION output rank disagrees with the window region's spatial rank";
    const bool geometryOk = deconv ? miopenConvGeometryFromRegion(region, z, x, region.channelsFirst, geometry,
                                                                   ww.groups)
                                   : miopenConvGeometryFromRegion(region, x, z, region.channelsFirst, geometry,
                                                                   ww.groups);
    if (!geometryOk)
      return "MIOpen CONVOLUTION geometry is not expressible (trailing input extension has no solution)";
    // A forward convolution's bias is a second operation over the output: miopenConvolutionForwardBias
    // after miopenConvolutionForward, or a broadcast add after the deconvolution's backward-data call.
    // Neither is one vendor call for the op, so a biased call runs natively.
    if (region.roles.size() > 2 && region.roles[2] >= 0)
      return "MIOpen CONVOLUTION forward bias is a second operation over the output, not part of one vendor call";
    std::vector<NDArray*> operands = {x, w, z};
    // DECONV forward runs as conv BACKWARD_DATA with the data roles swapped (z plays the
    // forward-pass "input" role, x plays "gradO" -- runMiopenDeconvForward's own doc comment
    // below; `geometry` above was already built with that same swap). BFLOAT16/DOUBLE are now
    // probed for deconv too, through that exact role mapping and direction, instead of being
    // unconditionally excluded: convolutionSolverUsable's own contract is that its three tensors
    // always carry the FORWARD-pass roles regardless of `direction` (its doc comment in
    // miopenBridge.h), so deconv's role-swapped (z, w, x) triple is exactly as valid a probe
    // input as plain conv's (x, w, z) one -- only the direction enum differs.
    NDArray* probeInput = deconv ? z : x;
    NDArray* probeOutput = deconv ? x : z;
    const miopen_bridge::ConvolutionDirection probeDirection = deconv
        ? miopen_bridge::ConvolutionDirection::BACKWARD_DATA
        : miopen_bridge::ConvolutionDirection::FORWARD;
    const std::string operandRejection =
        miopenOperandRejection("MIOpen convolution", operands, MiopenFamily::CONVOLUTION);
    if (!operandRejection.empty()) return operandRejection;
    // BFLOAT16/DOUBLE are only admitted when MIOpen's own solver database reports a usable
    // solution for this exact shape/geometry/direction (miopenConvBflat16Usable/
    // miopenConvDoubleUsable above) -- FLOAT32/HALF are unconditionally admitted above and never
    // reach either probe, zero behavior change for them.
    if (x->dataType() == BFLOAT16 &&
        !miopenConvBflat16Usable(probeInput, w, probeOutput, ww, geometry, region.channelsFirst, probeDirection))
      return "MIOpen CONVOLUTION: MIOpen's solver database has no usable BFLOAT16 forward solution for this shape";
    if (x->dataType() == DOUBLE &&
        !miopenConvDoubleUsable(probeInput, w, probeOutput, ww, geometry, region.channelsFirst, probeDirection))
      return "MIOpen CONVOLUTION: MIOpen's solver database has no usable DOUBLE forward solution for this shape";
    return "";
  }

  if (region.extended.size() < 6) return "MIOpen CONVOLUTION backward region has incomplete extended roles";
  NDArray* gradO = roleInput(inputs, region.extended[1]);
  if (gradO == nullptr || gradO->isEmpty()) return "MIOpen CONVOLUTION backward has no upstream gradient (gradO)";
  if (gradO->rankOf() != region.spatial + 2)
    return "MIOpen CONVOLUTION gradO rank disagrees with the window region's spatial rank";
  NDArray* gradI = roleOutput(outputs, region.extended[2]);
  NDArray* gradW = roleOutput(outputs, region.extended[3]);
  NDArray* gradB = roleOutput(outputs, region.extended[5]);
  if (gradI == nullptr && gradW == nullptr) return "MIOpen CONVOLUTION backward names no gradient output";
  if (gradI != nullptr && gradI->rankOf() != region.spatial + 2)
    return "MIOpen CONVOLUTION gradI rank disagrees with the window region's spatial rank";
  if (gradW != nullptr && gradW->rankOf() != region.spatial + 2)
    return "MIOpen CONVOLUTION gradW rank disagrees with the window region's spatial rank";
  const bool backwardGeometryOk = deconv ? miopenConvGeometryFromRegion(region, gradO, x, region.channelsFirst,
                                                                        geometry, ww.groups)
                                         : miopenConvGeometryFromRegion(region, x, gradO, region.channelsFirst,
                                                                        geometry, ww.groups);
  if (!backwardGeometryOk)
    return "MIOpen CONVOLUTION geometry is not expressible (trailing input extension has no solution)";
  std::vector<NDArray*> operands = {x, w, gradO};
  if (gradI != nullptr) operands.push_back(gradI);
  if (gradW != nullptr) operands.push_back(gradW);
  if (gradB != nullptr) operands.push_back(gradB);
  // DECONV backward decomposes into three calls (runMiopenDeconvBackward's own doc comment
  // below): gradI = a plain FORWARD conv of gradO (gradO plays the forward-pass "input" role, x
  // plays the forward "output" role -- gradI has x's shape); gradW = BACKWARD_WEIGHTS with the
  // same (gradO, x) role pair; gradB shares gradW's entry point/geometry (it is requested from
  // the SAME miopenConvolutionBackwardNd call family, only asking for a different output), so it
  // is gated on the identical BACKWARD_WEIGHTS probe rather than a fourth, un-probeable shape.
  // `backwardGeometryOk` above already built `geometry` with this exact (gradO, x) role swap for
  // deconv, so `bwInput`/`bwOutput` below just name the two NDArrays convolutionSolverUsable's
  // own forward-pass-role contract (see the forward branch's comment above) expects, for deconv
  // and plain conv alike -- only the probed direction differs per gradient.
  NDArray* bwInput = deconv ? gradO : x;
  NDArray* bwOutput = deconv ? x : gradO;
  const miopen_bridge::ConvolutionDirection gradIDirection = deconv
      ? miopen_bridge::ConvolutionDirection::FORWARD
      : miopen_bridge::ConvolutionDirection::BACKWARD_DATA;
  const std::string operandRejection =
      miopenOperandRejection("MIOpen convolution_bp", operands, MiopenFamily::CONVOLUTION);
  if (!operandRejection.empty()) return operandRejection;
  if (x->dataType() == BFLOAT16) {
    if (gradI != nullptr && !miopenConvBflat16Usable(bwInput, w, bwOutput, ww, geometry, region.channelsFirst,
                                                      gradIDirection))
      return "MIOpen CONVOLUTION backward: MIOpen's solver database has no usable BFLOAT16 solution for gradI";
    if ((gradW != nullptr || gradB != nullptr) &&
        !miopenConvBflat16Usable(bwInput, w, bwOutput, ww, geometry, region.channelsFirst,
                                 miopen_bridge::ConvolutionDirection::BACKWARD_WEIGHTS))
      return "MIOpen CONVOLUTION backward: MIOpen's solver database has no usable BFLOAT16 solution for gradW/gradB";
  }
  if (x->dataType() == DOUBLE) {
    if (gradI != nullptr && !miopenConvDoubleUsable(bwInput, w, bwOutput, ww, geometry, region.channelsFirst,
                                                     gradIDirection))
      return "MIOpen CONVOLUTION backward: MIOpen's solver database has no usable DOUBLE solution for gradI";
    if ((gradW != nullptr || gradB != nullptr) &&
        !miopenConvDoubleUsable(bwInput, w, bwOutput, ww, geometry, region.channelsFirst,
                                miopen_bridge::ConvolutionDirection::BACKWARD_WEIGHTS))
      return "MIOpen CONVOLUTION backward: MIOpen's solver database has no usable DOUBLE solution for gradW/gradB";
  }
  return "";
}

namespace {
Status runMiopenConvolutionBackward(const kernelspec::WindowRegion& region, const std::vector<NDArray*>& inputs,
                                    const std::vector<NDArray*>& outputs, NDArray* input, NDArray* weights,
                                    const std::vector<LongType>& weightsOrder,
                                    const std::vector<LongType>& weightsDims, bool isNCX, LongType groups) {
  NDArray* gradO = roleInput(inputs, region.extended[1]);
  NDArray* gradI = roleOutput(outputs, region.extended[2]);
  NDArray* gradW = roleOutput(outputs, region.extended[3]);
  NDArray* gradB = roleOutput(outputs, region.extended[5]);
  MIOpenConvolutionGeometry geometry;
  if (!miopenConvGeometryFromRegion(region, input, gradO, isNCX, geometry, groups))
    throw std::runtime_error("MIOpen CONVOLUTION run: geometry not expressible (CHECK must admit the call first)");
  miopenConvolutionBackwardNd(input->getContext(), input, weights, gradO, gradI, gradW, gradB, isNCX, weightsOrder,
                              weightsDims, geometry, "miopen convolution backwardNd");
  return Status::OK;
}

// Forward: one miopenConvolutionForward over the packed operands (capability() declines a bias).
Status runMiopenConvolutionForward(const kernelspec::WindowRegion& region, NDArray* input, NDArray* weights,
                                   NDArray* output, const std::vector<LongType>& weightsOrder,
                                   const std::vector<LongType>& weightsDims, bool isNCX, LongType groups) {
  MIOpenConvolutionGeometry geometry;
  if (!miopenConvGeometryFromRegion(region, input, output, isNCX, geometry, groups))
    throw std::runtime_error("MIOpen CONVOLUTION run: geometry not expressible (CHECK must admit the call first)");
  miopenConvolutionForwardNd(input->getContext(), input, weights, output, isNCX, weightsOrder, weightsDims, geometry,
                             "miopen convolution forwardNd");
  return Status::OK;
}
// DECONV_GEMM_COL2IM forward: deconv2d's own op, serviced by miopenConvolutionBackwardNd
// (backward-data) with the data roles swapped -- `output` plays the "input" shape-template AND
// the real write target (gradI), `input`(deconv's real x) plays "gradO". miopenBridge.cpp's
// runConvolutionBackward never dereferences the `input` data pointer in the gradInput-only branch
// (only gradOutput/weights are read there -- verified against miopenBridge.cpp's
// miopenConvolutionBackwardData call, which passes gradOutputDescriptor/gradOutput and
// weightsDescriptor/weights but inputDescriptor/gradInput only as the destination), so aliasing
// `output` into both roles is safe: its own buffer is never read before this call writes it.
// A bias is never applied here: capability() declines a biased deconvolution forward.
Status runMiopenDeconvForward(const kernelspec::WindowRegion& region, const std::vector<NDArray*>& outputs,
                              NDArray* input, NDArray* weights, const std::vector<LongType>& weightsOrder,
                              const std::vector<LongType>& weightsDims, bool isNCX) {
  NDArray* output = outputs[0];
  MIOpenConvolutionGeometry geometry;
  if (!miopenConvGeometryFromRegion(region, /*input=*/output, /*outputOrGradO=*/input, isNCX, geometry,
                                    /*groups=*/1))
    throw std::runtime_error("MIOpen DECONV run: geometry not expressible (CHECK must admit the call first)");
  miopenConvolutionBackwardNd(input->getContext(), /*input=*/output, weights, /*gradO=*/input, /*gradI=*/output,
                              /*gradW=*/nullptr, /*gradB=*/nullptr, isNCX, weightsOrder, weightsDims, geometry,
                              "miopen deconv forward (backwardData)");
  return Status::OK;
}

// DECONV_GEMM_COL2IM_BP backward: deconv2d_bp, ported from the deleted deconv2d.cu's
// deconv2dBpCUDNN decomposition (cudnnPrimitives.cu's runDeconvBackward doc comment has the full
// derivation) -- three separate calls, none of which share a consistent single role mapping:
// gradI = miopenConvolutionForwardNd(input=gradO, weights, output=gradI) (a plain FORWARD conv of
// gradO, not a backward call at all); gradW = miopenConvolutionBackwardNd with ONLY gradW
// requested, input=gradO (backward-filter's "x" operand), gradO=deconv's real x (backward-
// filter's "dy" operand); gradB = miopenConvolutionBackwardNd with ONLY gradB requested, gradO=
// the REAL upstream gradO (reduced over its own channels directly, unlike gradW's call above).
Status runMiopenDeconvBackward(const kernelspec::WindowRegion& region, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs, NDArray* input, NDArray* weights,
                               const std::vector<LongType>& weightsOrder, const std::vector<LongType>& weightsDims,
                               bool isNCX) {
  NDArray* gradO = roleInput(inputs, region.extended[1]);
  NDArray* gradI = roleOutput(outputs, region.extended[2]);
  NDArray* gradW = roleOutput(outputs, region.extended[3]);
  NDArray* gradB = roleOutput(outputs, region.extended[5]);

  MIOpenConvolutionGeometry geometry;
  if (!miopenConvGeometryFromRegion(region, /*input=*/gradO, /*outputOrGradO=*/input, isNCX, geometry, /*groups=*/1))
    throw std::runtime_error("MIOpen DECONV run: geometry not expressible (CHECK must admit the call first)");

  if (gradI != nullptr)
    miopenConvolutionForwardNd(gradO->getContext(), /*input=*/gradO, weights, /*output=*/gradI, isNCX, weightsOrder,
                               weightsDims, geometry, "miopen deconv gradI (forwardNd)");
  if (gradW != nullptr)
    miopenConvolutionBackwardNd(gradO->getContext(), /*input=*/gradO, weights, /*gradO=*/input, /*gradI=*/nullptr,
                                /*gradW=*/gradW, /*gradB=*/nullptr, isNCX, weightsOrder, weightsDims, geometry,
                                "miopen deconv gradW (backwardWeights)");
  if (gradB != nullptr)
    miopenConvolutionBackwardNd(gradO->getContext(), /*input=*/gradO, weights, /*gradO=*/gradO, /*gradI=*/nullptr,
                                /*gradW=*/nullptr, /*gradB=*/gradB, isNCX, weightsOrder, weightsDims, geometry,
                                "miopen deconv gradB (backwardBias)");
  return Status::OK;
}
}  // namespace

Status MiopenConvolutionPrimitive::run(const kernelspec::ResolvedProgramCall& call,
                                       const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
                                       kernelspec::DelegationCallState& state) {
  const kernelspec::WindowRegion& region = windowRegion(call, state);
  if (!region.ok()) throw std::runtime_error("MIOpen CONVOLUTION run: " + region.reason);
  NDArray* input = roleInput(inputs, region.roles[0]);
  NDArray* weights = roleInput(inputs, region.roles[1]);
  const bool isNCX = region.channelsFirst;

  std::vector<LongType> weightShape(static_cast<size_t>(weights->rankOf()));
  for (int i = 0; i < weights->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = weights->sizeAt(i);
  const kernelspec::WindowWeights ww = kernelspec::windowWeights(region, weightShape, region.depthMultiplier != 0);
  const std::vector<LongType> weightsOrder = miopenConvWeightsOrder(ww, weights->rankOf());
  const std::vector<LongType> weightsDims = miopenOrderedDims(weights, weightsOrder);

  if (isDeconvExpansion(region.expansion))
    return region.forwardOnly()
               ? runMiopenDeconvForward(region, outputs, input, weights, weightsOrder, weightsDims, isNCX)
               : runMiopenDeconvBackward(region, inputs, outputs, input, weights, weightsOrder, weightsDims, isNCX);

  if (region.forwardOnly())
    return runMiopenConvolutionForward(region, input, weights, outputs[0], weightsOrder, weightsDims, isNCX,
                                       ww.groups);
  return runMiopenConvolutionBackward(region, inputs, outputs, input, weights, weightsOrder, weightsDims, isNCX,
                                      ww.groups);
}

//////////////////////////////////////////////////////////////////////////
// ── DENSE_RECURRENCE/1: lstmLayer and gru (ADR-0159 §3k) ────────────────
// Native references: helpers/impl/lstmLayer.cpp (gate order i, f, g, o) and helpers/impl/gru.cpp
// (gate order r, u, c). With sigmoid gates, tanh cell/output activations and no peepholes the
// native lstmLayer is MIOpen's miopenLSTM with the input-GEMM biases = native b and the hidden-GEMM
// biases zero; with linearBeforeReset the native gru is miopenGRU
//   z = sigmoid(W_z x + bW_z + R_z h + bR_z), r = sigmoid(W_r x + bW_r + R_r h + bR_r),
//   c = tanh(W_c x + bW_c + r * (R_c h + bR_c)), h' = (1 - z) * c + z * h
// with bR_z = bR_r = 0 and bR_c = bRc (the cuDNN primitive's mapping; MIOpen's GRU is cuDNN's).
// Every weight matrix MIOpen stores is a dense row-major [hiddenSize, inner] block -- PROVEN per
// shape by miopen_bridge::rnnParameterLayout in capability(), not assumed -- so a transposed
// c-order copy of Wx / Wr (Wh) hands each gate over as one contiguous row block.
//
// Sequence lengths: MIOpen's padded sequence tensors take them as a host array (the bridge's
// miopenSetRNNDataSeqTensorDescriptor), so seqLen is a value-baked input, read only through the
// central gates (miopenRnnHostSeqLengths below) -- never a device -> host sync. Native runs each
// sample over [0, length) (lstmLayer's backward direction from length - 1), zeroes the per-step
// outputs past the length, and zeroes a zero-length sample's final states. A zero length is declined:
// MIOpen documents no empty-sequence contract for its sequence descriptors. A length below the
// sequence length is declined whenever the per-step output is returned: MIOpen writes none of the
// rows past a sample's length, and clearing them after the vendor call would edit the vendor's result.
namespace {

bool miopenRnnBind(const std::vector<NDArray*>& arrays, int role, NDArray*& slot) {
  if (role < 0) return true;
  if (static_cast<size_t>(role) >= arrays.size() || arrays[static_cast<size_t>(role)] == nullptr) return false;
  slot = arrays[static_cast<size_t>(role)];
  return true;
}

// dense row-major in its own axis order (nullptr: absent, nothing to check)
bool miopenRnnDense(NDArray* array) {
  return array == nullptr || miopenPackedInOrder(array, miopenIdentityOrder(array->rankOf()));
}

// The per-sample lengths as the host array the bridge's sequence descriptors take. The central
// value-read gates already ran on the call before capability() (DelegationBackend.cpp): the host
// copy is current (valueBakedDeviceResidentRejection), and under a capture whose replay never
// re-runs this host code (MiopenVendorPrimitive::replaysWithoutHostRerun) the plan proved the
// lengths stable (valueBakedReplayRejection). hostCurrentValues is re-asked so this reader can
// never read stale host bits even if reached on its own. Empty on success, else the reason.
// `perStepOutput`: the call returns the per-step output y. Native zeroes y past a sample's length and
// MIOpen writes none of those rows (miopenSetRNNDataSeqTensorDescriptor's paddingMarker is unused), so a
// shorter sample is declined rather than cleared after the vendor call.
std::string miopenRnnHostSeqLengths(const kernelspec::ResolvedProgramCall& call, int seqLenInput, NDArray* seqLen,
                                    LongType sL, LongType bS, bool perStepOutput, std::vector<int>& lengths) {
  lengths.clear();
  if (seqLen == nullptr || seqLenInput < 0) return "the call has no sequence-length operand";
  if (!kernelspec::isValueBakedInput(call, seqLenInput))
    return "the sequence-length operand is not a value-baked input of the resolved call";
  if (!kernelspec::hostCurrentValues(seqLen)) return "the sequence lengths are not readable on the host without a device sync";
  if (seqLen->lengthOf() != bS) return "the sequence lengths must hold one length per sample";
  lengths.resize(static_cast<size_t>(bS));
  for (LongType e = 0; e < bS; ++e) {
    const LongType length = seqLen->e<LongType>(e);
    if (length < 1 || length > sL) {
      lengths.clear();
      return "sequence length " + std::to_string(length) + " of sample " + std::to_string(e) + " is outside [1, " +
             std::to_string(sL) + "] (MIOpen has no empty-sequence contract)";
    }
    lengths[static_cast<size_t>(e)] = static_cast<int>(length);
  }
  if (perStepOutput && std::any_of(lengths.begin(), lengths.end(), [sL](int length) { return length < sL; })) {
    lengths.clear();
    return "MIOpen does not write the per-step outputs past a sample's length, where native zeroes them";
  }
  return "";
}

// MIOpen's gate layouts for the shared kernelspec::packDenseRecurrence* helpers. Every MIOpen
// matrix is a dense row-major [hiddenSize, inner] block (GATE_ROWS): packed Wx / Wr (Wh) put
// MIOpen paramID s of direction d at the contiguous row block (d*G + s) * nOut. Hidden-GEMM matrices
// are paramIDs G..2G-1 in the same order. The DOUBLE bias holds the input-GEMM biases in blocks
// 0..G-1 and the hidden-GEMM biases in blocks G..2G-1 of each direction.
//   LSTM paramIDs (input, forget, output, new memory) = native (i, f, o, g): {0, 1, 3, 2}; hidden
//     biases zero.
//   GRU paramIDs (update, reset, new memory) = native (u, r, c): {1, 0, 2}; bRc is the new-memory
//     hidden bias (zero when absent).
//   TANH cell: one gate; the split [2*nU] b gives the input and hidden biases.
const kernelspec::DenseRecurrenceGateLayout& miopenLstmGateLayout() {
  static const kernelspec::DenseRecurrenceGateLayout layout{
      {0, 1, 3, 2}, kernelspec::DenseRecurrenceMatrixOrientation::GATE_ROWS, kernelspec::DenseRecurrenceBiasLayout::DOUBLE};
  return layout;
}

const kernelspec::DenseRecurrenceGateLayout& miopenGruGateLayout() {
  static const kernelspec::DenseRecurrenceGateLayout layout{
      {1, 0, 2}, kernelspec::DenseRecurrenceMatrixOrientation::GATE_ROWS, kernelspec::DenseRecurrenceBiasLayout::DOUBLE};
  return layout;
}

const kernelspec::DenseRecurrenceGateLayout& miopenElmanGateLayout() {
  static const kernelspec::DenseRecurrenceGateLayout layout{
      {0}, kernelspec::DenseRecurrenceMatrixOrientation::GATE_ROWS, kernelspec::DenseRecurrenceBiasLayout::DOUBLE};
  return layout;
}

miopen_bridge::RnnShape miopenRnnShape(miopen_bridge::RnnCell cell, DataType dataType, bool batchMajor, LongType sL,
                                       LongType bS, LongType nIn, LongType nOut, bool bidirectional) {
  miopen_bridge::RnnShape shape{};
  shape.cell = cell;
  shape.dataType = miopenBridgeDataType(dataType);
  shape.layout = batchMajor ? miopen_bridge::RnnLayout::BATCH_MAJOR : miopen_bridge::RnnLayout::SEQUENCE_MAJOR;
  shape.maxSequenceLength = static_cast<int>(sL);
  shape.batch = static_cast<int>(bS);
  shape.inputSize = static_cast<int>(nIn);
  shape.hiddenSize = static_cast<int>(nOut);
  shape.bidirectional = bidirectional;
  return shape;
}

std::string miopenRnnLayoutRejection(const miopen_bridge::RnnShape& shape) {
  if (miopen_bridge::rnnParameterLayout(shape) == 0) return "";
  return std::string("MIOpen RNN parameters are not the packed row-major layout this primitive fills: ") +
         miopen_bridge::lastError();
}

const uint8_t* miopenRnnBytes(NDArray* array) {
  return array != nullptr ? reinterpret_cast<const uint8_t*>(array->specialBuffer()) : nullptr;
}


struct MiopenLstmOperands {
  NDArray *x = nullptr, *Wx = nullptr, *Wr = nullptr, *b = nullptr, *seqLen = nullptr, *hI = nullptr, *cI = nullptr,
          *Wp = nullptr;
  NDArray *h = nullptr, *hL = nullptr, *cL = nullptr;
};

std::string miopenLstmOperands(const kernelspec::DenseRecurrenceRegion& region, const std::vector<NDArray*>& inputs,
                               const std::vector<NDArray*>& outputs, MiopenLstmOperands& o) {
  if (region.xInput < 0 || region.wxInput < 0 || region.whInput < 0)
    return "the lstmLayer region names no x / Wx / Wr operand";
  if (!miopenRnnBind(inputs, region.xInput, o.x) || !miopenRnnBind(inputs, region.wxInput, o.Wx) ||
      !miopenRnnBind(inputs, region.whInput, o.Wr) || !miopenRnnBind(inputs, region.bInput, o.b) ||
      !miopenRnnBind(inputs, region.seqLenInput, o.seqLen) || !miopenRnnBind(inputs, region.hIInput, o.hI) ||
      !miopenRnnBind(inputs, region.cIInput, o.cI) || !miopenRnnBind(inputs, region.wpInput, o.Wp) ||
      !miopenRnnBind(outputs, region.hOutput, o.h) || !miopenRnnBind(outputs, region.hLOutput, o.hL) ||
      !miopenRnnBind(outputs, region.cLOutput, o.cL))
    return "an lstmLayer operand role lies outside the call";
  return "";
}

// The dense-recurrence region this call decodes to, decoded once per call through `state`
// (capability() and run() of the lstmLayer, gru and Elman RNN primitives all read it).
const kernelspec::DenseRecurrenceRegion& denseRecurrenceRegion(const kernelspec::ResolvedProgramCall& call,
                                                               kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const kernelspec::ResolvedProgramCall& c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class MiopenLstmLayerPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.lstm_layer"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  // Admits only what run() computes exactly like the native lstmLayer: sigmoid gates, tanh cell and
  // output activations, no peepholes, no cell clipping (MIOpen's RNN descriptor has none);
  // dataFormat 0 ([sL, bS, nIn]) or 1 ([bS, sL, nIn]); directionMode 0 (forward) or 3
  // (bidirectional concat: y = [fwd | bwd], states [2, bS, nOut]); the native shape contract;
  // FLOAT32 throughout; x, b, states and outputs dense row-major; sequence lengths in [1, sL]
  // through the central value-read gates; and MIOpen's own parameter layout for this shape proven
  // to be the packed row-major one run() fills.
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::DenseRecurrenceRegion& region = denseRecurrenceRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::LSTM_LAYER) return "not an lstmLayer region";
    MiopenLstmOperands o;
    std::string reason = miopenLstmOperands(region, inputs, outputs, o);
    if (!reason.empty()) return reason;

    const int dataFormat = static_cast<int>(region.dataFormat);
    const int directionMode = static_cast<int>(region.direction);
    constexpr int sigmoidAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID);
    constexpr int tanhAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH);
    if (region.gateAct != sigmoidAct || region.cellAct != tanhAct || region.outAct != tanhAct)
      return "MIOpen LSTM requires a sigmoid gate activation and tanh cell/output activations";
    if (o.Wp != nullptr) return "MIOpen LSTM has no peephole connections";
    if (region.clipValue != 0) return "MIOpen LSTM has no cell clipping";
    if (directionMode != 0 && directionMode != 3) return "MIOpen LSTM admits directionMode 0 or 3 only";
    if (dataFormat != 0 && dataFormat != 1) return "MIOpen LSTM admits dataFormat 0 or 1 only";
    if (o.h == nullptr && o.hL == nullptr && o.cL == nullptr) return "the call requests no output";

    NDArray *x = o.x, *Wx = o.Wx, *Wr = o.Wr;
    if (x->isEmpty()) return "x is empty";
    if (x->rankOf() != 3) return "x must be rank 3";
    if (Wx->rankOf() < 1) return "Wx must have rank >= 1";
    const bool bidirectional = directionMode == 3;
    const LongType numDirections = bidirectional ? 2 : 1;
    const LongType sL = x->sizeAt(dataFormat);
    const LongType bS = dataFormat == 1 ? x->sizeAt(0) : x->sizeAt(1);
    const LongType nIn = x->sizeAt(2);
    const LongType nOut = Wx->sizeAt(-1) / 4;

    std::vector<LongType> wxShape, wrShape, bShape, stateShape;
    if (bidirectional) {
      wxShape = {2, nIn, 4 * nOut};
      wrShape = {2, nOut, 4 * nOut};
      bShape = {2, 4 * nOut};
      stateShape = {2, bS, nOut};
    } else {
      wxShape = {nIn, 4 * nOut};
      wrShape = {nOut, 4 * nOut};
      bShape = {4 * nOut};
      stateShape = {bS, nOut};
    }
    const std::vector<LongType> hShape = dataFormat == 0 ? std::vector<LongType>{sL, bS, numDirections * nOut}
                                                         : std::vector<LongType>{bS, sL, numDirections * nOut};
    const std::vector<LongType> seqLenShape = {bS};
    const auto shapeIs = [](NDArray* a, const std::vector<LongType>& shape) {
      return a == nullptr || a->isSameShape(shape);
    };

    std::vector<NDArray*> typed = {x, Wx, Wr};
    for (NDArray* optional : {o.b, o.hI, o.cI, o.h, o.hL, o.cL})
      if (optional != nullptr) typed.push_back(optional);
    reason = miopenOperandRejection("MIOpen lstmLayer", typed, MiopenFamily::DENSE_RECURRENCE);
    if (!reason.empty()) return reason;
    if (o.seqLen != nullptr && !DataTypeUtils::isZ(o.seqLen->dataType())) return "sequence lengths must be integers";
    if (!(nOut >= 1 && Wx->sizeAt(-1) == 4 * nOut)) return "Wx's last axis must be 4*nOut";
    if (!Wx->isSameShape(wxShape)) return "Wx has the wrong shape";
    if (!Wr->isSameShape(wrShape)) return "Wr has the wrong shape";
    if (!shapeIs(o.b, bShape)) return "b has the wrong shape";
    if (!shapeIs(o.seqLen, seqLenShape)) return "seqLen has the wrong shape";
    if (!shapeIs(o.hI, stateShape)) return "hI has the wrong shape";
    if (!shapeIs(o.cI, stateShape)) return "cI has the wrong shape";
    if (!shapeIs(o.h, hShape)) return "h has the wrong shape";
    if (!shapeIs(o.hL, stateShape)) return "hL has the wrong shape";
    if (!shapeIs(o.cL, stateShape)) return "cL has the wrong shape";
    for (NDArray* array : {x, Wx, Wr, o.b, o.hI, o.cI, o.h, o.hL, o.cL})
      if (!miopenArrayAddressable(array)) return "an lstmLayer array does not fit MIOpen's int descriptors";
    if (!(miopenFitsInt(sL) && miopenFitsInt(bS) && miopenFitsInt(nIn) && miopenFitsInt(numDirections * nOut)))
      return "a dimension does not fit MIOpen's int descriptors";
    for (NDArray* array : {x, o.b, o.hI, o.cI, o.h, o.hL, o.cL})
      if (!miopenRnnDense(array)) return "x, b, the states and the outputs must be dense row-major";

    if (o.seqLen != nullptr) {
      std::vector<int> lengths;
      reason = miopenRnnHostSeqLengths(call, region.seqLenInput, o.seqLen, sL, bS, o.h != nullptr, lengths);
      if (!reason.empty()) return reason;
    }
    return miopenRnnLayoutRejection(miopenRnnShape(miopen_bridge::RnnCell::LSTM, x->dataType(), dataFormat == 1, sL,
                                                   bS, nIn, nOut, bidirectional));
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    const kernelspec::DenseRecurrenceRegion& region = denseRecurrenceRegion(call, state);
    if (!region.ok()) throw std::runtime_error("MIOpen lstmLayer run: " + region.reason);
    MiopenLstmOperands o;
    const std::string bound = miopenLstmOperands(region, inputs, outputs, o);
    if (!bound.empty()) throw std::runtime_error("MIOpen lstmLayer run: " + bound);

    NDArray *x = o.x, *Wx = o.Wx, *Wr = o.Wr, *b = o.b, *hI = o.hI, *cI = o.cI;
    NDArray *h = o.h, *hL = o.hL, *cL = o.cL;
    const int dataFormat = static_cast<int>(region.dataFormat);
    const bool bidirectional = static_cast<int>(region.direction) == 3;
    const int numDirections = bidirectional ? 2 : 1;
    const LongType sL = x->sizeAt(dataFormat);
    const LongType bS = dataFormat == 1 ? x->sizeAt(0) : x->sizeAt(1);
    const LongType nIn = x->sizeAt(2);
    const LongType nOut = Wx->sizeAt(-1) / 4;

    std::vector<int> lengths;
    if (o.seqLen != nullptr) {
      const std::string why =
          miopenRnnHostSeqLengths(call, region.seqLenInput, o.seqLen, sL, bS, h != nullptr, lengths);
      if (!why.empty()) throw std::runtime_error("MIOpen lstmLayer run: " + why);
    }

    auto* context = x->getContext();
    NDArray::prepareSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI});
    NDArray* WxP = kernelspec::packDenseRecurrenceWeights(Wx, miopenLstmGateLayout());
    NDArray* WrP = kernelspec::packDenseRecurrenceWeights(Wr, miopenLstmGateLayout());
    NDArray* biasP = kernelspec::packDenseRecurrenceBias(
        b, nullptr, Wx, kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::LSTM_LAYER, false),
        miopenLstmGateLayout());

    miopen_bridge::RnnForwardCall rnn{};
    rnn.shape =
        miopenRnnShape(miopen_bridge::RnnCell::LSTM, x->dataType(), dataFormat == 1, sL, bS, nIn, nOut, bidirectional);
    rnn.sequenceLengths = o.seqLen != nullptr ? lengths.data() : nullptr;
    const size_t elementSize = static_cast<size_t>(x->sizeOfT());
    const uint8_t* wx = miopenRnnBytes(WxP);
    const uint8_t* wr = miopenRnnBytes(WrP);
    const uint8_t* bias = miopenRnnBytes(biasP);
    for (int d = 0; d < numDirections; ++d) {
      for (int s = 0; s < 4; ++s) {
        const size_t gateRow = static_cast<size_t>(d) * 4 + static_cast<size_t>(s);
        const size_t biasRow = static_cast<size_t>(d) * 8 + static_cast<size_t>(s);
        rnn.matrices[d][s] = wx + gateRow * static_cast<size_t>(nOut * nIn) * elementSize;
        rnn.matrices[d][4 + s] = wr + gateRow * static_cast<size_t>(nOut * nOut) * elementSize;
        rnn.biases[d][s] = bias + biasRow * static_cast<size_t>(nOut) * elementSize;
        rnn.biases[d][4 + s] = bias + (biasRow + 4) * static_cast<size_t>(nOut) * elementSize;
      }
    }
    rnn.x = x->specialBuffer();
    rnn.hx = hI != nullptr ? hI->specialBuffer() : nullptr;
    rnn.cx = cI != nullptr ? cI->specialBuffer() : nullptr;
    rnn.y = h != nullptr ? h->specialBuffer() : nullptr;
    rnn.hy = hL != nullptr ? hL->specialBuffer() : nullptr;
    rnn.cy = cL != nullptr ? cL->specialBuffer() : nullptr;
    const auto status = miopen_bridge::rnnForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                  rnn, vendorCaptureActive(context));
    NDArray::registerSpecialUse({h, hL, cL}, {x, Wx, Wr, b, hI, cI, WxP, WrP, biasP});
    delete WxP;
    delete WrP;
    delete biasP;
    checkMIOpenBridge(status, "rnnForward(lstmLayer)");
    return Status::OK;
  }
};

struct MiopenGruOperands {
  NDArray *x = nullptr, *hI = nullptr, *Wx = nullptr, *Wh = nullptr, *b = nullptr, *bRc = nullptr, *seqLen = nullptr;
  NDArray* h = nullptr;
};

std::string miopenGruOperands(const kernelspec::DenseRecurrenceRegion& region, const std::vector<NDArray*>& inputs,
                              const std::vector<NDArray*>& outputs, MiopenGruOperands& o) {
  if (region.xInput < 0 || region.hIInput < 0 || region.wxInput < 0 || region.whInput < 0 || region.bInput < 0 ||
      region.hOutput < 0)
    return "the gru region names no x / hI / Wx / Wh / b operand or no h output";
  if (!miopenRnnBind(inputs, region.xInput, o.x) || !miopenRnnBind(inputs, region.hIInput, o.hI) ||
      !miopenRnnBind(inputs, region.wxInput, o.Wx) || !miopenRnnBind(inputs, region.whInput, o.Wh) ||
      !miopenRnnBind(inputs, region.bInput, o.b) || !miopenRnnBind(inputs, region.bRcInput, o.bRc) ||
      !miopenRnnBind(inputs, region.seqLenInput, o.seqLen) || !miopenRnnBind(outputs, region.hOutput, o.h))
    return "a gru operand role lies outside the call";
  return "";
}

class MiopenGruPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.gru"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  // Admits only what run() computes exactly like the native gru: sigmoid gates and a tanh
  // candidate, no clip, linearBeforeReset (MIOpen's GRU, like cuDNN's, has no reset-before-linear
  // form); x [time, bS, nIn], hI [bS, nOut], Wx [nIn, 3nOut], Wh [nOut, 3nOut], b [3nOut], optional
  // bRc [nOut], h [time, bS, nOut]; FLOAT32 throughout; x, hI, b, bRc and h dense row-major;
  // sequence lengths in [1, time] through the central value-read gates; and MIOpen's own parameter
  // layout for this shape proven to be the packed row-major one run() fills.
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::DenseRecurrenceRegion& region = denseRecurrenceRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::GRU) return "not a gru region";
    MiopenGruOperands o;
    std::string reason = miopenGruOperands(region, inputs, outputs, o);
    if (!reason.empty()) return reason;
    constexpr int sigmoidAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID);
    constexpr int tanhAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH);
    if (region.gateAct != sigmoidAct || region.cellAct != tanhAct)
      return "MIOpen GRU requires sigmoid gate and tanh candidate activations";
    if (region.clipValue >= 0.0) return "MIOpen GRU has no clip parameter";
    if (!region.linearBeforeReset) return "MIOpen has no reset-before-linear GRU";

    NDArray *x = o.x, *hI = o.hI, *Wx = o.Wx, *Wh = o.Wh, *b = o.b, *bRc = o.bRc, *h = o.h;
    if (x->isEmpty()) return "x is empty";
    if (hI->isEmpty()) return "hI is empty";
    if (x->rankOf() != 3) return "x must be rank 3";
    if (hI->rankOf() != 2) return "hI must be rank 2";
    const LongType time = x->sizeAt(0);
    const LongType bS = x->sizeAt(1);
    const LongType nIn = x->sizeAt(2);
    const LongType nOut = hI->sizeAt(1);
    if (nOut < 1) return "nOut must be positive";
    if (!hI->isSameShape(std::vector<LongType>{bS, nOut})) return "hI has the wrong shape";
    if (!Wx->isSameShape(std::vector<LongType>{nIn, 3 * nOut})) return "Wx has the wrong shape";
    if (!Wh->isSameShape(std::vector<LongType>{nOut, 3 * nOut})) return "Wh has the wrong shape";
    if (!b->isSameShape(std::vector<LongType>{3 * nOut})) return "b has the wrong shape";
    if (bRc != nullptr && !bRc->isSameShape(std::vector<LongType>{nOut})) return "bRc has the wrong shape";
    if (!h->isSameShape(std::vector<LongType>{time, bS, nOut})) return "h has the wrong shape";
    if (o.seqLen != nullptr && !o.seqLen->isSameShape(std::vector<LongType>{bS})) return "seqLen has the wrong shape";
    if (o.seqLen != nullptr && !DataTypeUtils::isZ(o.seqLen->dataType())) return "sequence lengths must be integers";

    std::vector<NDArray*> typed = {x, hI, Wx, Wh, b, h};
    if (bRc != nullptr) typed.push_back(bRc);
    reason = miopenOperandRejection("MIOpen gru", typed, MiopenFamily::DENSE_RECURRENCE);
    if (!reason.empty()) return reason;
    for (NDArray* array : {x, hI, Wx, Wh, b, bRc, h})
      if (!miopenArrayAddressable(array)) return "a gru array does not fit MIOpen's int descriptors";
    if (!(miopenFitsInt(time) && miopenFitsInt(bS) && miopenFitsInt(nIn) && miopenFitsInt(nOut)))
      return "a dimension does not fit MIOpen's int descriptors";
    for (NDArray* array : {x, hI, b, bRc, h})
      if (!miopenRnnDense(array)) return "x, hI, b, bRc and h must be dense row-major";

    if (o.seqLen != nullptr) {
      std::vector<int> lengths;
      reason = miopenRnnHostSeqLengths(call, region.seqLenInput, o.seqLen, time, bS, h != nullptr, lengths);
      if (!reason.empty()) return reason;
    }
    return miopenRnnLayoutRejection(
        miopenRnnShape(miopen_bridge::RnnCell::GRU, x->dataType(), false, time, bS, nIn, nOut, false));
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    const kernelspec::DenseRecurrenceRegion& region = denseRecurrenceRegion(call, state);
    if (!region.ok()) throw std::runtime_error("MIOpen gru run: " + region.reason);
    MiopenGruOperands o;
    const std::string bound = miopenGruOperands(region, inputs, outputs, o);
    if (!bound.empty()) throw std::runtime_error("MIOpen gru run: " + bound);

    NDArray *x = o.x, *hI = o.hI, *Wx = o.Wx, *Wh = o.Wh, *b = o.b, *bRc = o.bRc, *h = o.h;
    const LongType time = x->sizeAt(0);
    const LongType bS = x->sizeAt(1);
    const LongType nIn = x->sizeAt(2);
    const LongType nOut = hI->sizeAt(1);

    std::vector<int> lengths;
    if (o.seqLen != nullptr) {
      const std::string why =
          miopenRnnHostSeqLengths(call, region.seqLenInput, o.seqLen, time, bS, h != nullptr, lengths);
      if (!why.empty()) throw std::runtime_error("MIOpen gru run: " + why);
    }

    auto* context = x->getContext();
    NDArray::prepareSpecialUse({h}, {x, hI, Wx, Wh, b, bRc});
    NDArray* WxP = kernelspec::packDenseRecurrenceWeights(Wx, miopenGruGateLayout());
    NDArray* WhP = kernelspec::packDenseRecurrenceWeights(Wh, miopenGruGateLayout());
    // bR of the new-memory paramID = bRc (zero when absent); the other hidden biases are zero.
    NDArray* biasP = kernelspec::packDenseRecurrenceBias(
        b, bRc, Wx, kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::GRU, false),
        miopenGruGateLayout());

    miopen_bridge::RnnForwardCall rnn{};
    rnn.shape = miopenRnnShape(miopen_bridge::RnnCell::GRU, x->dataType(), false, time, bS, nIn, nOut, false);
    rnn.sequenceLengths = o.seqLen != nullptr ? lengths.data() : nullptr;
    const size_t elementSize = static_cast<size_t>(x->sizeOfT());
    const uint8_t* wx = miopenRnnBytes(WxP);
    const uint8_t* wh = miopenRnnBytes(WhP);
    const uint8_t* bias = miopenRnnBytes(biasP);
    for (int s = 0; s < 3; ++s) {
      rnn.matrices[0][s] = wx + static_cast<size_t>(s) * static_cast<size_t>(nOut * nIn) * elementSize;
      rnn.matrices[0][3 + s] = wh + static_cast<size_t>(s) * static_cast<size_t>(nOut * nOut) * elementSize;
      rnn.biases[0][s] = bias + static_cast<size_t>(s) * static_cast<size_t>(nOut) * elementSize;
      rnn.biases[0][3 + s] = bias + static_cast<size_t>(3 + s) * static_cast<size_t>(nOut) * elementSize;
    }
    rnn.x = x->specialBuffer();
    rnn.hx = hI->specialBuffer();
    rnn.y = h->specialBuffer();
    const auto status = miopen_bridge::rnnForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                  rnn, vendorCaptureActive(context));
    NDArray::registerSpecialUse({h}, {x, hI, Wx, Wh, b, bRc, WxP, WhP, biasP});
    delete WxP;
    delete WhP;
    delete biasP;
    checkMIOpenBridge(status, "rnnForward(gru)");
    return Status::OK;
  }
};

struct MiopenElmanOperands {
  NDArray *x = nullptr, *Wx = nullptr, *Wh = nullptr, *b = nullptr, *h0 = nullptr, *maxTimeStep = nullptr;
  NDArray *h = nullptr, *hFinal = nullptr;
};

std::string miopenElmanOperands(const kernelspec::DenseRecurrenceRegion& region, const std::vector<NDArray*>& inputs,
                                const std::vector<NDArray*>& outputs, MiopenElmanOperands& o) {
  if (region.xInput < 0 || region.wxInput < 0 || region.whInput < 0 || region.bInput < 0)
    return "the Elman rnn region names no x / Wx / Wh / b operand";
  if (region.hOutput < 0 || region.hLOutput < 0) return "the Elman rnn region names no h / hFinal output";
  if (region.cIInput >= 0 || region.bRcInput >= 0 || region.wpInput >= 0 || region.cLOutput >= 0)
    return "the Elman rnn region carries an LSTM/GRU-only role";
  if (!miopenRnnBind(inputs, region.xInput, o.x) || !miopenRnnBind(inputs, region.wxInput, o.Wx) ||
      !miopenRnnBind(inputs, region.whInput, o.Wh) || !miopenRnnBind(inputs, region.bInput, o.b) ||
      !miopenRnnBind(inputs, region.hIInput, o.h0) || !miopenRnnBind(inputs, region.seqLenInput, o.maxTimeStep) ||
      !miopenRnnBind(outputs, region.hOutput, o.h) || !miopenRnnBind(outputs, region.hLOutput, o.hFinal))
    return "an Elman rnn operand role lies outside the call";
  return "";
}

// static_rnn / dynamic_rnn: native rnnCell h_t = tanh(x_t Wx + b[0:nU] + h_{t-1} Wh + b[nU:2nU]) is
// MIOpen's miopenRNNTANH cell, paramID 0 = the input GEMM (Wx^T, bias b[0:nU]) and 1 = the hidden
// GEMM (Wh^T, bias b[nU:2nU]). maxTimeStep is the per-sample sequence length and hy is the last valid
// step's state (native's hFinal = h[maxTimeStep - 1]). A zero length is declined
// (miopenRnnHostSeqLengths): native then leaves hFinal at h0 or zero, a row fix-up MIOpen does not
// perform. A length below the sequence length is declined too: native's h_t = 0 for t >= maxTimeStep,
// rows MIOpen does not write.
class MiopenElmanRnnPrimitive final : public MiopenStatefulVendorPrimitive {
 public:
  const char* name() const override { return "miopen.elman_rnn"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  // Admits only what run() computes exactly like the native rnnTimeLoop: the ELMAN_RNN region (tanh
  // cell, forward, the split [2*nU] bias), dataFormat TNS ([time, bS, nIn]) or NTS ([bS, time, nIn]);
  // the native shape contract including Wx[0] == nIn; FLOAT32 throughout; x, b, h0, h and hFinal dense
  // row-major; maxTimeStep a [bS] integer or float vector (native reads e<int>) whose values lie in
  // [1, time] through the central value-read gates; and MIOpen's own parameter layout for this shape
  // proven to be the packed row-major one run() fills.
  std::string capability(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::DenseRecurrenceRegion& region = denseRecurrenceRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::ELMAN_RNN) return "not an Elman rnn region";
    if (!region.splitBias) return "MIOpen's RNN cell needs the split [2*nU] Elman bias";
    constexpr int tanhAct = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH);
    if (region.cellAct != tanhAct) return "MIOpen miopenRNNTANH requires the tanh cell";
    if (region.direction != kernelspec::DenseRecurrenceDirection::FORWARD)
      return "MIOpen Elman rnn admits the forward direction only";
    const bool timeMajor = region.dataFormat == kernelspec::DenseRecurrenceDataFormat::TNS;
    if (!timeMajor && region.dataFormat != kernelspec::DenseRecurrenceDataFormat::NTS)
      return "MIOpen Elman rnn admits the TNS or NTS layout only";
    MiopenElmanOperands o;
    std::string reason = miopenElmanOperands(region, inputs, outputs, o);
    if (!reason.empty()) return reason;

    NDArray *x = o.x, *Wx = o.Wx, *Wh = o.Wh, *b = o.b, *h0 = o.h0, *h = o.h, *hFinal = o.hFinal;
    if (x->isEmpty()) return "x is empty";
    if (x->rankOf() != 3) return "x must be rank 3";
    if (Wx->rankOf() != 2) return "Wx must be rank 2";
    const LongType time = timeMajor ? x->sizeAt(0) : x->sizeAt(1);
    const LongType bS = timeMajor ? x->sizeAt(1) : x->sizeAt(0);
    const LongType nIn = x->sizeAt(2);
    const LongType nU = Wx->sizeAt(1);
    if (nU < 1) return "the number of units must be positive";
    const std::vector<LongType> hShape =
        timeMajor ? std::vector<LongType>{time, bS, nU} : std::vector<LongType>{bS, time, nU};
    const std::vector<LongType> stateShape = {bS, nU};
    if (Wx->sizeAt(0) != nIn) return "Wx's first axis must be nIn";
    if (!Wh->isSameShape(std::vector<LongType>{nU, nU})) return "Wh has the wrong shape";
    if (!b->isSameShape(std::vector<LongType>{2 * nU})) return "b has the wrong shape";
    if (h0 != nullptr && !h0->isSameShape(stateShape)) return "h0 has the wrong shape";
    if (!h->isSameShape(hShape)) return "h has the wrong shape";
    if (!hFinal->isSameShape(stateShape)) return "hFinal has the wrong shape";

    std::vector<NDArray*> typed = {x, Wx, Wh, b, h, hFinal};
    if (h0 != nullptr) typed.push_back(h0);
    reason = miopenOperandRejection("MIOpen elman_rnn", typed, MiopenFamily::DENSE_RECURRENCE);
    if (!reason.empty()) return reason;
    for (NDArray* array : {x, Wx, Wh, b, h0, h, hFinal})
      if (!miopenArrayAddressable(array)) return "an Elman rnn array does not fit MIOpen's int descriptors";
    if (!(miopenFitsInt(time) && miopenFitsInt(bS) && miopenFitsInt(nIn) && miopenFitsInt(nU)))
      return "a dimension does not fit MIOpen's int descriptors";
    for (NDArray* array : {x, b, h0, h, hFinal})
      if (!miopenRnnDense(array)) return "x, b, h0, h and hFinal must be dense row-major";

    if (o.maxTimeStep != nullptr) {
      const DataType lengthType = o.maxTimeStep->dataType();
      if (!(DataTypeUtils::isZ(lengthType) || DataTypeUtils::isR(lengthType)))
        return "maxTimeStep must be an integer or float vector";
      if (!o.maxTimeStep->isSameShape(std::vector<LongType>{bS})) return "maxTimeStep has the wrong shape";
      std::vector<int> lengths;
      reason = miopenRnnHostSeqLengths(call, region.seqLenInput, o.maxTimeStep, time, bS, true, lengths);
      if (!reason.empty()) return reason;
    }
    return miopenRnnLayoutRejection(
        miopenRnnShape(miopen_bridge::RnnCell::TANH, x->dataType(), !timeMajor, time, bS, nIn, nU, false));
  }

  Status run(const kernelspec::ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    const kernelspec::DenseRecurrenceRegion& region = denseRecurrenceRegion(call, state);
    if (!region.ok()) throw std::runtime_error("MIOpen elman rnn run: " + region.reason);
    MiopenElmanOperands o;
    const std::string bound = miopenElmanOperands(region, inputs, outputs, o);
    if (!bound.empty()) throw std::runtime_error("MIOpen elman rnn run: " + bound);

    NDArray *x = o.x, *Wx = o.Wx, *Wh = o.Wh, *b = o.b, *h0 = o.h0, *h = o.h, *hFinal = o.hFinal;
    const bool timeMajor = region.dataFormat == kernelspec::DenseRecurrenceDataFormat::TNS;
    const LongType time = timeMajor ? x->sizeAt(0) : x->sizeAt(1);
    const LongType bS = timeMajor ? x->sizeAt(1) : x->sizeAt(0);
    const LongType nIn = x->sizeAt(2);
    const LongType nU = Wx->sizeAt(1);

    std::vector<int> lengths;
    if (o.maxTimeStep != nullptr) {
      const std::string why =
          miopenRnnHostSeqLengths(call, region.seqLenInput, o.maxTimeStep, time, bS, true, lengths);
      if (!why.empty()) throw std::runtime_error("MIOpen elman rnn run: " + why);
    }

    auto* context = x->getContext();
    NDArray::prepareSpecialUse({h, hFinal}, {x, Wx, Wh, b, h0});
    NDArray* WxP = kernelspec::packDenseRecurrenceWeights(Wx, miopenElmanGateLayout());
    NDArray* WhP = kernelspec::packDenseRecurrenceWeights(Wh, miopenElmanGateLayout());
    NDArray* biasP = kernelspec::packDenseRecurrenceBias(
        b, nullptr, Wx,
        kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::ELMAN_RNN, region.splitBias),
        miopenElmanGateLayout());

    miopen_bridge::RnnForwardCall rnn{};
    rnn.shape = miopenRnnShape(miopen_bridge::RnnCell::TANH, x->dataType(), !timeMajor, time, bS, nIn, nU, false);
    rnn.sequenceLengths = o.maxTimeStep != nullptr ? lengths.data() : nullptr;
    const size_t elementSize = static_cast<size_t>(x->sizeOfT());
    const uint8_t* bias = miopenRnnBytes(biasP);
    rnn.matrices[0][0] = miopenRnnBytes(WxP);
    rnn.matrices[0][1] = miopenRnnBytes(WhP);
    rnn.biases[0][0] = bias;
    rnn.biases[0][1] = bias + static_cast<size_t>(nU) * elementSize;
    rnn.x = x->specialBuffer();
    rnn.hx = h0 != nullptr ? h0->specialBuffer() : nullptr;
    rnn.y = h->specialBuffer();
    rnn.hy = hFinal->specialBuffer();
    const auto status = miopen_bridge::rnnForward(context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)),
                                                  rnn, vendorCaptureActive(context));
    NDArray::registerSpecialUse({h, hFinal}, {x, Wx, Wh, b, h0, WxP, WhP, biasP});
    delete WxP;
    delete WhP;
    delete biasP;
    checkMIOpenBridge(status, "rnnForward(elman rnn)");
    return Status::OK;
  }
};

}  // namespace

kernelspec::VendorPrimitive& miopenLstmLayerPrimitive() {
  static MiopenLstmLayerPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& miopenGruPrimitive() {
  static MiopenGruPrimitive primitive;
  return primitive;
}

kernelspec::VendorPrimitive& miopenElmanRnnPrimitive() {
  static MiopenElmanRnnPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN
