/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef SD_MIOPEN_UTILS_H
#define SD_MIOPEN_UTILS_H

#include <system/common.h>

#if defined(HAVE_MIOPEN)

#include "miopenBridge.h"

#include <array/DataType.h>
#include <array/NDArray.h>
#include <cuda_runtime_api.h>
#include <execution/cuda/VendorDelegation.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/ConvolutionPadding.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/MiopenElements.h>
#include <graph/kernelspec/VendorActivationMap.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <execution/cuda/VendorCapture.h>
#include <system/RequirementsHelper.h>
#include <system/platform_boilerplate.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {

// No hand PLATFORM_IMPL helpers remain for MIOpen (ADR-0159). Every MIOpen-served op
// is a derived VendorPrimitive row in miopenOps.cpp's one registerDelegationBackendProvider list:
// ELEMENTWISE/1 (relu, relu6 via CLIPPEDRELU, sigmoid, tanh), NORM/1 (batchnorm, softmax,
// log_softmax, softmax_bp, log_softmax_bp), LRN, POOL/1 (avg/max pooling 2d/3d, forward and backward),
// CONVOLUTION/1 (conv2d, conv3dnew, depthwise_conv2d, deconv2d, forward and backward) and
// DENSE_RECURRENCE (lstm/gru/Elman). The 24 DECLARE_PLATFORM lines that stood here had lost their
// PLATFORM_IMPL/CHECK bodies in earlier passes and declared classes nothing defined or registered.
// softmax / log_softmax forward run on MIOpen (its non-finite-row difference from the central softmax
// policy is a parity tolerance), and elu / softplus have no row: MIOpen's naive exp(x) - 1 and log(1 + exp(x)) cannot match the
// native true expm1 / log1p forms near their small results.

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

// MIOpen's one storage table (kernelspec/MiopenElements.h, mirroring the
// cuDNN / oneDNN / ACL migrations of the same per-vendor switch). The former
// local switch mapped every unknown type through its own `default` throw;
// this preserves that -- an unmapped type is still declined, now via the one
// central map every eager MIOpen admission check (miopenOperandRejection
// below) also reads, never substituted.
inline miopen_bridge::DataType miopenBridgeDataType(DataType dataType) {
  miopen_bridge::DataType element = miopen_bridge::DataType::FLOAT32;
  if (!kernelspec::miopenMemoryStorage(dataType, element)) {
    const std::string message =
        "Unsupported data type for the ZLUDA MIOpen bridge: " +
        std::to_string(static_cast<int>(dataType));
    THROW_EXCEPTION(message.c_str());
  }
  return element;
}

inline bool isMIOpenSupportedType(DataType dataType) { return kernelspec::miopenStorageMapped(dataType); }

// MIOpen's ONE dtype table. kernelspec/MiopenElements.h says which DataTypes the bridge enum stores; this says
// which of them each MIOpen family computes. Every row registration (miopenOps.cpp) and every capability CHECK
// (miopenOperandRejection) reads its storage set from miopenFamilyStorage, so a row and the CHECK that gates it
// cannot disagree. Where cuDNN registers the same row (cudnn/cudnnUtils.h's CudnnFamily),
// the sets are stated side by side: this table is the ZLUDA/MIOpen counterpart of cudnnFamilyStorage. Accumulators
// come from the central policies (kernelspec::matmulGemmAccumulator for GEMM-lowered rows, kernelspec::
// floatAccumulatorOf for the rest), never from a literal next to the storage.
//
// Exclusions, stated once:
//  * DOUBLE is stored by POOLING and CONVOLUTION only: MIOpen's miopenDouble is "partially supported" (the installed
//    miopen.h), so those two families admit it per call against MIOpen's own solver database
//    (miopenPoolingDoubleUsable / miopenConvDoubleUsable) instead of assuming it. The activation, normalization and
//    index-reduction entry points have no DOUBLE path (miopenReduceTensor has no DOUBLE data type).
//  * POOLING is the set the pooling rows register; MiopenPoolingPrimitive::capability narrows it per pooling kind
//    (average pooling declines HALF; HALF and BFLOAT16 backward need non-overlapping windows) and probes BFLOAT16 and
//    DOUBLE, so a type added here registers rows that the capability declines until its per-kind case is stated there.
//  * BFLOAT16 is stored by every family but DENSE_RECURRENCE and INDEX_REDUCE.
//    POOLING and CONVOLUTION probe it per call (miopenPoolingBflat16Usable / miopenConvBflat16Usable).
//  * DENSE_RECURRENCE is FLOAT32 only (MIOpen's RNN half path is not claimed), INDEX_REDUCE is FLOAT32 only
//    (the index rows' value type; miopenReduceTensor has no DOUBLE).
//  * LRN lists the forward and backward rows together; cuDNN's forward LRN omits HALF (cudnn/cudnnUtils.h states why).
enum class MiopenFamily : int {
  ACTIVATION = 0,       // miopenActivationForward (relu, clipped relu, logistic, tanh)
  ACTIVATION_GRADIENT,  // miopenActivationBackward (elu_bp)
  NORM,                 // batchnorm forward and backward, softmax_bp, log_softmax_bp
  LRN,                  // miopenLRNForward and miopenLRNBackward
  POOLING,              // miopenPoolingForward and miopenPoolingBackward
  CONVOLUTION,          // convolution, depthwise and transposed convolution, forward and backward
  DENSE_RECURRENCE,     // lstmLayer, gru, elman rnn
  INDEX_REDUCE,         // miopenReduceTensor with indices (argmax, argmin)
  COUNT
};

inline const std::vector<DataType>& miopenFamilyStorage(MiopenFamily family) {
  static const std::vector<DataType> tables[] = {
      /* ACTIVATION          */ {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
      /* ACTIVATION_GRADIENT */ {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
      /* NORM                */ {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
      /* LRN                 */ {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16},
      /* POOLING             */ {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE},
      /* CONVOLUTION         */ {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16, DataType::DOUBLE},
      /* DENSE_RECURRENCE    */ {DataType::FLOAT32},
      /* INDEX_REDUCE        */ {DataType::FLOAT32},
  };
  static_assert(sizeof(tables) / sizeof(tables[0]) == static_cast<size_t>(MiopenFamily::COUNT),
                "every MiopenFamily needs exactly one storage list");
  const size_t index = static_cast<size_t>(family);
  if (index >= static_cast<size_t>(MiopenFamily::COUNT)) THROW_EXCEPTION("MIOpen dtype table: unknown family");
  return tables[index];
}

inline miopen_bridge::Tensor4D miopenTensor4D(
    DataType dataType, int n, int c, int h, int w) {
  return {miopenBridgeDataType(dataType), n, c, h, w};
}

// The bridge's status, bound to the shared vendor status rule
// (execution/cuda/VendorDelegation.h): 0 is success, the bridge's last error
// text describes a failure.
inline void checkMIOpenBridge(int status, const char* operation) {
  throwIfVendorFailed(status, 0, "ZLUDA MIOpen bridge", nullptr, operation,
                      [](int) { return miopen_bridge::lastError(); });
}

// The stream a MIOpen call is enqueued on is the shared vendorOpStream
// (execution/cuda/VendorDelegation.h: the capture stream under CUDA-graph
// capture, else the op's LaunchContext stream); this only translates that
// cudart handle into the bridge's opaque handle. The bridge cannot see CUDA
// types (CUDA and AMD HIP declarations never share a translation unit), but no
// conversion is needed: ZLUDA represents a CUstream, and therefore the cudart
// cudaStream_t, with the underlying hipStream_t (see ZludaHipMemoryBridge.h).
// MIOpen therefore runs on the same stream as the ND4J kernels around it and
// stream order replaces any host sync, exactly as with the cuDNN helpers.
//
// cudaStreamLegacy is a cudart sentinel, not a ZLUDA stream handle; HIP's
// null stream carries the same legacy-default semantics, so it maps to null.
// cudaStreamPerThread (0x2) is passed through: HIP's hipStreamPerThread is the
// same sentinel value.
inline void* miopenBridgeStream(cudaStream_t stream) {
  if (stream == cudaStreamLegacy) stream = nullptr;
  return static_cast<void*>(stream);
}

// The central vendor operand admission for MIOpen's eager helpers
// (kernelspec/VendorAdmission.h, kernelspec/MiopenElements.h): non-null,
// non-empty, one dtype in `miopenFamilyStorage(family)` that
// the MIOpen bridge enum stores, explicit non-negative strides with no zero
// stride on a size>1 axis, every dim / stride representable as int32
// (MIOpen's tensor descriptor fields are `int`). "" when admitted, otherwise
// the first reason -- called from a CHECK the same way
// onednnUtils::operandRejection / armOperandRejection are.
//
// Does not replace miopenArrayAddressable / miopenPackedInOrder /
// MIOpenOperand below: those stage an arbitrary real layout through a packed
// device copy, so conv2d/conv3dnew/depthwise_conv2d and pooling apply no
// layout admission at all to the operands they stage (a stride this would
// decline is still handled correctly by the staging copy; declining it here
// would only cost the MIOpen path, never correctness). This wrapper is for
// the Tensor4D-only eager helpers (activation, softmax, batchnorm) that read
// or write the caller's buffer directly and therefore need the view itself
// to be representable, and for the dtype portion of the staged convolution
// helpers' admission (miopenConvolutionOperandsUsable below).
inline std::string miopenOperandRejection(const char* consumer, std::initializer_list<NDArray*> operands,
                                          MiopenFamily family) {
  kernelspec::VendorOperandRule rule = kernelspec::miopenOperandRule(consumer);
  rule.computeTypes = miopenFamilyStorage(family);
  return kernelspec::vendorOperandRejection(rule, operands);
}
inline std::string miopenOperandRejection(const char* consumer, const std::vector<NDArray*>& operands,
                                          MiopenFamily family) {
  kernelspec::VendorOperandRule rule = kernelspec::miopenOperandRule(consumer);
  rule.computeTypes = miopenFamilyStorage(family);
  return kernelspec::vendorOperandRejection(rule, operands);
}

//////////////////////////////////////////////////////////////////////////
// N-d helpers shared by the convolution and pooling helpers.
//
// MIOpen receives every operand as one packed C-order tensor in N, C,
// spatial... order. An ND4J array already laid out that way (any view whose
// strides are exactly the packed strides of that axis order) is handed over
// in place; any other layout (NHWC/NDHWC, F order, offset or stepped views,
// permuted weights) is staged through a packed device copy made on the ND4J
// stream. Staging is an exact element copy, so every layout computes the same
// values; MIOpen's pooling and convolution kernels are not relied on to honor
// arbitrary strides.

inline bool miopenFitsInt(LongType value) {
  return value >= 0 && value <= static_cast<LongType>(std::numeric_limits<int>::max());
}

// Every array MIOpen sees must be non-empty with an element count (and
// therefore every packed stride) representable as int.
inline bool miopenArrayAddressable(NDArray* array) {
  return array == nullptr || (!array->isEmpty() && array->lengthOf() > 0 &&
                              miopenFitsInt(array->lengthOf()));
}

// Array axes listed in N, C, spatial... order.
inline std::vector<LongType> miopenChannelsFirstOrder(int rank, bool channelsFirst) {
  std::vector<LongType> order(static_cast<size_t>(rank));
  for (int i = 0; i < rank; ++i) order[i] = i;
  if (!channelsFirst && rank > 2) {
    order[1] = rank - 1;
    for (int i = 2; i < rank; ++i) order[i] = i - 1;
  }
  return order;
}

inline std::vector<LongType> miopenIdentityOrder(int rank) {
  return miopenChannelsFirstOrder(rank, true);
}

// True when the array, read with its axes in `order`, is one packed C-order
// block starting at specialBuffer() (unit axes may carry any stride).
inline bool miopenPackedInOrder(NDArray* array, const std::vector<LongType>& order) {
  LongType expected = 1;
  for (int i = static_cast<int>(order.size()) - 1; i >= 0; --i) {
    const LongType size = array->sizeAt(order[i]);
    if (size == 1) continue;
    if (array->strideAt(order[i]) != expected) return false;
    expected *= size;
  }
  return true;
}

inline miopen_bridge::TensorND miopenPackedTensor(DataType dataType,
                                                  const std::vector<LongType>& dims) {
  if (dims.size() < 3 || dims.size() > static_cast<size_t>(miopen_bridge::kMaxTensorRank)) {
    THROW_EXCEPTION("MIOpen tensor: rank must be between 3 and 5");
  }
  miopen_bridge::TensorND tensor{};
  tensor.dataType = miopenBridgeDataType(dataType);
  tensor.rank = static_cast<int>(dims.size());
  LongType stride = 1;
  for (int i = tensor.rank - 1; i >= 0; --i) {
    if (dims[i] < 1 || !miopenFitsInt(dims[i]) || !miopenFitsInt(stride)) {
      THROW_EXCEPTION("MIOpen tensor: dimensions or strides do not fit int");
    }
    tensor.dims[i] = static_cast<int>(dims[i]);
    tensor.strides[i] = static_cast<int>(stride);
    stride *= dims[i];
  }
  return tensor;
}

// One ND4J array presented to MIOpen as a packed tensor whose axes are the
// array's axes in `order`. trailingPadding (per entry of `order`) appends zero
// elements at the end of an axis: a READ operand is copied into the leading
// window of a zero-filled buffer, a WRITE operand's leading window is copied
// back. Callers run NDArray::prepareSpecialUse on the arrays before building
// operands and registerSpecialUse after MIOpen returns.
//
// Staging lifetime: staging copies, MIOpen and write-back are all enqueued on
// the op stream, and the bridge returns before its kernels finish, so a
// staging buffer is released while MIOpen may still read or write it. That
// release is safe because ND4J device frees are themselves ordered behind the
// GPU work: with the ZLUDA HIP memory bridge (HAVE_ZLUDA_HIP_MEMORY_BRIDGE,
// set whenever ZludaConfiguration.cmake finds the HIP runtime) the buffer goes
// back through cudaFree, which ZLUDA implements with hipFree and which
// completes outstanding device work before releasing; otherwise CudaMemoryPool
// uses cudaFreeAsync on the op stream or defers a direct allocation's free
// behind an event recorded on it (deferDirectFree).
class MIOpenOperand {
 public:
  enum class Access { READ, WRITE, WRITE_ZEROED };

  MIOpenOperand(NDArray* array, std::vector<LongType> order, Access access,
                std::vector<LongType> trailingPadding = {})
      : _array(array), _order(std::move(order)), _padding(std::move(trailingPadding)), _access(access) {
    if (_padding.empty()) _padding.assign(_order.size(), 0);
    if (_padding.size() != _order.size() || static_cast<int>(_order.size()) != array->rankOf()) {
      THROW_EXCEPTION("MIOpen operand: axis order/padding does not match the array rank");
    }
    _dims.resize(_order.size());
    for (size_t i = 0; i < _order.size(); ++i) {
      _dims[i] = array->sizeAt(_order[i]) + _padding[i];
      if (_padding[i] != 0) _padded = true;
    }
    if (!_padded && miopenPackedInOrder(array, _order)) return;

    _staging = std::make_unique<NDArray>('c', _dims, array->dataType(), array->getContext());
    NDArray::prepareSpecialUse({_staging.get()}, {});
    if (_access == Access::READ) {
      if (_padded) _staging->nullify();
      auto source = arrayView();
      if (_padded) {
        auto window = stagingWindow();
        window->assign(source.get());
      } else {
        _staging->assign(source.get());
      }
    } else if (_access == Access::WRITE_ZEROED) {
      _staging->nullify();
    }
  }

  MIOpenOperand(const MIOpenOperand&) = delete;
  MIOpenOperand& operator=(const MIOpenOperand&) = delete;

  bool staged() const { return _staging != nullptr; }

  const std::vector<LongType>& dims() const { return _dims; }

  void* buffer() const { return _staging ? _staging->specialBuffer() : _array->specialBuffer(); }

  miopen_bridge::TensorND tensor() const { return miopenPackedTensor(_array->dataType(), _dims); }

  // The same packed buffer described with other dimensions of equal volume
  // (bias as [1, C, 1...], depthwise weights as [iC * mC, 1, kH, kW]).
  miopen_bridge::TensorND tensor(const std::vector<LongType>& descriptorDims) const {
    LongType volume = 1, descriptorVolume = 1;
    for (auto d : _dims) volume *= d;
    for (auto d : descriptorDims) descriptorVolume *= d;
    if (volume != descriptorVolume) {
      THROW_EXCEPTION("MIOpen operand: descriptor dimensions do not match the array volume");
    }
    return miopenPackedTensor(_array->dataType(), descriptorDims);
  }

  // MIOpen wrote the staging buffer on the device.
  void markWritten() {
    if (_staging) NDArray::registerSpecialUse({_staging.get()}, {});
  }

  // Scatter a staged result into the caller's array (its leading window when
  // padded). Enqueued on the op stream, so it runs after the MIOpen kernels
  // that wrote the staging buffer.
  void writeBack() {
    if (!_staging || _access == Access::READ) return;
    auto destination = arrayView();
    if (_padded) {
      auto window = stagingWindow();
      destination->assign(window.get());
    } else {
      destination->assign(_staging.get());
    }
  }

 private:
  std::unique_ptr<NDArray> arrayView() {
    std::vector<LongType> order = _order;
    return std::unique_ptr<NDArray>(_array->permute(order, false, false));
  }

  std::unique_ptr<NDArray> stagingWindow() {
    std::vector<LongType> ranges;
    ranges.reserve(_order.size() * 2);
    for (size_t i = 0; i < _order.size(); ++i) {
      ranges.push_back(0);
      ranges.push_back(_array->sizeAt(_order[i]));
    }
    return std::unique_ptr<NDArray>((*_staging)(ranges, true));
  }

  NDArray* _array;
  std::vector<LongType> _order;
  std::vector<LongType> _padding;
  std::vector<LongType> _dims;
  Access _access;
  bool _padded = false;
  std::unique_ptr<NDArray> _staging;
};

//////////////////////////////////////////////////////////////////////////
// Convolution geometry in MIOpen terms: symmetric padding `pad` plus
// `inputPadding` zero elements appended at the end of each input spatial
// dimension, which expresses ND4J's larger trailing (SAME) padding exactly.
struct MIOpenConvolutionGeometry {
  int spatialDims = 2;
  LongType stride[3] = {1, 1, 1};
  LongType pad[3] = {0, 0, 0};
  LongType dilation[3] = {1, 1, 1};
  LongType inputPadding[3] = {0, 0, 0};
  LongType groups = 1;
  // CAUSAL-only: the before-only pad already baked into the buffer by miopenCausalPrePad
  // before MIOpen ever sees it (see conv2dGeometry/depthwiseGeometry). Neither `pad` (0 for
  // causal, since MIOpen's symmetric descriptor pad is unused) nor `inputPadding` (0 for
  // causal, since the VALID-equivalent conv over the already-enlarged buffer needs no further
  // trailing extension) accounts for this size increase, so admission checks that reason about
  // the REAL buffer volume (miopenPaddedInputAddressable) must add it explicitly.
  LongType causalPrePad[3] = {0, 0, 0};
};

// ND4J computes out[o] = sum_k in[o * s - p + k * d] with out-of-range input
// reading zero, for whatever output extent the op allocated. MIOpen with
// symmetric padding p over an input zero-extended by `extra` produces
// floor((in + extra + 2p - eK) / s) + 1 outputs of exactly that sum. Returns
// the smallest extra >= 0 that makes MIOpen's extent equal `out`, or -1 when
// none exists (MIOpen would produce more outputs than ND4J allocated) or the
// geometry is invalid. Routed through kernelspec::ConvolutionPadding.h's shared
// convolutionEffectiveKernel/convolutionOutputSize (the same relation cuDNN's,
// oneDNN's and MPS's padding checks use) instead of a private copy of the arithmetic.
inline LongType miopenConvTrailingInputPadding(LongType in, LongType out, LongType k, LongType s,
                                               LongType p, LongType d) {
  if (in < 1 || out < 1 || k < 1 || s < 1 || d < 1 || p < 0) return -1;
  const LongType span = in + 2 * p - kernelspec::convolutionEffectiveKernel(k, d);
  const LongType extra = std::max<LongType>(0, (out - 1) * s - span);
  if (span + extra < 0 || kernelspec::convolutionOutputSize(in, p, p + extra, k, s, d) != out) return -1;
  return extra;
}

//////////////////////////////////////////////////////////////////////////
// miopenCausalPrePad (CAUSAL paddingMode 2's own front-pad bake) does not exist: repo-wide grep
// confirms it has no call sites at all (unlike cuDNN's own
// checkConv2dCUDNNPadCausal/checkConv2dCUDNNPadAsymmetric, which sconv2d.cu's
// grouped/depthwise hand path still calls directly and therefore keeps) --
// the comments in miopenOps.cpp referencing it predate this row's own
// windowPadAdapter binding and were never backed by an actual caller. Its
// functionality is now fully superseded for MiopenConvolutionPrimitive's
// CONVOLUTION/1 row by kernelspec::windowPadAdapter() (DelegationBackend.cpp,
// front/trailing extras from WindowRegion::windowPadFrontExtra/
// windowPadTrailingExtra) plus miopenConvGeometryFromRegion's own
// windowPadBase(i) pad argument, both of which now cover the CAUSAL shape
// (padsBegin > padsEnd) this function used to be the only path for.

inline bool miopenGeometryFitsInt(const MIOpenConvolutionGeometry& geometry) {
  for (int i = 0; i < geometry.spatialDims; ++i) {
    if (!miopenFitsInt(geometry.stride[i]) || !miopenFitsInt(geometry.pad[i]) ||
        !miopenFitsInt(geometry.dilation[i]) || !miopenFitsInt(geometry.inputPadding[i]))
      return false;
  }
  return miopenFitsInt(geometry.groups);
}

inline miopen_bridge::ConvolutionND miopenConvolutionDescriptor(const MIOpenConvolutionGeometry& geometry) {
  miopen_bridge::ConvolutionND convolution{};
  convolution.spatialDims = geometry.spatialDims;
  for (int i = 0; i < geometry.spatialDims; ++i) {
    convolution.pads[i] = static_cast<int>(geometry.pad[i]);
    convolution.strides[i] = static_cast<int>(geometry.stride[i]);
    convolution.dilations[i] = static_cast<int>(geometry.dilation[i]);
  }
  convolution.groups = static_cast<int>(geometry.groups);
  return convolution;
}

// Volume of the zero-extended input a geometry stages, for CHECK admission.
inline bool miopenPaddedInputAddressable(NDArray* input, bool channelsFirst,
                                         const MIOpenConvolutionGeometry& geometry) {
  const auto order = miopenChannelsFirstOrder(input->rankOf(), channelsFirst);
  LongType volume = 1;
  for (int i = 0; i < input->rankOf(); ++i) {
    LongType size = input->sizeAt(order[i]);
    // inputPadding is MIOpen's own trailing extension (0 for causal); causalPrePad is the
    // separate before-only enlargement miopenCausalPrePad bakes into the buffer up front
    // (0 for VALID/SAME). Both must be counted so this check reflects the buffer MIOpen
    // actually reads/writes, not just the caller's original, unenlarged NDArray.
    if (i >= 2) size += geometry.inputPadding[i - 2] + geometry.causalPrePad[i - 2];
    if (!miopenFitsInt(size)) return false;
    volume *= size;
    if (!miopenFitsInt(volume)) return false;
  }
  return true;
}

// The axes of `array` listed in `order`, as sizes (the packed block MIOpen sees).
inline std::vector<LongType> miopenOrderedDims(NDArray* array, const std::vector<LongType>& order) {
  std::vector<LongType> dims(order.size());
  for (size_t i = 0; i < order.size(); ++i) dims[i] = array->sizeAt(order[i]);
  return dims;
}

// Admission shared by the convolution helpers once an op has derived its
// geometry. outputOrGradO is the forward output or the backward gradO; the
// gradient arrays are null for the forward pass. geometryResolved reports
// that every spatial dimension produced a non-negative symmetric padding and
// trailing input extension reproducing the ND4J window positions.
//
// Data types: MiopenFamily::CONVOLUTION, every operand the same type. BFLOAT16 and
// DOUBLE still need MIOpen's per-call solver probe (miopenConvBflat16Usable /
// miopenConvDoubleUsable in miopenPrimitives.cpp, which
// MiopenConvolutionPrimitive::capability runs); this helper does not probe.
inline bool miopenConvolutionOperandsUsable(Requirements& req, int rank, bool channelsFirst, NDArray* input,
                                            NDArray* weights, NDArray* bias, NDArray* outputOrGradO,
                                            NDArray* gradI, NDArray* gradW, NDArray* gradB,
                                            const std::vector<LongType>& expectedWeightsShape,
                                            LongType outputChannels, bool geometryResolved,
                                            const MIOpenConvolutionGeometry& geometry) {
  if (!(req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), rank) &&
        req.expectEq(makeInfoVariable(weights->rankOf(), RANK_MSG_INPUT1), rank) &&
        req.expectEq(makeInfoVariable(outputOrGradO->rankOf(), "rank of output/gradO"), rank)))
    return false;

  // Central MIOpen operand admission (kernelspec/MiopenElements.h): the
  // MiopenFamily::CONVOLUTION storage set, one dtype shared by every present
  // operand. A stride this declines never
  // costs correctness: conv2d/conv3dnew/depthwise_conv2d always stage
  // through MIOpenOperand's packed device copy (miopenPackedInOrder), which
  // accepts any real layout; this only centralizes the dtype check formerly
  // duplicated here as its own switch-shaped membership test plus a manual
  // same-type loop.
  std::vector<NDArray*> dtypeOperands;
  for (auto* array : {input, weights, bias, outputOrGradO, gradI, gradW, gradB})
    if (array != nullptr) dtypeOperands.push_back(array);
  const std::string operands = miopenOperandRejection("MIOPEN CONVOLUTION", dtypeOperands, MiopenFamily::CONVOLUTION);
  req.expectTrue(makeInfoVariable(operands.empty(), "MIOPEN_OPERANDS"), operands.c_str());

  bool addressable = true;
  for (auto* array : {input, weights, bias, outputOrGradO, gradI, gradW, gradB})
    if (!miopenArrayAddressable(array)) addressable = false;
  req.expectTrue(makeInfoVariable(addressable, "NON_EMPTY_INT_ADDRESSABLE"));
  if (!req) return false;

  const int channelAxis = channelsFirst ? 1 : rank - 1;
  req.expectTrue(makeInfoVariable(weights->isSameShape(expectedWeightsShape), "SHAPE_WEIGHTS_EXPECTED")) &&
      req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(0), "batch of output/gradO"),
                   makeInfoVariable(input->sizeAt(0), "batch of input")) &&
      req.expectEq(makeInfoVariable(outputOrGradO->sizeAt(channelAxis), "channels of output/gradO"),
                   makeInfoVariable(outputChannels, "expected output channels")) &&
      req.expectTrue(makeInfoVariable(bias == nullptr || (bias->rankOf() <= 2 && bias->lengthOf() == outputChannels),
                                      "SHAPE_BIAS_RANK_LE_2_LENGTH_OC")) &&
      req.expectTrue(makeInfoVariable(gradB == nullptr || (gradB->rankOf() <= 2 && gradB->lengthOf() == outputChannels),
                                      "SHAPE_GRADB_RANK_LE_2_LENGTH_OC")) &&
      req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->isSameShape(input), "SHAPE_GRADI_EQ_INPUT")) &&
      req.expectTrue(makeInfoVariable(gradW == nullptr || gradW->isSameShape(weights), "SHAPE_GRADW_EQ_WEIGHTS"));
  if (!req) return false;

  req.expectTrue(makeInfoVariable(geometryResolved, "GEOMETRY_EXPRESSIBLE"),
                 "non-negative symmetric padding plus a trailing input extension must reproduce every output "
                 "window") &&
      req.expectTrue(makeInfoVariable(miopenGeometryFitsInt(geometry), "GEOMETRY_FITS_INT")) &&
      req.expectTrue(makeInfoVariable(miopenPaddedInputAddressable(input, channelsFirst, geometry),
                                      "EXTENDED_INPUT_INT_ADDRESSABLE"));
  return req;
}

inline std::vector<LongType> miopenTrailingPadding(int rank, const MIOpenConvolutionGeometry& geometry) {
  std::vector<LongType> padding(static_cast<size_t>(rank), 0);
  for (int i = 0; i < geometry.spatialDims; ++i) padding[2 + i] = geometry.inputPadding[i];
  return padding;
}

// ADR-0159 B6 item 4: the ONE MIOpen activation enum/parameter translation table, read by the
// standalone ELEMENTWISE/1 switch (MiopenActivationPrimitive::capability/run, miopenPrimitives.cpp,
// which includes this header). CLAMP has a row (the standalone switch serves CLIPPED_RELU). No row is
// fusibleAsEpilogue: a MIOpen delegation runs one vendor call per op, so an activation is never fused
// into a convolution or batchnorm call.
// Scoped enum aliases match mkldnnUtils.cpp's/cudnnPrimitives.cu's (coordinator review): a stray
// true/false literal can no longer silently land in the wrong column.
using MiopenActivationRow = kernelspec::VendorActivationRow<miopen_bridge::ActivationMode>;
using EF = kernelspec::EpilogueFusible;
inline constexpr MiopenActivationRow kMiopenActivationTable[] = {
    {kernelspec::EpilogueActivation::RELU, miopen_bridge::ActivationMode::RELU,
     kernelspec::VendorActivationParamRule::FIXED, 0.0, 0.0, /*fusibleAsEpilogue=*/EF::NO, 0, 0},
    // miopenActivationCLIPPEDRELU's lower bound is hardwired at 0 by the vendor primitive itself;
    // the standalone switch's capability() enforces offered.clampLow == 0.0 before this row is read.
    {kernelspec::EpilogueActivation::CLAMP, miopen_bridge::ActivationMode::CLIPPED_RELU,
     kernelspec::VendorActivationParamRule::CLAMP_HIGH, 0.0, 0.0, /*fusibleAsEpilogue=*/EF::NO, 0, 0},
    {kernelspec::EpilogueActivation::SIGMOID, miopen_bridge::ActivationMode::LOGISTIC,
     kernelspec::VendorActivationParamRule::FIXED, 0.0, 0.0, /*fusibleAsEpilogue=*/EF::NO, 0, 0},
    // miopenActivationTANH is beta * tanh(alpha * x): both parameters must be 1 to compute native's
    // plain tanh(x), mechanically ported from the deleted activationsDerived.cpp.
    {kernelspec::EpilogueActivation::TANH, miopen_bridge::ActivationMode::TANH,
     kernelspec::VendorActivationParamRule::FIXED, 1.0, 1.0, /*fusibleAsEpilogue=*/EF::NO, 0, 0},
};
inline constexpr size_t kMiopenActivationTableCount =
    sizeof(kMiopenActivationTable) / sizeof(kMiopenActivationTable[0]);

// Forward convolution: one miopenConvolutionForward. weightsOrder lists the weights' axes in
// [outputChannels, inputChannels / groups (or the multiplier), kernel...]
// order; weightsDescriptorDims is the MIOpen filter shape of that packed block. The call carries no
// bias and no activation: MiopenConvolutionPrimitive::capability declines a biased call.
inline void miopenConvolutionForwardNd(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* output,
                                       bool channelsFirst, const std::vector<LongType>& weightsOrder,
                                       const std::vector<LongType>& weightsDescriptorDims,
                                       const MIOpenConvolutionGeometry& geometry, const char* operation) {
  using Access = MIOpenOperand::Access;
  const int rank = input->rankOf();
  const auto ioOrder = miopenChannelsFirstOrder(rank, channelsFirst);

  NDArray::prepareSpecialUse({output}, {input, weights});
  MIOpenOperand x(input, ioOrder, Access::READ, miopenTrailingPadding(rank, geometry));
  MIOpenOperand w(weights, weightsOrder, Access::READ);
  MIOpenOperand y(output, ioOrder, Access::WRITE);

  const auto inputTensor = x.tensor();
  const auto weightsTensor = w.tensor(weightsDescriptorDims);
  const auto outputTensor = y.tensor();
  const auto convolution = miopenConvolutionDescriptor(geometry);

  // ADR-0155 Section 5: computed here, not inside the bridge, because miopenBridge.cpp is an
  // isolated AMD-native translation unit that cannot see sd::DebugHelper (VendorCapture.h).
  const bool graphCaptureActive = vendorCaptureActive(context);

  checkMIOpenBridge(miopen_bridge::convolutionForwardNd(context->getDeviceID(),
                                                        miopenBridgeStream(vendorOpStream(context)), inputTensor,
                                                        weightsTensor, outputTensor, convolution, x.buffer(),
                                                        w.buffer(), y.buffer(), nullptr, nullptr,
                                                        graphCaptureActive),
                    operation);
  y.markWritten();
  NDArray::registerSpecialUse({output}, {input, weights});
  y.writeBack();
}

// Backward convolution; null gradient arrays are skipped. Every requested
// gradient is fully overwritten.
inline void miopenConvolutionBackwardNd(LaunchContext* context, NDArray* input, NDArray* weights, NDArray* gradO,
                                        NDArray* gradI, NDArray* gradW, NDArray* gradB, bool channelsFirst,
                                        const std::vector<LongType>& weightsOrder,
                                        const std::vector<LongType>& weightsDescriptorDims,
                                        const MIOpenConvolutionGeometry& geometry, const char* operation) {
  using Access = MIOpenOperand::Access;
  const int rank = input->rankOf();
  const auto ioOrder = miopenChannelsFirstOrder(rank, channelsFirst);
  const auto inputPadding = miopenTrailingPadding(rank, geometry);

  NDArray::prepareSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
  MIOpenOperand x(input, ioOrder, Access::READ, inputPadding);
  MIOpenOperand w(weights, weightsOrder, Access::READ);
  MIOpenOperand dy(gradO, ioOrder, Access::READ);
  std::unique_ptr<MIOpenOperand> dx, dw, db;
  if (gradI != nullptr) dx = std::make_unique<MIOpenOperand>(gradI, ioOrder, Access::WRITE, inputPadding);
  if (gradW != nullptr) dw = std::make_unique<MIOpenOperand>(gradW, weightsOrder, Access::WRITE);
  if (gradB != nullptr)
    db = std::make_unique<MIOpenOperand>(gradB, miopenIdentityOrder(gradB->rankOf()), Access::WRITE);

  const auto inputTensor = x.tensor();
  const auto weightsTensor = w.tensor(weightsDescriptorDims);
  const auto gradOutputTensor = dy.tensor();
  miopen_bridge::TensorND gradBiasTensor{};
  if (db != nullptr) {
    std::vector<LongType> biasDims(static_cast<size_t>(rank), 1);
    biasDims[1] = dy.dims()[1];
    gradBiasTensor = db->tensor(biasDims);
  }
  const auto convolution = miopenConvolutionDescriptor(geometry);

  // ADR-0155 Section 5: see miopenConvolutionForwardNd above.
  const bool graphCaptureActive = vendorCaptureActive(context);
  checkMIOpenBridge(miopen_bridge::convolutionBackwardNd(
                        context->getDeviceID(), miopenBridgeStream(vendorOpStream(context)), inputTensor,
                        weightsTensor, gradOutputTensor, convolution,
                        x.buffer(), w.buffer(), dy.buffer(), dx != nullptr ? dx->buffer() : nullptr,
                        dw != nullptr ? dw->buffer() : nullptr, db != nullptr ? &gradBiasTensor : nullptr,
                        db != nullptr ? db->buffer() : nullptr, graphCaptureActive),
                    operation);
  for (auto* operand : {dx.get(), dw.get(), db.get()})
    if (operand != nullptr) operand->markWritten();
  NDArray::registerSpecialUse({gradI, gradW, gradB}, {input, weights, gradO});
  for (auto* operand : {dx.get(), dw.get(), db.get()})
    if (operand != nullptr) operand->writeBack();
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_MIOPEN

#endif  // SD_MIOPEN_UTILS_H
