/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include "miopenBridge.h"

// This is an isolated AMD-native translation unit in the CUDA/ZLUDA artifact.
// It intentionally includes no ND4J or CUDA headers. The final shared library
// may contain CUDA and ROCm objects; their type systems must not share a TU.
#if defined(__HIP_PLATFORM_NVIDIA__)
#error "miopenBridge.cpp must use the AMD HIP ABI"
#endif
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_runtime.h>
#include <miopen/miopen.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
namespace miopen_bridge {
namespace {

thread_local std::string gLastError;

int internalFailure(const char* operation, const std::string& detail,
                    int status = -1) {
  std::ostringstream message;
  message << operation << ": " << detail;
  gLastError = message.str();
  return status;
}

int hipFailure(const char* operation, hipError_t status) {
  if (status == hipSuccess) return 0;
  const char* detail = hipGetErrorString(status);
  return internalFailure(operation, detail != nullptr ? detail : "unknown HIP error",
                         -1000 - static_cast<int>(status));
}

int miopenFailure(const char* operation, miopenStatus_t status) {
  if (status == miopenStatusSuccess) return 0;
  const char* detail = miopenGetErrorString(status);
  return internalFailure(operation,
                         detail != nullptr ? detail : "unknown MIOpen error",
                         static_cast<int>(status) == 0
                             ? -2000
                             : static_cast<int>(status));
}

miopenDataType_t toMIOpenDataType(DataType dataType) {
  switch (dataType) {
    case DataType::FLOAT32:
      return miopenFloat;
    case DataType::FLOAT16:
      return miopenHalf;
    case DataType::BFLOAT16:
      return miopenBFloat16;
    case DataType::INT8:
      return miopenInt8;
    case DataType::INT32:
      return miopenInt32;
  }
  return miopenFloat;
}

miopenActivationMode_t toMIOpenActivation(ActivationMode mode) {
  switch (mode) {
    case ActivationMode::RELU:
      return miopenActivationRELU;
    case ActivationMode::CLIPPED_RELU:
      return miopenActivationCLIPPEDRELU;
    case ActivationMode::LOGISTIC:
      return miopenActivationLOGISTIC;
    case ActivationMode::TANH:
      return miopenActivationTANH;
    case ActivationMode::ELU:
      return miopenActivationELU;
    case ActivationMode::SOFT_RELU:
      return miopenActivationSOFTRELU;
  }
  return miopenActivationRELU;
}

size_t elementSize(DataType dataType) {
  switch (dataType) {
    case DataType::FLOAT32:
    case DataType::INT32:
      return 4;
    case DataType::FLOAT16:
    case DataType::BFLOAT16:
      return 2;
    case DataType::INT8:
      return 1;
  }
  return 0;
}

size_t tensorBytes(const Tensor4D& tensor) {
  const size_t itemSize = elementSize(tensor.dataType);
  if (itemSize == 0 || tensor.n < 0 || tensor.c < 0 ||
      tensor.h < 0 || tensor.w < 0) {
    return 0;
  }
  size_t elements = 1;
  for (int dimension : {tensor.n, tensor.c, tensor.h, tensor.w}) {
    const size_t value = static_cast<size_t>(dimension);
    if (value != 0 && elements > std::numeric_limits<size_t>::max() / value) {
      return 0;
    }
    elements *= value;
  }
  if (elements != 0 &&
      itemSize > std::numeric_limits<size_t>::max() / elements) {
    return 0;
  }
  return elements * itemSize;
}

// One MIOpen handle per (thread, device). The handle owns no stream: every
// entry point rebinds it to the calling op's stream (miopenSetStream), so
// MIOpen kernels are enqueued on the same hipStream_t as the ND4J kernels
// that produce their inputs and consume their outputs. Stream order alone
// provides the producer -> MIOpen -> consumer dependencies; no host
// synchronization and no cross-stream events are needed.
struct DeviceContext {
  // Scratch buffer for devices without stream-ordered allocation. `ready` is
  // recorded on the releasing stream; the buffer is reused only once that
  // event reports completion, so it never needs a (device-synchronizing)
  // hipFree while the context lives.
  struct CachedWorkspace {
    void* data;
    size_t bytes;
    hipEvent_t ready;
    bool inUse;
  };

  explicit DeviceContext(int requestedDevice) : deviceId(requestedDevice) {}

  ~DeviceContext() {
    hipSetDevice(deviceId);
    for (auto& cached : cachedWorkspaces) {
      if (cached.ready != nullptr) hipEventDestroy(cached.ready);
      hipFree(cached.data);
    }
    if (handle != nullptr) miopenDestroy(handle);
  }

  int initialize(hipStream_t initialStream) {
    int status = hipFailure("hipSetDevice", hipSetDevice(deviceId));
    if (status != 0) return status;
    int poolsSupported = 0;
    if (hipDeviceGetAttribute(&poolsSupported, hipDeviceAttributeMemoryPoolsSupported,
                              deviceId) == hipSuccess) {
      streamOrderedAllocation = poolsSupported != 0;
    } else {
      (void)hipGetLastError();
      streamOrderedAllocation = false;
    }
    // The stream is the caller's (not owned): miopenDestroy leaves it alone.
    const auto createStatus = miopenCreateWithStream(&handle, initialStream);
    if (createStatus != miopenStatusSuccess) {
      handle = nullptr;
      return miopenFailure("miopenCreateWithStream", createStatus);
    }
    stream = initialStream;
    return 0;
  }

  int bind(hipStream_t opStream) {
    const auto setStatus = miopenSetStream(handle, opStream);
    if (setStatus != miopenStatusSuccess) return miopenFailure("miopenSetStream", setStatus);
    stream = opStream;
    return 0;
  }

  int acquireCached(size_t bytes, void** data) {
    CachedWorkspace* best = nullptr;
    for (auto& cached : cachedWorkspaces) {
      if (cached.inUse || cached.bytes < bytes) continue;
      const hipError_t query = hipEventQuery(cached.ready);
      if (query != hipSuccess) {
        // hipErrorNotReady: its last consumer is still in flight.
        (void)hipGetLastError();
        continue;
      }
      if (best == nullptr || cached.bytes < best->bytes) best = &cached;
    }
    if (best != nullptr) {
      best->inUse = true;
      *data = best->data;
      return 0;
    }

    void* fresh = nullptr;
    int status = hipFailure("hipMalloc(workspace)", hipMalloc(&fresh, bytes));
    if (status != 0) return status;
    hipEvent_t ready = nullptr;
    status = hipFailure("hipEventCreateWithFlags(workspace)",
                        hipEventCreateWithFlags(&ready, hipEventDisableTiming));
    if (status != 0) {
      // Nothing was enqueued against `fresh` yet.
      hipFree(fresh);
      return status;
    }
    cachedWorkspaces.push_back({fresh, bytes, ready, true});
    *data = fresh;
    return 0;
  }

  void releaseCached(void* data, hipStream_t releaseStream) {
    for (auto& cached : cachedWorkspaces) {
      if (cached.data != data) continue;
      // If the event cannot be recorded the buffer's completion is unknown:
      // it stays in use (never handed out again) until the context dies.
      if (hipEventRecord(cached.ready, releaseStream) == hipSuccess) {
        cached.inUse = false;
      } else {
        (void)hipGetLastError();
      }
      return;
    }
  }

  int deviceId;
  // The op stream the handle is currently bound to (never owned).
  hipStream_t stream = nullptr;
  miopenHandle_t handle = nullptr;
  bool streamOrderedAllocation = false;
  std::vector<CachedWorkspace> cachedWorkspaces;
};

struct DeviceContexts {
  std::unordered_map<int, std::unique_ptr<DeviceContext>> values;
};

thread_local DeviceContexts gDeviceContexts;

// `opaqueStream` is the op's cudaStream_t value. Under ZLUDA a CUstream (and
// therefore the cudart cudaStream_t) is the underlying hipStream_t handle, so
// it is forwarded unchanged; see ZludaHipMemoryBridge.h for the same ABI.
DeviceContext* deviceContext(int deviceId, void* opaqueStream, int& status) {
  if (deviceId < 0) {
    status = internalFailure("MIOpen bridge",
                             "invalid device id " + std::to_string(deviceId), -3003);
    return nullptr;
  }
  auto stream = static_cast<hipStream_t>(opaqueStream);

  DeviceContext* context = nullptr;
  auto found = gDeviceContexts.values.find(deviceId);
  if (found != gDeviceContexts.values.end()) {
    status = hipFailure("hipSetDevice", hipSetDevice(deviceId));
    if (status != 0) return nullptr;
    context = found->second.get();
  } else {
    auto created = std::make_unique<DeviceContext>(deviceId);
    status = created->initialize(stream);
    if (status != 0) return nullptr;
    context = created.get();
    gDeviceContexts.values.emplace(deviceId, std::move(created));
  }

  status = context->bind(stream);
  return status == 0 ? context : nullptr;
}

struct TensorDescriptor {
  explicit TensorDescriptor(const Tensor4D& tensor) {
    auto status = miopenCreateTensorDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSet4dTensorDescriptor(
          value, toMIOpenDataType(tensor.dataType),
          tensor.n, tensor.c, tensor.h, tensor.w);
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen tensor descriptor", status);
    }
  }

  ~TensorDescriptor() {
    if (value != nullptr) miopenDestroyTensorDescriptor(value);
  }

  TensorDescriptor(const TensorDescriptor&) = delete;
  TensorDescriptor& operator=(const TensorDescriptor&) = delete;

  miopenTensorDescriptor_t value = nullptr;
  int error = 0;
};

struct ActivationDescriptor {
  ActivationDescriptor(ActivationMode mode, double alpha,
                       double beta, double gamma) {
    auto status = miopenCreateActivationDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSetActivationDescriptor(
          value, toMIOpenActivation(mode), alpha, beta, gamma);
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen activation descriptor", status);
    }
  }

  ~ActivationDescriptor() {
    if (value != nullptr) miopenDestroyActivationDescriptor(value);
  }

  ActivationDescriptor(const ActivationDescriptor&) = delete;
  ActivationDescriptor& operator=(const ActivationDescriptor&) = delete;

  miopenActivationDescriptor_t value = nullptr;
  int error = 0;
};

// Per-call MIOpen scratch (algorithm workspace, pooling indices, recomputed
// forward outputs). It is allocated and released in stream order on the
// context's bound op stream: the release is enqueued behind every MIOpen
// kernel that uses the buffer, so destroying a Workspace right after an
// asynchronous enqueue is safe and never stalls the host. A plain hipFree
// would be wrong twice over: it is not stream-ordered and it implicitly
// synchronizes the device. Devices without memory pools reuse event-guarded
// cached buffers instead (DeviceContext::acquireCached).
//
// These pointers are produced and consumed only by HIP-native MIOpen kernels;
// they never reach a ZLUDA kernel launch, so they need no registration in
// ZLUDA's allocation map (the reason CudaMemoryPool allocates via cudaMalloc).
struct Workspace {
  Workspace(DeviceContext* owner, size_t requestedBytes)
      : context(owner), stream(owner->stream), bytes(requestedBytes) {
    if (bytes == 0) return;
    if (context->streamOrderedAllocation) {
      const hipError_t allocation = hipMallocAsync(&data, bytes, stream);
      if (allocation == hipSuccess) {
        pooled = true;
        return;
      }
      data = nullptr;
      if (allocation != hipErrorNotSupported) {
        error = hipFailure("hipMallocAsync(workspace)", allocation);
        return;
      }
      (void)hipGetLastError();
      context->streamOrderedAllocation = false;
    }
    error = context->acquireCached(bytes, &data);
    if (error != 0) data = nullptr;
  }

  ~Workspace() {
    if (data == nullptr) return;
    if (pooled) {
      hipFreeAsync(data, stream);
    } else {
      context->releaseCached(data, stream);
    }
  }

  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;

  DeviceContext* context;
  hipStream_t stream;
  void* data = nullptr;
  size_t bytes = 0;
  bool pooled = false;
  int error = 0;
};

int validateTensor(const char* operation, const TensorND& tensor) {
  if (tensor.rank < 3 || tensor.rank > kMaxTensorRank) {
    return internalFailure(operation,
                           "unsupported tensor rank " + std::to_string(tensor.rank),
                           -3002);
  }
  for (int i = 0; i < tensor.rank; ++i) {
    if (tensor.dims[i] < 1 || tensor.strides[i] < 1) {
      return internalFailure(operation,
                             "tensor dimensions and strides must be positive",
                             -3002);
    }
  }
  return 0;
}

// Bytes spanned by a strided tensor: one element past its last addressed one.
size_t tensorBytes(const TensorND& tensor) {
  const size_t itemSize = elementSize(tensor.dataType);
  if (itemSize == 0 || tensor.rank < 1 || tensor.rank > kMaxTensorRank) return 0;
  size_t lastOffset = 0;
  for (int i = 0; i < tensor.rank; ++i) {
    if (tensor.dims[i] < 1 || tensor.strides[i] < 1) return 0;
    const size_t span = static_cast<size_t>(tensor.dims[i] - 1);
    const size_t stride = static_cast<size_t>(tensor.strides[i]);
    if (span != 0 && stride > (std::numeric_limits<size_t>::max() - lastOffset) / span) {
      return 0;
    }
    lastOffset += span * stride;
  }
  if (lastOffset + 1 > std::numeric_limits<size_t>::max() / itemSize) return 0;
  return (lastOffset + 1) * itemSize;
}

struct NdTensorDescriptor {
  explicit NdTensorDescriptor(const TensorND& tensor) {
    error = validateTensor("MIOpen N-d tensor descriptor", tensor);
    if (error != 0) return;
    // older MIOpen headers take non-const dimension/stride pointers
    int dims[kMaxTensorRank];
    int strides[kMaxTensorRank];
    for (int i = 0; i < tensor.rank; ++i) {
      dims[i] = tensor.dims[i];
      strides[i] = tensor.strides[i];
    }
    auto status = miopenCreateTensorDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSetTensorDescriptor(
          value, toMIOpenDataType(tensor.dataType), tensor.rank, dims, strides);
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen N-d tensor descriptor", status);
    }
  }

  ~NdTensorDescriptor() {
    if (value != nullptr) miopenDestroyTensorDescriptor(value);
  }

  NdTensorDescriptor(const NdTensorDescriptor&) = delete;
  NdTensorDescriptor& operator=(const NdTensorDescriptor&) = delete;

  miopenTensorDescriptor_t value = nullptr;
  int error = 0;
};

struct NdConvolutionDescriptor {
  explicit NdConvolutionDescriptor(const ConvolutionND& convolution) {
    if (convolution.spatialDims < 2 || convolution.spatialDims > kMaxSpatialDims ||
        convolution.groups < 1) {
      error = internalFailure("MIOpen N-d convolution descriptor",
                              "unsupported spatial rank or group count", -3003);
      return;
    }
    int pads[kMaxSpatialDims];
    int strides[kMaxSpatialDims];
    int dilations[kMaxSpatialDims];
    for (int i = 0; i < convolution.spatialDims; ++i) {
      pads[i] = convolution.pads[i];
      strides[i] = convolution.strides[i];
      dilations[i] = convolution.dilations[i];
    }
    auto status = miopenCreateConvolutionDescriptor(&value);
    if (status == miopenStatusSuccess) {
      // miopenConvolution is cross-correlation, the ND4J convolution
      status = miopenInitConvolutionNdDescriptor(
          value, convolution.spatialDims, pads, strides, dilations,
          miopenConvolution);
    }
    if (status == miopenStatusSuccess && convolution.groups != 1) {
      status = miopenSetConvolutionGroupCount(value, convolution.groups);
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen N-d convolution descriptor", status);
    }
  }

  ~NdConvolutionDescriptor() {
    if (value != nullptr) miopenDestroyConvolutionDescriptor(value);
  }

  NdConvolutionDescriptor(const NdConvolutionDescriptor&) = delete;
  NdConvolutionDescriptor& operator=(const NdConvolutionDescriptor&) = delete;

  miopenConvolutionDescriptor_t value = nullptr;
  int error = 0;
};

miopenPoolingMode_t toMIOpenPooling(PoolingMode mode) {
  switch (mode) {
    case PoolingMode::MAX:
      return miopenPoolingMax;
    case PoolingMode::AVERAGE_EXCLUDE_PADDING:
      return miopenPoolingAverage;
    case PoolingMode::AVERAGE_INCLUDE_PADDING:
      return miopenPoolingAverageInclusive;
  }
  return miopenPoolingMax;
}

// Smallest workspace index type able to hold every index value up to
// maxIndex (inclusive).
miopenIndexType_t poolingIndexType(size_t maxIndex) {
  if (maxIndex <= std::numeric_limits<unsigned char>::max()) return miopenIndexUint8;
  if (maxIndex <= std::numeric_limits<unsigned short>::max()) return miopenIndexUint16;
  if (maxIndex <= std::numeric_limits<unsigned int>::max()) return miopenIndexUint32;
  return miopenIndexUint64;
}

struct PoolingDescriptor {
  PoolingDescriptor(const PoolingND& pooling, const TensorND& inputTensor) {
    if (pooling.spatialDims < 2 || pooling.spatialDims > kMaxSpatialDims ||
        inputTensor.rank != pooling.spatialDims + 2) {
      error = internalFailure("MIOpen pooling descriptor",
                              "spatial rank does not match the input tensor", -3004);
      return;
    }
    int kernel[kMaxSpatialDims];
    int pads[kMaxSpatialDims];
    int strides[kMaxSpatialDims];
    size_t windowVolume = 1;
    size_t imageVolume = 1;
    for (int i = 0; i < pooling.spatialDims; ++i) {
      kernel[i] = pooling.kernel[i];
      pads[i] = pooling.pads[i];
      strides[i] = pooling.strides[i];
      windowVolume *= static_cast<size_t>(pooling.kernel[i]);
      imageVolume *= static_cast<size_t>(inputTensor.dims[2 + i]);
    }
    auto status = miopenCreatePoolingDescriptor(&value);
    if (status == miopenStatusSuccess) {
      if (pooling.spatialDims == 2) {
        status = miopenSet2dPoolingDescriptor(
            value, toMIOpenPooling(pooling.mode), kernel[0], kernel[1],
            pads[0], pads[1], strides[0], strides[1]);
      } else {
        status = miopenSetNdPoolingDescriptor(
            value, toMIOpenPooling(pooling.mode), pooling.spatialDims,
            kernel, pads, strides);
      }
    }
    if (status == miopenStatusSuccess && pooling.mode == PoolingMode::MAX) {
      // Max pooling backward replays the argmax recorded in the workspace.
      // Window-relative (mask) indices are 2-D only; 3-D records the index
      // within the input image. Size the index type for the largest value.
      const bool maskIndices = pooling.spatialDims == 2;
      status = miopenSetPoolingWorkSpaceIndexMode(
          value, maskIndices ? miopenPoolingWorkspaceIndexMask
                             : miopenPoolingWorkspaceIndexImage);
      if (status == miopenStatusSuccess) {
        status = miopenSetPoolingIndexType(
            value, poolingIndexType((maskIndices ? windowVolume : imageVolume) - 1));
      }
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen pooling descriptor", status);
    }
  }

  ~PoolingDescriptor() {
    if (value != nullptr) miopenDestroyPoolingDescriptor(value);
  }

  PoolingDescriptor(const PoolingDescriptor&) = delete;
  PoolingDescriptor& operator=(const PoolingDescriptor&) = delete;

  miopenPoolingDescriptor_t value = nullptr;
  int error = 0;
};

int requireDescriptors(std::initializer_list<int> errors) {
  for (int error : errors) {
    if (error != 0) return error;
  }
  return 0;
}

int requireAlgorithm(const char* operation, int count) {
  return count > 0
             ? 0
             : internalFailure(operation, "MIOpen returned no usable algorithm",
                               -3000);
}

// Shared by the 4-D and N-d entry points; the caller owns the descriptors and
// has bound context->handle to the op stream. A null biasDescriptor skips the
// bias add.
//
// miopenFind*Algorithm (here and in runConvolutionBackward) is MIOpen's own
// algorithm selection, not a bridge sync: the first call for a problem
// configuration may benchmark candidate kernels and wait for their timings
// inside MIOpen; later calls for the same configuration are answered from
// MIOpen's find database. Its benchmark kernels run on the bound op stream, so
// they are ordered after the producers of `input`/`weights` without any wait
// issued by the bridge.
int runConvolutionForward(DeviceContext* context,
                          miopenTensorDescriptor_t inputDescriptor,
                          miopenTensorDescriptor_t weightsDescriptor,
                          miopenTensorDescriptor_t outputDescriptor,
                          miopenConvolutionDescriptor_t convolutionDescriptor,
                          const void* input, const void* weights, void* output,
                          miopenTensorDescriptor_t biasDescriptor,
                          const void* bias) {
  size_t workspaceBytes = 0;
  auto callStatus = miopenConvolutionForwardGetWorkSpaceSize(
      context->handle, weightsDescriptor, inputDescriptor,
      convolutionDescriptor, outputDescriptor, &workspaceBytes);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionForwardGetWorkSpaceSize", callStatus);
  }

  Workspace workspace(context, workspaceBytes);
  if (workspace.error != 0) return workspace.error;

  int algorithmCount = 0;
  miopenConvAlgoPerf_t performance{};
  callStatus = miopenFindConvolutionForwardAlgorithm(
      context->handle,
      inputDescriptor, input,
      weightsDescriptor, weights,
      convolutionDescriptor,
      outputDescriptor, output,
      1, &algorithmCount, &performance,
      workspace.data, workspace.bytes, false);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenFindConvolutionForwardAlgorithm", callStatus);
  }
  int status = requireAlgorithm("miopenFindConvolutionForwardAlgorithm",
                                algorithmCount);
  if (status != 0) return status;

  float alpha = 1.0f;
  float beta = 0.0f;
  callStatus = miopenConvolutionForward(
      context->handle, &alpha,
      inputDescriptor, input,
      weightsDescriptor, weights,
      convolutionDescriptor, performance.fwd_algo,
      &beta, outputDescriptor, output,
      workspace.data, workspace.bytes);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionForward", callStatus);
  }

  if (biasDescriptor != nullptr && bias != nullptr) {
    float biasBeta = 1.0f;
    callStatus = miopenConvolutionForwardBias(
        context->handle, &alpha,
        biasDescriptor, bias,
        &biasBeta, outputDescriptor, output);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenConvolutionForwardBias", callStatus);
    }
  }
  return 0;
}

// Shared by the 4-D and N-d entry points; null gradient pointers are skipped
// and every requested gradient is overwritten (beta = 0).
int runConvolutionBackward(DeviceContext* context,
                           miopenTensorDescriptor_t inputDescriptor,
                           miopenTensorDescriptor_t weightsDescriptor,
                           miopenTensorDescriptor_t gradOutputDescriptor,
                           miopenConvolutionDescriptor_t convolutionDescriptor,
                           const void* input, const void* weights,
                           const void* gradOutput, void* gradInput,
                           void* gradWeights,
                           miopenTensorDescriptor_t gradBiasDescriptor,
                           void* gradBias) {
  float alpha = 1.0f;
  float beta = 0.0f;

  if (gradInput != nullptr) {
    size_t workspaceBytes = 0;
    auto callStatus = miopenConvolutionBackwardDataGetWorkSpaceSize(
        context->handle,
        gradOutputDescriptor, weightsDescriptor,
        convolutionDescriptor, inputDescriptor,
        &workspaceBytes);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure(
          "miopenConvolutionBackwardDataGetWorkSpaceSize", callStatus);
    }
    Workspace workspace(context, workspaceBytes);
    if (workspace.error != 0) return workspace.error;

    int algorithmCount = 0;
    miopenConvAlgoPerf_t performance{};
    callStatus = miopenFindConvolutionBackwardDataAlgorithm(
        context->handle,
        gradOutputDescriptor, gradOutput,
        weightsDescriptor, weights,
        convolutionDescriptor,
        inputDescriptor, gradInput,
        1, &algorithmCount, &performance,
        workspace.data, workspace.bytes, false);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure(
          "miopenFindConvolutionBackwardDataAlgorithm", callStatus);
    }
    int status = requireAlgorithm("miopenFindConvolutionBackwardDataAlgorithm",
                                  algorithmCount);
    if (status != 0) return status;

    callStatus = miopenConvolutionBackwardData(
        context->handle, &alpha,
        gradOutputDescriptor, gradOutput,
        weightsDescriptor, weights,
        convolutionDescriptor, performance.bwd_data_algo,
        &beta, inputDescriptor, gradInput,
        workspace.data, workspace.bytes);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenConvolutionBackwardData", callStatus);
    }
  }

  if (gradWeights != nullptr) {
    size_t workspaceBytes = 0;
    auto callStatus = miopenConvolutionBackwardWeightsGetWorkSpaceSize(
        context->handle,
        gradOutputDescriptor, inputDescriptor,
        convolutionDescriptor, weightsDescriptor,
        &workspaceBytes);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure(
          "miopenConvolutionBackwardWeightsGetWorkSpaceSize", callStatus);
    }
    Workspace workspace(context, workspaceBytes);
    if (workspace.error != 0) return workspace.error;

    int algorithmCount = 0;
    miopenConvAlgoPerf_t performance{};
    callStatus = miopenFindConvolutionBackwardWeightsAlgorithm(
        context->handle,
        gradOutputDescriptor, gradOutput,
        inputDescriptor, input,
        convolutionDescriptor,
        weightsDescriptor, gradWeights,
        1, &algorithmCount, &performance,
        workspace.data, workspace.bytes, false);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure(
          "miopenFindConvolutionBackwardWeightsAlgorithm", callStatus);
    }
    int status = requireAlgorithm("miopenFindConvolutionBackwardWeightsAlgorithm",
                                  algorithmCount);
    if (status != 0) return status;

    callStatus = miopenConvolutionBackwardWeights(
        context->handle, &alpha,
        gradOutputDescriptor, gradOutput,
        inputDescriptor, input,
        convolutionDescriptor, performance.bwd_weights_algo,
        &beta, weightsDescriptor, gradWeights,
        workspace.data, workspace.bytes);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenConvolutionBackwardWeights", callStatus);
    }
  }

  if (gradBias != nullptr && gradBiasDescriptor != nullptr) {
    auto callStatus = miopenConvolutionBackwardBias(
        context->handle, &alpha,
        gradOutputDescriptor, gradOutput,
        &beta, gradBiasDescriptor, gradBias);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenConvolutionBackwardBias", callStatus);
    }
  }
  return 0;
}

}  // namespace

const char* lastError() {
  return gLastError.c_str();
}

int activationForward(int deviceId, void* stream, const Tensor4D& tensor,
                      const void* input, void* output,
                      ActivationMode mode, double alpha,
                      double beta, double gamma) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor descriptor(tensor);
  ActivationDescriptor activation(mode, alpha, beta, gamma);
  status = requireDescriptors({descriptor.error, activation.error});
  if (status != 0) return status;

  float scale = 1.0f;
  float shift = 0.0f;
  auto callStatus = miopenActivationForward(
      context->handle, activation.value,
      &scale, descriptor.value, input,
      &shift, descriptor.value, output);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenActivationForward", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int batchNormForwardInference(int deviceId, void* stream, const Tensor4D& tensor,
                              const Tensor4D& parameterTensor,
                              const void* input, void* output,
                              const void* scale, const void* bias,
                              const void* mean, const void* variance,
                              double epsilon) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor dataDescriptor(tensor);
  TensorDescriptor parameterDescriptor(parameterTensor);
  status = requireDescriptors({dataDescriptor.error, parameterDescriptor.error});
  if (status != 0) return status;

  float alpha = 1.0f;
  float beta = 0.0f;
  auto callStatus = miopenBatchNormalizationForwardInference(
      context->handle, miopenBNSpatial,
      &alpha, &beta,
      dataDescriptor.value, input,
      dataDescriptor.value, output,
      parameterDescriptor.value,
      const_cast<void*>(scale), const_cast<void*>(bias),
      const_cast<void*>(mean), const_cast<void*>(variance), epsilon);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenBatchNormalizationForwardInference", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int batchNormBackward(int deviceId, void* stream, const Tensor4D& tensor,
                      const Tensor4D& parameterTensor,
                      const void* input, const void* gradOutput,
                      const void* scale, const void* mean,
                      const void* variance, void* gradInput,
                      void* gradScale, void* gradBias,
                      double epsilon) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor dataDescriptor(tensor);
  TensorDescriptor parameterDescriptor(parameterTensor);
  status = requireDescriptors({dataDescriptor.error, parameterDescriptor.error});
  if (status != 0) return status;

  float alphaData = 1.0f;
  float betaData = 0.0f;
  float alphaParameters = 1.0f;
  float betaParameters = 0.0f;
  auto callStatus = miopenBatchNormalizationBackward(
      context->handle, miopenBNSpatial,
      &alphaData, &betaData, &alphaParameters, &betaParameters,
      dataDescriptor.value, input,
      dataDescriptor.value, gradOutput,
      dataDescriptor.value, gradInput,
      parameterDescriptor.value,
      const_cast<void*>(scale), gradScale, gradBias,
      epsilon, const_cast<void*>(mean), const_cast<void*>(variance));
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenBatchNormalizationBackward", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int softmaxForward(int deviceId, void* stream, const Tensor4D& tensor,
                   const void* input, void* output, bool logSoftmax) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor descriptor(tensor);
  if (descriptor.error != 0) return descriptor.error;

  float alpha = 1.0f;
  float beta = 0.0f;
  const miopenSoftmaxAlgorithm_t algorithm =
      logSoftmax ? MIOPEN_SOFTMAX_LOG : MIOPEN_SOFTMAX_ACCURATE;
  auto callStatus = miopenSoftmaxForward_V2(
      context->handle, &alpha,
      descriptor.value, input,
      &beta, descriptor.value, output,
      algorithm, MIOPEN_SOFTMAX_MODE_CHANNEL);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenSoftmaxForward_V2", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int softmaxBackward(int deviceId, void* stream, const Tensor4D& tensor,
                    const void* input, const void* gradOutput,
                    void* gradInput, bool logSoftmax) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor descriptor(tensor);
  if (descriptor.error != 0) return descriptor.error;

  const size_t forwardBytes = tensorBytes(tensor);
  if (forwardBytes == 0) {
    return internalFailure("softmaxBackward", "invalid tensor byte size", -3001);
  }
  Workspace forwardOutput(context, forwardBytes);
  if (forwardOutput.error != 0) return forwardOutput.error;

  float alpha = 1.0f;
  float beta = 0.0f;
  const miopenSoftmaxAlgorithm_t algorithm =
      logSoftmax ? MIOPEN_SOFTMAX_LOG : MIOPEN_SOFTMAX_ACCURATE;
  auto callStatus = miopenSoftmaxForward_V2(
      context->handle, &alpha,
      descriptor.value, input,
      &beta, descriptor.value, forwardOutput.data,
      algorithm, MIOPEN_SOFTMAX_MODE_CHANNEL);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenSoftmaxForward_V2(backward preparation)",
                         callStatus);
  }

  callStatus = miopenSoftmaxBackward_V2(
      context->handle, &alpha,
      descriptor.value, forwardOutput.data,
      descriptor.value, gradOutput,
      &beta, descriptor.value, gradInput,
      algorithm, MIOPEN_SOFTMAX_MODE_CHANNEL);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenSoftmaxBackward_V2", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int convolutionForwardNd(int deviceId, void* stream,
                         const TensorND& inputTensor,
                         const TensorND& weightsTensor,
                         const TensorND& outputTensor,
                         const ConvolutionND& convolution,
                         const void* input, const void* weights,
                         void* output, const TensorND* biasTensor,
                         const void* bias) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor weightsDescriptor(weightsTensor);
  NdTensorDescriptor outputDescriptor(outputTensor);
  NdConvolutionDescriptor convolutionDescriptor(convolution);
  status = requireDescriptors({
      inputDescriptor.error, weightsDescriptor.error,
      outputDescriptor.error, convolutionDescriptor.error});
  if (status != 0) return status;

  std::unique_ptr<NdTensorDescriptor> biasDescriptor;
  if (biasTensor != nullptr && bias != nullptr) {
    biasDescriptor = std::make_unique<NdTensorDescriptor>(*biasTensor);
    if (biasDescriptor->error != 0) return biasDescriptor->error;
  }

  status = runConvolutionForward(
      context, inputDescriptor.value, weightsDescriptor.value,
      outputDescriptor.value, convolutionDescriptor.value,
      input, weights, output,
      biasDescriptor != nullptr ? biasDescriptor->value : nullptr, bias);
  if (status != 0) return status;
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int convolutionBackwardNd(int deviceId, void* stream,
                          const TensorND& inputTensor,
                          const TensorND& weightsTensor,
                          const TensorND& gradOutputTensor,
                          const ConvolutionND& convolution,
                          const void* input, const void* weights,
                          const void* gradOutput, void* gradInput,
                          void* gradWeights, const TensorND* gradBiasTensor,
                          void* gradBias) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor weightsDescriptor(weightsTensor);
  NdTensorDescriptor gradOutputDescriptor(gradOutputTensor);
  NdConvolutionDescriptor convolutionDescriptor(convolution);
  status = requireDescriptors({
      inputDescriptor.error, weightsDescriptor.error,
      gradOutputDescriptor.error, convolutionDescriptor.error});
  if (status != 0) return status;

  std::unique_ptr<NdTensorDescriptor> biasDescriptor;
  if (gradBias != nullptr && gradBiasTensor != nullptr) {
    biasDescriptor = std::make_unique<NdTensorDescriptor>(*gradBiasTensor);
    if (biasDescriptor->error != 0) return biasDescriptor->error;
  }

  status = runConvolutionBackward(
      context, inputDescriptor.value, weightsDescriptor.value,
      gradOutputDescriptor.value, convolutionDescriptor.value,
      input, weights, gradOutput, gradInput, gradWeights,
      biasDescriptor != nullptr ? biasDescriptor->value : nullptr,
      biasDescriptor != nullptr ? gradBias : nullptr);
  if (status != 0) return status;
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int poolingForward(int deviceId, void* stream,
                   const TensorND& inputTensor,
                   const TensorND& outputTensor,
                   const PoolingND& pooling,
                   const void* input, void* output) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor outputDescriptor(outputTensor);
  PoolingDescriptor poolingDescriptor(pooling, inputTensor);
  status = requireDescriptors({
      inputDescriptor.error, outputDescriptor.error, poolingDescriptor.error});
  if (status != 0) return status;

  float alpha = 1.0f;
  float beta = 0.0f;
  // inference forward: no argmax workspace is recorded
  auto callStatus = miopenPoolingForward(
      context->handle, poolingDescriptor.value,
      &alpha, inputDescriptor.value, input,
      &beta, outputDescriptor.value, output,
      false, nullptr, 0);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenPoolingForward", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int poolingBackward(int deviceId, void* stream,
                    const TensorND& inputTensor,
                    const TensorND& outputTensor,
                    const PoolingND& pooling,
                    const void* input, const void* gradOutput,
                    void* gradInput) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor outputDescriptor(outputTensor);
  PoolingDescriptor poolingDescriptor(pooling, inputTensor);
  status = requireDescriptors({
      inputDescriptor.error, outputDescriptor.error, poolingDescriptor.error});
  if (status != 0) return status;

  float alpha = 1.0f;
  float beta = 0.0f;

  if (pooling.mode != PoolingMode::MAX) {
    // average pooling backward reads only dy; y and the workspace are unused
    auto callStatus = miopenPoolingBackward(
        context->handle, poolingDescriptor.value, &alpha,
        outputDescriptor.value, gradOutput,
        outputDescriptor.value, gradOutput,
        inputDescriptor.value, input,
        &beta, inputDescriptor.value, gradInput, nullptr);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenPoolingBackward", callStatus);
    }
    return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
  }

  // Max pooling backward routes dy through the argmax indices that a training
  // forward pass records in the workspace; replay that forward pass into a
  // scratch y because gradOutput is not the forward output.
  size_t indexBytes = 0;
  auto callStatus = miopenPoolingGetWorkSpaceSizeV2(
      poolingDescriptor.value, outputDescriptor.value, &indexBytes);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenPoolingGetWorkSpaceSizeV2", callStatus);
  }
  Workspace indices(context, indexBytes);
  if (indices.error != 0) return indices.error;

  const size_t forwardBytes = tensorBytes(outputTensor);
  if (forwardBytes == 0) {
    return internalFailure("poolingBackward", "invalid output tensor byte size", -3001);
  }
  Workspace forwardOutput(context, forwardBytes);
  if (forwardOutput.error != 0) return forwardOutput.error;

  callStatus = miopenPoolingForward(
      context->handle, poolingDescriptor.value,
      &alpha, inputDescriptor.value, input,
      &beta, outputDescriptor.value, forwardOutput.data,
      true, indices.data, indices.bytes);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenPoolingForward(backward preparation)", callStatus);
  }

  callStatus = miopenPoolingBackward(
      context->handle, poolingDescriptor.value, &alpha,
      outputDescriptor.value, forwardOutput.data,
      outputDescriptor.value, gradOutput,
      inputDescriptor.value, input,
      &beta, inputDescriptor.value, gradInput, indices.data);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenPoolingBackward", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

}  // namespace miopen_bridge
}  // namespace platforms
}  // namespace ops
}  // namespace sd
