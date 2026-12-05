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

// The bridge's one element table: every DataType the bridge stores, the MIOpen enumerator it maps to and its size in
// bytes. toMIOpenDataType and elementSize both read it, so a type's mapping and its byte width are stated together.
// A DataType outside the table has no MIOpen mapping: the lookups report that and the callers decline with a status.
struct ElementInfo {
  DataType type;
  miopenDataType_t miopen;
  size_t bytes;
};

constexpr ElementInfo kElementTable[] = {
    {DataType::FLOAT32, miopenFloat, 4},    {DataType::FLOAT16, miopenHalf, 2}, {DataType::BFLOAT16, miopenBFloat16, 2},
    {DataType::INT8, miopenInt8, 1},        {DataType::INT32, miopenInt32, 4},  {DataType::DOUBLE, miopenDouble, 8},
};

const ElementInfo* elementInfo(DataType dataType) {
  for (const ElementInfo& element : kElementTable)
    if (element.type == dataType) return &element;
  return nullptr;
}

// False when `dataType` is outside kElementTable; `miopen` is then untouched.
bool toMIOpenDataType(DataType dataType, miopenDataType_t& miopen) {
  const ElementInfo* element = elementInfo(dataType);
  if (element == nullptr) return false;
  miopen = element->miopen;
  return true;
}

// The value a cache-key slot holds before its entry is filled. An unfilled key has zero rank and dims, so it never
// matches a real tensor whatever type it carries.
constexpr DataType kUnsetDataType = DataType::FLOAT32;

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

// Bytes per element; 0 for a DataType outside kElementTable.
size_t elementSize(DataType dataType) {
  const ElementInfo* element = elementInfo(dataType);
  return element != nullptr ? element->bytes : 0;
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

// ADR-0159 NORM epilogue work: a compiled forward-inference batchnorm + activation MIOpen
// FUSION PLAN, cached per (DeviceContext, exact shape/dtype/activation-params/epsilon) because
// miopenCompileFusionPlan performs a real kernel compile -- recompiling on every call would make
// "fusion" slower than the unfused path it replaces, exactly backwards from the point of this
// work. Kept on DeviceContext (thread_local per device, same lifetime as CachedWorkspace) and
// destroyed in its destructor. `compiledOk == false` is itself a cached, permanent answer ("no
// registered fused solver for this shape/dtype/activation combination") so a declined shape is
// never retried every call either -- the same "decline once, stay declined" idiom every other
// vendor capability check in this codebase already uses.
struct NormActivationFusionPlan {
  DataType dataType = kUnsetDataType;
  int n = 0, c = 0, h = 0, w = 0;
  DataType paramDataType = kUnsetDataType;
  int paramN = 0, paramC = 0, paramH = 0, paramW = 0;
  ActivationMode activationMode = ActivationMode::RELU;
  double activationAlpha = 0.0;
  double activationBeta = 0.0;
  double activationGamma = 0.0;
  double epsilon = 0.0;
  bool compiledOk = false;
  miopenFusionPlanDescriptor_t plan = nullptr;
  miopenFusionOpDescriptor_t bnOp = nullptr;
  miopenFusionOpDescriptor_t activOp = nullptr;

  bool matches(const Tensor4D& tensor, const Tensor4D& parameterTensor, ActivationMode mode, double alpha,
              double beta, double gamma, double eps) const {
    return dataType == tensor.dataType && n == tensor.n && c == tensor.c && h == tensor.h && w == tensor.w &&
           paramDataType == parameterTensor.dataType && paramN == parameterTensor.n &&
           paramC == parameterTensor.c && paramH == parameterTensor.h && paramW == parameterTensor.w &&
           activationMode == mode && activationAlpha == alpha && activationBeta == beta &&
           activationGamma == gamma && epsilon == eps;
  }
};

// ADR-0159 B6 item 3: a real MIOpen fusion plan for convolution + optional bias + activation,
// replacing the pre-existing 2-call pattern (convolutionForwardNd below, which already fuses
// conv+bias into one bridge call via miopenConvolutionForward[Bias], followed by a SEPARATE
// miopen_bridge::activationForward over the packed output). Cache key generalizes
// NormActivationFusionPlan's shape to the ND-rank TensorND/ConvolutionND geometry convolution
// actually uses (never 4-D fixed the way batchnorm's Tensor4D is here) -- field-by-field compare,
// no operator== magic, matching this struct's own established convention.
struct ConvActivationFusionPlan {
  DataType inputDataType = kUnsetDataType;
  int inputRank = 0;
  int inputDims[kMaxTensorRank] = {};
  int inputStrides[kMaxTensorRank] = {};
  DataType weightsDataType = kUnsetDataType;
  int weightsRank = 0;
  int weightsDims[kMaxTensorRank] = {};
  int weightsStrides[kMaxTensorRank] = {};
  DataType outputDataType = kUnsetDataType;
  int outputRank = 0;
  int outputDims[kMaxTensorRank] = {};
  int outputStrides[kMaxTensorRank] = {};
  bool hasBias = false;
  DataType biasDataType = kUnsetDataType;
  int biasRank = 0;
  int biasDims[kMaxTensorRank] = {};
  int biasStrides[kMaxTensorRank] = {};
  int convSpatialDims = 0;
  int convPads[kMaxSpatialDims] = {};
  int convStrides[kMaxSpatialDims] = {};
  int convDilations[kMaxSpatialDims] = {};
  int convGroups = 1;
  ActivationMode activationMode = ActivationMode::RELU;
  double activationAlpha = 0.0;
  double activationBeta = 0.0;
  double activationGamma = 0.0;
  bool compiledOk = false;
  miopenFusionPlanDescriptor_t plan = nullptr;
  miopenFusionOpDescriptor_t convOp = nullptr;
  miopenFusionOpDescriptor_t biasOp = nullptr;
  miopenFusionOpDescriptor_t activOp = nullptr;

  static bool tensorMatches(DataType dataType, int rank, const int dims[kMaxTensorRank],
                            const int strides[kMaxTensorRank], const TensorND& tensor) {
    if (dataType != tensor.dataType || rank != tensor.rank) return false;
    for (int i = 0; i < rank; ++i)
      if (dims[i] != tensor.dims[i] || strides[i] != tensor.strides[i]) return false;
    return true;
  }

  bool matches(const TensorND& input, const TensorND& weights, const TensorND& output, const TensorND* bias,
              const ConvolutionND& conv, ActivationMode mode, double alpha, double beta, double gamma) const {
    if (!tensorMatches(inputDataType, inputRank, inputDims, inputStrides, input)) return false;
    if (!tensorMatches(weightsDataType, weightsRank, weightsDims, weightsStrides, weights)) return false;
    if (!tensorMatches(outputDataType, outputRank, outputDims, outputStrides, output)) return false;
    if (hasBias != (bias != nullptr)) return false;
    if (hasBias && !tensorMatches(biasDataType, biasRank, biasDims, biasStrides, *bias)) return false;
    if (convSpatialDims != conv.spatialDims || convGroups != conv.groups) return false;
    for (int i = 0; i < conv.spatialDims; ++i)
      if (convPads[i] != conv.pads[i] || convStrides[i] != conv.strides[i] ||
          convDilations[i] != conv.dilations[i])
        return false;
    return activationMode == mode && activationAlpha == alpha && activationBeta == beta &&
           activationGamma == gamma;
  }
};

// Cached answer of convolutionSolverUsable (declared in miopenBridge.h): one non-executing
// miopenConvolution*GetSolutionCount query per distinct (direction, dtype, shape, geometry),
// remembered on the DeviceContext exactly like ConvActivationFusionPlan above, so a dtype this
// codebase has no hardcoded allow-list for (BFLOAT16) is admitted or declined by asking MIOpen's
// own solver database once per shape and keeping the answer, not once per call.
struct ConvSolverProbe {
  ConvolutionDirection direction = ConvolutionDirection::FORWARD;
  DataType inputDataType = kUnsetDataType;
  int inputRank = 0;
  int inputDims[kMaxTensorRank] = {};
  DataType weightsDataType = kUnsetDataType;
  int weightsRank = 0;
  int weightsDims[kMaxTensorRank] = {};
  DataType outputDataType = kUnsetDataType;
  int outputRank = 0;
  int outputDims[kMaxTensorRank] = {};
  int convSpatialDims = 0;
  int convPads[kMaxSpatialDims] = {};
  int convStrides[kMaxSpatialDims] = {};
  int convDilations[kMaxSpatialDims] = {};
  int convGroups = 1;
  bool usable = false;

  static bool tensorMatches(DataType dataType, int rank, const int dims[kMaxTensorRank], const TensorND& tensor) {
    if (dataType != tensor.dataType || rank != tensor.rank) return false;
    for (int i = 0; i < rank; ++i)
      if (dims[i] != tensor.dims[i]) return false;
    return true;
  }

  bool matches(ConvolutionDirection dir, const TensorND& input, const TensorND& weights, const TensorND& output,
              const ConvolutionND& conv) const {
    if (direction != dir) return false;
    if (!tensorMatches(inputDataType, inputRank, inputDims, input)) return false;
    if (!tensorMatches(weightsDataType, weightsRank, weightsDims, weights)) return false;
    if (!tensorMatches(outputDataType, outputRank, outputDims, output)) return false;
    if (convSpatialDims != conv.spatialDims || convGroups != conv.groups) return false;
    for (int i = 0; i < conv.spatialDims; ++i)
      if (convPads[i] != conv.pads[i] || convStrides[i] != conv.strides[i] || convDilations[i] != conv.dilations[i])
        return false;
    return true;
  }
};

// Cached answer of poolingDtypeUsable (miopenBridge.h): one miopenPoolingGetWorkSpaceSizeV2
// query per distinct (dtype, shape, pooling geometry), same discipline as ConvSolverProbe above.
struct PoolingDtypeProbe {
  DataType inputDataType = kUnsetDataType;
  int inputRank = 0;
  int inputDims[kMaxTensorRank] = {};
  DataType outputDataType = kUnsetDataType;
  int outputRank = 0;
  int outputDims[kMaxTensorRank] = {};
  PoolingMode mode = PoolingMode::MAX;
  int poolSpatialDims = 0;
  int poolKernel[kMaxSpatialDims] = {};
  int poolPads[kMaxSpatialDims] = {};
  int poolStrides[kMaxSpatialDims] = {};
  bool usable = false;

  bool matches(const TensorND& input, const TensorND& output, const PoolingND& pooling) const {
    if (inputDataType != input.dataType || inputRank != input.rank) return false;
    for (int i = 0; i < inputRank; ++i)
      if (inputDims[i] != input.dims[i]) return false;
    if (outputDataType != output.dataType || outputRank != output.rank) return false;
    for (int i = 0; i < outputRank; ++i)
      if (outputDims[i] != output.dims[i]) return false;
    if (mode != pooling.mode || poolSpatialDims != pooling.spatialDims) return false;
    for (int i = 0; i < pooling.spatialDims; ++i)
      if (poolKernel[i] != pooling.kernel[i] || poolPads[i] != pooling.pads[i] ||
          poolStrides[i] != pooling.strides[i])
        return false;
    return true;
  }
};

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
    // Fusion plans must be destroyed before the handle that compiled them.
    for (auto& cached : normActivationFusionPlans) {
      if (cached.plan != nullptr) miopenDestroyFusionPlan(cached.plan);
    }
    for (auto& cached : convActivationFusionPlans) {
      if (cached.plan != nullptr) miopenDestroyFusionPlan(cached.plan);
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
  // Compiled batchnorm+activation fusion plans (NormActivationFusionPlan above), linear-scanned
  // like cachedWorkspaces -- expected to hold only the handful of distinct shapes one model
  // actually runs, never a large set.
  std::vector<NormActivationFusionPlan> normActivationFusionPlans;
  // Compiled convolution+bias+activation fusion plans (ConvActivationFusionPlan above), same
  // cache discipline and expected size as normActivationFusionPlans.
  std::vector<ConvActivationFusionPlan> convActivationFusionPlans;
  // convolutionSolverUsable's cached decisions (ConvSolverProbe above): no MIOpen object is
  // owned by an entry, so DeviceContext's destructor needs no corresponding cleanup loop.
  std::vector<ConvSolverProbe> convSolverProbes;
  // poolingDtypeUsable's cached decisions (PoolingDtypeProbe above); same no-ownership note.
  std::vector<PoolingDtypeProbe> poolingDtypeProbes;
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
    miopenDataType_t element;
    if (!toMIOpenDataType(tensor.dataType, element)) {
      error = internalFailure("MIOpen tensor descriptor", "unsupported data type", -3002);
      return;
    }
    auto status = miopenCreateTensorDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSet4dTensorDescriptor(
          value, element,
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
// cached buffers instead (DeviceContext::acquireCached) -- but ONLY outside
// capture (ADR-0155 Section 5): acquireCached's cache-miss path is a
// synchronous hipMalloc, illegal to record into a CUDA/HIP graph, so the
// constructor fails closed instead of reaching it while graphCaptureActive.
//
// These pointers are produced and consumed only by HIP-native MIOpen kernels;
// they never reach a ZLUDA kernel launch, so they need no registration in
// ZLUDA's allocation map (the reason CudaMemoryPool allocates via cudaMalloc).
struct Workspace {
  // `graphCaptureActive` is the caller's sd::vendorCaptureActive(context) answer (see
  // miopenBridge.h's capture-safety contract and VendorCapture.h): this isolated AMD TU cannot
  // ask sd::DebugHelper itself, so it never re-derives the condition, only branches on it.
  Workspace(DeviceContext* owner, size_t requestedBytes, bool graphCaptureActive)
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
    if (graphCaptureActive) {
      // acquireCached's cache-miss path is a synchronous, non-stream-ordered hipMalloc: illegal
      // to record into a capturing CUDA/HIP graph (and, unlike a plain runtime error, a graph
      // capture corrupted this way aborts the whole capture, not just this call). This device has
      // no stream-ordered allocator (streamOrderedAllocation false above), so there is no
      // capture-legal way to produce this buffer. Fail closed instead of reaching the hipMalloc --
      // no fallback, exactly as a Triton kernel crash gets fixed rather than skipped.
      error = internalFailure(
          "MIOpen workspace",
          "no stream-ordered allocator available on this device while a CUDA/HIP graph is "
          "capturing (hipMallocAsync returned hipErrorNotSupported)",
          -3002);
      return;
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
    miopenDataType_t element;
    if (!toMIOpenDataType(tensor.dataType, element)) {
      error = internalFailure("MIOpen N-d tensor descriptor", "unsupported data type", -3002);
      return;
    }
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
          value, element, tensor.rank, dims, strides);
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

// MIOpen's ONE numerics configuration for a convolution descriptor (ADR-0184 decision 5: a translation sets every
// numeric knob its vendor exposes). Every convolution this bridge runs -- the solver queries, the Find paths, the
// backward passes and the fused convolution + bias + activation plan -- takes its miopenConvolutionDescriptor_t from
// NdConvolutionDescriptor, which applies this once at creation. The knobs miopen.h (miopenConvolutionAttrib_t,
// miopenMathType_t) exposes, and the value each gets:
//   MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC = 1   restrict MIOpen to solvers whose results are numerically
//                                                 deterministic (the library default is 0). A shape with no such
//                                                 solver reports no solution, which the bridge's capability probes
//                                                 turn into a decline.
//   MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE = miopenMathPedantic   strict IEEE compliance, no data type down conversion
//                                                 (miopenMathDefault is "use TF32 if possible"). The header states
//                                                 pedantic is the default; it is set so a change of default cannot
//                                                 narrow a convolution.
//   MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL = 0   the alternative fp16 implementation stays off. The header's unset
//                                                 default is F0B1W1 (on for the two backward passes), effective on
//                                                 gfx90a only; off keeps one fp16 implementation on every target.
// MIOpen's convolution accumulates in the descriptor tensors' own compute type and exposes no accumulator knob; the
// find mode (miopenSetConvolutionFindMode) and the solver choice among deterministic solvers are performance, not
// numerics, and stay at the library default.
miopenStatus_t setConvolutionNumerics(miopenConvolutionDescriptor_t descriptor) {
  auto status = miopenSetConvolutionAttribute(descriptor, MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 1);
#if defined(SD_MIOPEN_HAS_MATH_TYPE)
  if (status == miopenStatusSuccess) {
    status = miopenSetConvolutionAttribute(descriptor, MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE,
                                           static_cast<int>(miopenMathPedantic));
  }
#endif
  if (status == miopenStatusSuccess) {
    status = miopenSetConvolutionAttribute(descriptor, MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL, 0);
  }
  return status;
}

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
    if (status == miopenStatusSuccess) status = setConvolutionNumerics(value);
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

// A fusion-plan build step (miopenCreateFusionPlan, miopenCreateOp*Forward/Inference,
// miopenCompileFusionPlan) returning one of these two statuses is MIOpen's own deterministic
// capability negotiation -- "this op/shape/dtype/layout combination cannot be fused," not an
// error. Every OTHER non-success status (NotInitialized, InvalidValue, BadParm, AllocFailed,
// InternalError, UnknownError, VersionMismatch) is a genuine failure and must be surfaced via
// miopenFailure(), never absorbed into a decline.
bool miopenFusionDeclined(miopenStatus_t status) {
  return status == miopenStatusUnsupportedOp || status == miopenStatusNotImplemented;
}

// Capture-safe forward-convolution algorithm choice (ADR-0155 Section 5). GetSolutionCount +
// GetSolution query MIOpen's solver database / heuristics only -- unlike miopenFindConvolution*
// Algorithm they launch no kernel and benchmark nothing, so they stay legal while the bound op
// stream is being captured into a CUDA/HIP graph. Solutions come back sorted best-first
// (miopen.h), so the top entry is taken directly, the same "first ranked candidate, no
// benchmarking of our own" rule cuDNN's heuristic path uses (cudnnGet*_v7 + pickConvAlgo,
// platform/cudnn/cudnnUtils.cu) when it switches off cudnnFind* under capture.
int pickConvolutionForwardSolution(DeviceContext* context,
                                   miopenTensorDescriptor_t weightsDescriptor,
                                   miopenTensorDescriptor_t inputDescriptor,
                                   miopenConvolutionDescriptor_t convolutionDescriptor,
                                   miopenTensorDescriptor_t outputDescriptor,
                                   miopenConvSolution_t& solution) {
  size_t solutionCount = 0;
  auto callStatus = miopenConvolutionForwardGetSolutionCount(
      context->handle, weightsDescriptor, inputDescriptor, convolutionDescriptor,
      outputDescriptor, &solutionCount);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionForwardGetSolutionCount", callStatus);
  }
  int status = requireAlgorithm("miopenConvolutionForwardGetSolutionCount",
                                static_cast<int>(solutionCount));
  if (status != 0) return status;

  size_t returned = 0;
  callStatus = miopenConvolutionForwardGetSolution(
      context->handle, weightsDescriptor, inputDescriptor, convolutionDescriptor,
      outputDescriptor, 1, &returned, &solution);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionForwardGetSolution", callStatus);
  }
  return requireAlgorithm("miopenConvolutionForwardGetSolution", static_cast<int>(returned));
}

// Shared by the 4-D and N-d entry points; the caller owns the descriptors and
// has bound context->handle to the op stream. A null biasDescriptor skips the
// bias add.
//
// Outside capture (`graphCaptureActive` false): miopenFindConvolutionForwardAlgorithm is MIOpen's
// own algorithm selection, not a bridge sync -- the first call for a problem configuration may
// benchmark candidate kernels and wait for their timings inside MIOpen; later calls for the same
// configuration are answered from MIOpen's find database. Its benchmark kernels run on the bound
// op stream, so they are ordered after the producers of `input`/`weights` without any wait issued
// by the bridge. During capture that benchmark-and-wait is exactly what must not happen (ADR-0155
// Section 5), so pickConvolutionForwardSolution's non-executing query runs instead and
// miopenConvolutionForwardImmediate replaces miopenConvolutionForward.
int runConvolutionForward(DeviceContext* context,
                          miopenTensorDescriptor_t inputDescriptor,
                          miopenTensorDescriptor_t weightsDescriptor,
                          miopenTensorDescriptor_t outputDescriptor,
                          miopenConvolutionDescriptor_t convolutionDescriptor,
                          const void* input, const void* weights, void* output,
                          miopenTensorDescriptor_t biasDescriptor,
                          const void* bias, bool graphCaptureActive) {
  size_t workspaceBytes = 0;
  miopenConvSolution_t solution{};
  if (graphCaptureActive) {
    int status = pickConvolutionForwardSolution(context, weightsDescriptor, inputDescriptor,
                                                convolutionDescriptor, outputDescriptor, solution);
    if (status != 0) return status;
    workspaceBytes = solution.workspace_size;
  } else {
    auto callStatus = miopenConvolutionForwardGetWorkSpaceSize(
        context->handle, weightsDescriptor, inputDescriptor,
        convolutionDescriptor, outputDescriptor, &workspaceBytes);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenConvolutionForwardGetWorkSpaceSize", callStatus);
    }
  }

  Workspace workspace(context, workspaceBytes, graphCaptureActive);
  if (workspace.error != 0) return workspace.error;

  miopenConvAlgoPerf_t performance{};
  if (!graphCaptureActive) {
    int algorithmCount = 0;
    auto callStatus = miopenFindConvolutionForwardAlgorithm(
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
  }

  float alpha = 1.0f;
  float beta = 0.0f;
  miopenStatus_t callStatus;
  if (graphCaptureActive) {
    callStatus = miopenConvolutionForwardImmediate(
        context->handle,
        weightsDescriptor, weights,
        inputDescriptor, input,
        convolutionDescriptor,
        outputDescriptor, output,
        workspace.data, workspace.bytes,
        solution.solution_id);
    if (callStatus != miopenStatusSuccess) {
      return miopenFailure("miopenConvolutionForwardImmediate", callStatus);
    }
  } else {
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

// Capture-safe backward-data / backward-weights algorithm choice: see
// pickConvolutionForwardSolution above for the full rationale (non-executing solver-database
// query, best-ranked solution taken directly).
int pickConvolutionBackwardDataSolution(DeviceContext* context,
                                        miopenTensorDescriptor_t gradOutputDescriptor,
                                        miopenTensorDescriptor_t weightsDescriptor,
                                        miopenConvolutionDescriptor_t convolutionDescriptor,
                                        miopenTensorDescriptor_t inputDescriptor,
                                        miopenConvSolution_t& solution) {
  size_t solutionCount = 0;
  auto callStatus = miopenConvolutionBackwardDataGetSolutionCount(
      context->handle, gradOutputDescriptor, weightsDescriptor, convolutionDescriptor,
      inputDescriptor, &solutionCount);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionBackwardDataGetSolutionCount", callStatus);
  }
  int status = requireAlgorithm("miopenConvolutionBackwardDataGetSolutionCount",
                                static_cast<int>(solutionCount));
  if (status != 0) return status;

  size_t returned = 0;
  callStatus = miopenConvolutionBackwardDataGetSolution(
      context->handle, gradOutputDescriptor, weightsDescriptor, convolutionDescriptor,
      inputDescriptor, 1, &returned, &solution);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionBackwardDataGetSolution", callStatus);
  }
  return requireAlgorithm("miopenConvolutionBackwardDataGetSolution", static_cast<int>(returned));
}

int pickConvolutionBackwardWeightsSolution(DeviceContext* context,
                                           miopenTensorDescriptor_t gradOutputDescriptor,
                                           miopenTensorDescriptor_t inputDescriptor,
                                           miopenConvolutionDescriptor_t convolutionDescriptor,
                                           miopenTensorDescriptor_t weightsDescriptor,
                                           miopenConvSolution_t& solution) {
  size_t solutionCount = 0;
  auto callStatus = miopenConvolutionBackwardWeightsGetSolutionCount(
      context->handle, gradOutputDescriptor, inputDescriptor, convolutionDescriptor,
      weightsDescriptor, &solutionCount);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionBackwardWeightsGetSolutionCount", callStatus);
  }
  int status = requireAlgorithm("miopenConvolutionBackwardWeightsGetSolutionCount",
                                static_cast<int>(solutionCount));
  if (status != 0) return status;

  size_t returned = 0;
  callStatus = miopenConvolutionBackwardWeightsGetSolution(
      context->handle, gradOutputDescriptor, inputDescriptor, convolutionDescriptor,
      weightsDescriptor, 1, &returned, &solution);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenConvolutionBackwardWeightsGetSolution", callStatus);
  }
  return requireAlgorithm("miopenConvolutionBackwardWeightsGetSolution",
                          static_cast<int>(returned));
}

}  // namespace

bool convolutionSolverUsable(int deviceId, void* stream, ConvolutionDirection direction,
                             const TensorND& inputTensor, const TensorND& weightsTensor,
                             const TensorND& outputTensor, const ConvolutionND& convolution) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return false;

  for (const auto& cached : context->convSolverProbes)
    if (cached.matches(direction, inputTensor, weightsTensor, outputTensor, convolution)) return cached.usable;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor weightsDescriptor(weightsTensor);
  NdTensorDescriptor outputDescriptor(outputTensor);
  NdConvolutionDescriptor convolutionDescriptor(convolution);
  bool usable = false;
  if (inputDescriptor.error == 0 && weightsDescriptor.error == 0 && outputDescriptor.error == 0 &&
      convolutionDescriptor.error == 0) {
    size_t solutionCount = 0;
    // No default branch: ConvolutionDirection has exactly these three enumerators, and leaving
    // callStatus at this success-but-zero-count initializer fails closed (usable stays false)
    // if that ever changes without this switch being updated.
    miopenStatus_t callStatus = miopenStatusSuccess;
    switch (direction) {
      case ConvolutionDirection::FORWARD:
        callStatus = miopenConvolutionForwardGetSolutionCount(context->handle, weightsDescriptor.value,
                                                               inputDescriptor.value, convolutionDescriptor.value,
                                                               outputDescriptor.value, &solutionCount);
        break;
      case ConvolutionDirection::BACKWARD_DATA:
        callStatus = miopenConvolutionBackwardDataGetSolutionCount(
            context->handle, outputDescriptor.value, weightsDescriptor.value, convolutionDescriptor.value,
            inputDescriptor.value, &solutionCount);
        break;
      case ConvolutionDirection::BACKWARD_WEIGHTS:
        callStatus = miopenConvolutionBackwardWeightsGetSolutionCount(
            context->handle, outputDescriptor.value, inputDescriptor.value, convolutionDescriptor.value,
            weightsDescriptor.value, &solutionCount);
        break;
    }
    usable = callStatus == miopenStatusSuccess && solutionCount > 0;
  }

  ConvSolverProbe built;
  built.direction = direction;
  built.inputDataType = inputTensor.dataType;
  built.inputRank = inputTensor.rank;
  for (int i = 0; i < inputTensor.rank; ++i) built.inputDims[i] = inputTensor.dims[i];
  built.weightsDataType = weightsTensor.dataType;
  built.weightsRank = weightsTensor.rank;
  for (int i = 0; i < weightsTensor.rank; ++i) built.weightsDims[i] = weightsTensor.dims[i];
  built.outputDataType = outputTensor.dataType;
  built.outputRank = outputTensor.rank;
  for (int i = 0; i < outputTensor.rank; ++i) built.outputDims[i] = outputTensor.dims[i];
  built.convSpatialDims = convolution.spatialDims;
  built.convGroups = convolution.groups;
  for (int i = 0; i < convolution.spatialDims; ++i) {
    built.convPads[i] = convolution.pads[i];
    built.convStrides[i] = convolution.strides[i];
    built.convDilations[i] = convolution.dilations[i];
  }
  built.usable = usable;
  context->convSolverProbes.push_back(built);
  return usable;
}

namespace {

// Shared by the 4-D and N-d entry points; null gradient pointers are skipped
// and every requested gradient is overwritten (beta = 0). `graphCaptureActive`: see
// runConvolutionForward above -- outside capture this keeps the existing
// miopenFindConvolutionBackward*Algorithm path; during capture it takes the non-executing
// GetSolution query and miopenConvolutionBackward*Immediate instead.
int runConvolutionBackward(DeviceContext* context,
                           miopenTensorDescriptor_t inputDescriptor,
                           miopenTensorDescriptor_t weightsDescriptor,
                           miopenTensorDescriptor_t gradOutputDescriptor,
                           miopenConvolutionDescriptor_t convolutionDescriptor,
                           const void* input, const void* weights,
                           const void* gradOutput, void* gradInput,
                           void* gradWeights,
                           miopenTensorDescriptor_t gradBiasDescriptor,
                           void* gradBias, bool graphCaptureActive) {
  float alpha = 1.0f;
  float beta = 0.0f;

  if (gradInput != nullptr) {
    size_t workspaceBytes = 0;
    miopenConvSolution_t solution{};
    if (graphCaptureActive) {
      int status = pickConvolutionBackwardDataSolution(
          context, gradOutputDescriptor, weightsDescriptor, convolutionDescriptor,
          inputDescriptor, solution);
      if (status != 0) return status;
      workspaceBytes = solution.workspace_size;
    } else {
      auto callStatus = miopenConvolutionBackwardDataGetWorkSpaceSize(
          context->handle,
          gradOutputDescriptor, weightsDescriptor,
          convolutionDescriptor, inputDescriptor,
          &workspaceBytes);
      if (callStatus != miopenStatusSuccess) {
        return miopenFailure(
            "miopenConvolutionBackwardDataGetWorkSpaceSize", callStatus);
      }
    }
    Workspace workspace(context, workspaceBytes, graphCaptureActive);
    if (workspace.error != 0) return workspace.error;

    miopenConvAlgoPerf_t performance{};
    if (!graphCaptureActive) {
      int algorithmCount = 0;
      auto callStatus = miopenFindConvolutionBackwardDataAlgorithm(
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
    }

    miopenStatus_t callStatus;
    if (graphCaptureActive) {
      callStatus = miopenConvolutionBackwardDataImmediate(
          context->handle,
          gradOutputDescriptor, gradOutput,
          weightsDescriptor, weights,
          convolutionDescriptor,
          inputDescriptor, gradInput,
          workspace.data, workspace.bytes,
          solution.solution_id);
      if (callStatus != miopenStatusSuccess) {
        return miopenFailure("miopenConvolutionBackwardDataImmediate", callStatus);
      }
    } else {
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
  }

  if (gradWeights != nullptr) {
    size_t workspaceBytes = 0;
    miopenConvSolution_t solution{};
    if (graphCaptureActive) {
      int status = pickConvolutionBackwardWeightsSolution(
          context, gradOutputDescriptor, inputDescriptor, convolutionDescriptor,
          weightsDescriptor, solution);
      if (status != 0) return status;
      workspaceBytes = solution.workspace_size;
    } else {
      auto callStatus = miopenConvolutionBackwardWeightsGetWorkSpaceSize(
          context->handle,
          gradOutputDescriptor, inputDescriptor,
          convolutionDescriptor, weightsDescriptor,
          &workspaceBytes);
      if (callStatus != miopenStatusSuccess) {
        return miopenFailure(
            "miopenConvolutionBackwardWeightsGetWorkSpaceSize", callStatus);
      }
    }
    Workspace workspace(context, workspaceBytes, graphCaptureActive);
    if (workspace.error != 0) return workspace.error;

    miopenConvAlgoPerf_t performance{};
    if (!graphCaptureActive) {
      int algorithmCount = 0;
      auto callStatus = miopenFindConvolutionBackwardWeightsAlgorithm(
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
    }

    miopenStatus_t callStatus;
    if (graphCaptureActive) {
      callStatus = miopenConvolutionBackwardWeightsImmediate(
          context->handle,
          gradOutputDescriptor, gradOutput,
          inputDescriptor, input,
          convolutionDescriptor,
          weightsDescriptor, gradWeights,
          workspace.data, workspace.bytes,
          solution.solution_id);
      if (callStatus != miopenStatusSuccess) {
        return miopenFailure("miopenConvolutionBackwardWeightsImmediate", callStatus);
      }
    } else {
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

//////////////////////////////////////////////////////////////////////////
// RNN (rnnParameterLayout / rnnForward).

miopenRNNMode_t toMIOpenRnnMode(RnnCell cell) {
  switch (cell) {
    case RnnCell::RELU:
      return miopenRNNRELU;
    case RnnCell::TANH:
      return miopenRNNTANH;
    case RnnCell::LSTM:
      return miopenLSTM;
    case RnnCell::GRU:
      return miopenGRU;
  }
  return miopenLSTM;
}

int rnnParamsPerDirection(RnnCell cell) {
  switch (cell) {
    case RnnCell::LSTM:
      return 8;
    case RnnCell::GRU:
      return 6;
    case RnnCell::RELU:
    case RnnCell::TANH:
      return 2;
  }
  return 0;
}

int validateRnnShape(const char* operation, const RnnShape& shape) {
  if (shape.maxSequenceLength < 1 || shape.batch < 1 || shape.inputSize < 1 || shape.hiddenSize < 1)
    return internalFailure(operation, "RNN dimensions must be positive", -3002);
  if (elementSize(shape.dataType) == 0) return internalFailure(operation, "unsupported RNN data type", -3002);
  return 0;
}

// An uninitialized tensor descriptor that MIOpen's RNN parameter queries populate.
struct OwnedTensorDescriptor {
  OwnedTensorDescriptor() {
    const auto status = miopenCreateTensorDescriptor(&value);
    if (status != miopenStatusSuccess) {
      value = nullptr;
      error = miopenFailure("miopenCreateTensorDescriptor", status);
    }
  }
  ~OwnedTensorDescriptor() {
    if (value != nullptr) miopenDestroyTensorDescriptor(value);
  }
  OwnedTensorDescriptor(const OwnedTensorDescriptor&) = delete;
  OwnedTensorDescriptor& operator=(const OwnedTensorDescriptor&) = delete;

  miopenTensorDescriptor_t value = nullptr;
  int error = 0;
};

// One time step of the input, [batch, inputSize] packed: the xDesc MIOpen's RNN parameter
// queries (miopenGetRNNParamsSize / miopenGetRNNLayerParamOffset / miopenSetRNNLayerParam) read
// the input vector length from.
struct RnnStepDescriptor {
  explicit RnnStepDescriptor(const RnnShape& shape) {
    miopenDataType_t element;
    if (!toMIOpenDataType(shape.dataType, element)) {
      error = internalFailure("MIOpen RNN step descriptor", "unsupported data type", -3002);
      return;
    }
    int dims[2] = {shape.batch, shape.inputSize};
    int strides[2] = {shape.inputSize, 1};
    auto status = miopenCreateTensorDescriptor(&value);
    if (status == miopenStatusSuccess)
      status = miopenSetTensorDescriptor(value, element, 2, dims, strides);
    if (status != miopenStatusSuccess) error = miopenFailure("MIOpen RNN step descriptor", status);
  }
  ~RnnStepDescriptor() {
    if (value != nullptr) miopenDestroyTensorDescriptor(value);
  }
  RnnStepDescriptor(const RnnStepDescriptor&) = delete;
  RnnStepDescriptor& operator=(const RnnStepDescriptor&) = delete;

  miopenTensorDescriptor_t value = nullptr;
  int error = 0;
};

// One physical layer (the DENSE_RECURRENCE ops are single-layer cells), linear input, biases
// always on (a zeroed weight space supplies every bias the caller leaves nullptr), MIOpen's
// default algorithm, padded sequence I/O.
struct RnnDescriptor {
  explicit RnnDescriptor(const RnnShape& shape) {
    miopenDataType_t element;
    if (!toMIOpenDataType(shape.dataType, element)) {
      error = internalFailure("MIOpen RNN descriptor", "unsupported data type", -3002);
      return;
    }
    auto status = miopenCreateRNNDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSetRNNDescriptor(value, shape.hiddenSize, 1, miopenRNNlinear,
                                      shape.bidirectional ? miopenRNNbidirection : miopenRNNunidirection,
                                      toMIOpenRnnMode(shape.cell), miopenRNNwithBias, miopenRNNdefault, element);
    }
    if (status == miopenStatusSuccess) status = miopenSetRNNPaddingMode(value, miopenRNNIOWithPadding);
    if (status != miopenStatusSuccess) error = miopenFailure("MIOpen RNN descriptor", status);
  }
  ~RnnDescriptor() {
    if (value != nullptr) miopenDestroyRNNDescriptor(value);
  }
  RnnDescriptor(const RnnDescriptor&) = delete;
  RnnDescriptor& operator=(const RnnDescriptor&) = delete;

  miopenRNNDescriptor_t value = nullptr;
  int error = 0;
};

// x / y as a padded sequence tensor. `lengths` nullptr: every sample runs the full length.
struct RnnSeqDescriptor {
  RnnSeqDescriptor(const RnnShape& shape, int vectorSize, const int* lengths) {
    miopenDataType_t element;
    if (!toMIOpenDataType(shape.dataType, element)) {
      error = internalFailure("MIOpen RNN sequence descriptor", "unsupported data type", -3002);
      return;
    }
    std::vector<int> full;
    if (lengths == nullptr) {
      full.assign(static_cast<size_t>(shape.batch), shape.maxSequenceLength);
      lengths = full.data();
    }
    auto status = miopenCreateSeqTensorDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSetRNNDataSeqTensorDescriptor(
          value, element,
          shape.layout == RnnLayout::SEQUENCE_MAJOR ? miopenRNNDataSeqMajorPadded : miopenRNNDataBatchMajorPadded,
          shape.maxSequenceLength, shape.batch, vectorSize, lengths, nullptr);
    }
    if (status != miopenStatusSuccess) error = miopenFailure("MIOpen RNN sequence descriptor", status);
  }
  ~RnnSeqDescriptor() {
    if (value != nullptr) miopenDestroySeqTensorDescriptor(value);
  }
  RnnSeqDescriptor(const RnnSeqDescriptor&) = delete;
  RnnSeqDescriptor& operator=(const RnnSeqDescriptor&) = delete;

  miopenSeqTensorDescriptor_t value = nullptr;
  int error = 0;
};

// The rank, dims and strides MIOpen reports for a descriptor it populated.
int describedLayout(const char* operation, miopenTensorDescriptor_t descriptor, int& rank, int (&dims)[8],
                    int (&strides)[8]) {
  rank = 0;
  // miopenGetTensorDescriptorSize reports the descriptor's number of dimensions
  auto status = miopenGetTensorDescriptorSize(descriptor, &rank);
  if (status != miopenStatusSuccess) return miopenFailure(operation, status);
  if (rank < 1 || rank > 8) return internalFailure(operation, "unexpected descriptor rank " + std::to_string(rank), -3002);
  miopenDataType_t dataType = miopenFloat;
  status = miopenGetTensorDescriptor(descriptor, &dataType, dims, strides);
  if (status != miopenStatusSuccess) return miopenFailure(operation, status);
  return 0;
}

// See rnnParameterLayout in miopenBridge.h: every matrix dense row-major [hiddenSize, inner], every
// bias a dense hiddenSize vector (any rank whose non-unit extent is hiddenSize).
int proveRnnParameterLayout(const RnnShape& shape, miopenRNNDescriptor_t rnn, miopenTensorDescriptor_t step) {
  const int params = rnnParamsPerDirection(shape.cell);
  const int inputParams = params / 2;
  const int directions = shape.bidirectional ? 2 : 1;
  for (int direction = 0; direction < directions; ++direction) {
    for (int param = 0; param < params; ++param) {
      const int inner = param < inputParams ? shape.inputSize : shape.hiddenSize;
      OwnedTensorDescriptor matrix;
      if (matrix.error != 0) return matrix.error;
      auto status = miopenGetRNNLayerParamOffset(rnn, direction, step, param, matrix.value, nullptr);
      if (status != miopenStatusSuccess) return miopenFailure("miopenGetRNNLayerParamOffset", status);
      int rank = 0;
      int dims[8] = {0};
      int strides[8] = {0};
      int error = describedLayout("MIOpen RNN parameter layout", matrix.value, rank, dims, strides);
      if (error != 0) return error;
      if (rank != 2 || dims[0] != shape.hiddenSize || dims[1] != inner || strides[1] != 1 || strides[0] != inner) {
        return internalFailure("MIOpen RNN parameter layout",
                               "paramID " + std::to_string(param) + " of direction " + std::to_string(direction) +
                                   " is not a dense row-major [hiddenSize, " + std::to_string(inner) + "] matrix",
                               -3004);
      }

      OwnedTensorDescriptor bias;
      if (bias.error != 0) return bias.error;
      status = miopenGetRNNLayerBiasOffset(rnn, direction, step, param, bias.value, nullptr);
      if (status != miopenStatusSuccess) return miopenFailure("miopenGetRNNLayerBiasOffset", status);
      error = describedLayout("MIOpen RNN bias layout", bias.value, rank, dims, strides);
      if (error != 0) return error;
      long long elements = 1;
      bool unitStride = true;
      for (int i = 0; i < rank; ++i) {
        elements *= dims[i];
        if (dims[i] != 1 && strides[i] != 1) unitStride = false;
      }
      if (elements != shape.hiddenSize || !unitStride) {
        return internalFailure("MIOpen RNN bias layout",
                               "biasID " + std::to_string(param) + " of direction " + std::to_string(direction) +
                                   " is not a dense hiddenSize vector",
                               -3004);
      }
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

int activationBackward(int deviceId, void* stream, const Tensor4D& tensor,
                       const void* input, const void* gradOutput, void* gradInput,
                       ActivationMode mode, double alpha, double beta, double gamma,
                       bool graphCaptureActive) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor descriptor(tensor);
  ActivationDescriptor activation(mode, alpha, beta, gamma);
  status = requireDescriptors({descriptor.error, activation.error});
  if (status != 0) return status;

  const size_t forwardBytes = tensorBytes(tensor);
  if (forwardBytes == 0) {
    return internalFailure("activationBackward", "invalid tensor byte size", -3001);
  }
  Workspace forwardOutput(context, forwardBytes, graphCaptureActive);
  if (forwardOutput.error != 0) return forwardOutput.error;

  float scale = 1.0f;
  float shift = 0.0f;
  auto callStatus = miopenActivationForward(
      context->handle, activation.value,
      &scale, descriptor.value, input,
      &shift, descriptor.value, forwardOutput.data);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenActivationForward(backward preparation)", callStatus);
  }

  callStatus = miopenActivationBackward(
      context->handle, activation.value,
      &scale, descriptor.value, forwardOutput.data,
      descriptor.value, gradOutput,
      descriptor.value, input,
      &shift, descriptor.value, gradInput);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenActivationBackward", callStatus);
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

// ADR-0159 NORM epilogue work: forward-inference batchnorm + activation through a REAL MIOpen
// fusion plan (miopenCreateFusionPlan / miopenCreateOpBatchNormInference /
// miopenCreateOpActivationForward / miopenCompileFusionPlan / miopenExecuteFusionPlan_v2) instead
// of the two separate kernel launches batchNormForwardInference + activationForward would need.
// The compiled plan is cached on the DeviceContext (NormActivationFusionPlan above) keyed by the
// exact tensor shapes/dtypes and activation parameters, so the (host-side, potentially
// JIT-triggering) compile happens at most once per distinct shape, not once per call.
//
// miopenCompileFusionPlan is itself the vendor's capability negotiation: not every
// shape/dtype/activation combination has a registered fused solver. A declined compile is
// reported back through `*outcome = DECLINED_UNSUPPORTED` (a deterministic, cacheable decision,
// never an error) and the caller must then run the existing unfused path (batchNormForwardInference
// followed by a separate activationForward) itself -- a second but equally valid way to apply the
// activation exactly once. A non-zero return is ALWAYS a genuine error (allocation failure, bad
// parameter, internal error, or a compiled plan's execute failing) -- never how a decline is
// signalled, and a real error is never absorbed into one.
int batchNormForwardInferenceFusedActivation(int deviceId, void* stream, const Tensor4D& tensor,
                                             const Tensor4D& parameterTensor,
                                             const void* input, void* output,
                                             const void* scale, const void* bias,
                                             const void* mean, const void* variance, double epsilon,
                                             ActivationMode activationMode, double activationAlpha,
                                             double activationBeta, double activationGamma,
                                             bool graphCaptureActive, FusionOutcome* outcome,
                                             bool* freshDecision) {
  gLastError.clear();
  *outcome = FusionOutcome::DECLINED_UNSUPPORTED;
  *freshDecision = false;
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  TensorDescriptor dataDescriptor(tensor);
  TensorDescriptor parameterDescriptor(parameterTensor);
  status = requireDescriptors({dataDescriptor.error, parameterDescriptor.error});
  if (status != 0) return status;

  NormActivationFusionPlan* cached = nullptr;
  for (auto& entry : context->normActivationFusionPlans) {
    if (entry.matches(tensor, parameterTensor, activationMode, activationAlpha, activationBeta, activationGamma,
                      epsilon)) {
      cached = &entry;
      break;
    }
  }

  // ADR-0155 Section 5 (see the declaration's own doc comment, miopenBridge.h): a cache miss's
  // compile step benchmarks solvers and is not legal mid-capture. Decline for THIS call only --
  // never cache the decline, so a later call outside capture can still compile and cache the real
  // plan for this shape.
  if (cached == nullptr && graphCaptureActive) {
    *outcome = FusionOutcome::DECLINED_CAPTURE_MISS;
    return 0;
  }

  if (cached == nullptr) {
    NormActivationFusionPlan built;
    built.dataType = tensor.dataType;
    built.n = tensor.n;
    built.c = tensor.c;
    built.h = tensor.h;
    built.w = tensor.w;
    built.paramDataType = parameterTensor.dataType;
    built.paramN = parameterTensor.n;
    built.paramC = parameterTensor.c;
    built.paramH = parameterTensor.h;
    built.paramW = parameterTensor.w;
    built.activationMode = activationMode;
    built.activationAlpha = activationAlpha;
    built.activationBeta = activationBeta;
    built.activationGamma = activationGamma;
    built.epsilon = epsilon;

    auto planStatus = miopenCreateFusionPlan(&built.plan, miopenVerticalFusion, dataDescriptor.value);
    if (planStatus == miopenStatusSuccess)
      planStatus = miopenCreateOpBatchNormInference(built.plan, &built.bnOp, miopenBNSpatial,
                                                     parameterDescriptor.value);
    if (planStatus == miopenStatusSuccess)
      planStatus =
          miopenCreateOpActivationForward(built.plan, &built.activOp, toMIOpenActivation(activationMode));
    if (planStatus == miopenStatusSuccess) planStatus = miopenCompileFusionPlan(context->handle, built.plan);

    if (planStatus != miopenStatusSuccess && !miopenFusionDeclined(planStatus)) {
      // A REAL error (allocation failure, bad parameter, internal error, ...), not MIOpen's own
      // deterministic capability negotiation -- never fall through to the unfused path, which
      // would silently mask it.
      if (built.plan != nullptr) miopenDestroyFusionPlan(built.plan);
      return miopenFailure("miopenCompileFusionPlan(batchnorm+activation)", planStatus);
    }
    built.compiledOk = planStatus == miopenStatusSuccess;
    if (!built.compiledOk && built.plan != nullptr) {
      // Declined (miopenStatusUnsupportedOp/NotImplemented): nothing to execute with, but the
      // plan object itself still needs destroying -- cache only the negative shape key, not a
      // dangling handle.
      miopenDestroyFusionPlan(built.plan);
      built.plan = nullptr;
      built.bnOp = nullptr;
      built.activOp = nullptr;
    }
    context->normActivationFusionPlans.push_back(built);
    cached = &context->normActivationFusionPlans.back();
    *freshDecision = true;
  }

  if (!cached->compiledOk) {
    *outcome = FusionOutcome::DECLINED_UNSUPPORTED;
    return 0;  // the caller runs the unfused path -- a valid selected schedule, not a fallback
  }

  miopenOperatorArgs_t args = nullptr;
  auto argsStatus = miopenCreateOperatorArgs(&args);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (argsStatus == miopenStatusSuccess) {
    argsStatus = miopenSetOpArgsBatchNormInference(args, cached->bnOp, &alpha, &beta, scale, bias, mean, variance,
                                                   epsilon);
  }
  if (argsStatus == miopenStatusSuccess) {
    argsStatus = miopenSetOpArgsActivForward(args, cached->activOp, &alpha, &beta, activationAlpha, activationBeta,
                                             activationGamma);
  }
  if (argsStatus == miopenStatusSuccess) {
#if defined(SD_MIOPEN_HAS_EXECUTE_FUSION_PLAN_V2)
    argsStatus = miopenExecuteFusionPlan_v2(context->handle, cached->plan, dataDescriptor.value, input,
                                            dataDescriptor.value, output, args, nullptr, 0);
#else
    argsStatus = miopenExecuteFusionPlan(context->handle, cached->plan, dataDescriptor.value, input,
                                         dataDescriptor.value, output, args);
#endif
  }
  if (args != nullptr) miopenDestroyOperatorArgs(args);
  if (argsStatus != miopenStatusSuccess) {
    // Unlike a declined COMPILE, a failed EXECUTE of an already-compiled plan (bad args, a transient
    // resource failure) is always a real error: the plan was declared capable of this shape, so silently
    // falling back here would risk running the activation twice (once from a partially-executed
    // fused call, once from the caller's own unfused fallback) with no way to tell which op bodies
    // actually ran.
    return miopenFailure("miopenExecuteFusionPlan_v2(batchnorm+activation)", argsStatus);
  }
  *outcome = FusionOutcome::FUSED;
  return 0;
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
                    const void* forwardOutput, const void* gradOutput,
                    void* gradInput, bool logSoftmax) {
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
  // y is the caller's forward result (miopenBridge.h): re-running the forward here would hand the
  // backward softmax(y) instead of y.
  auto callStatus = miopenSoftmaxBackward_V2(
      context->handle, &alpha,
      descriptor.value, forwardOutput,
      descriptor.value, gradOutput,
      &beta, descriptor.value, gradInput,
      algorithm, MIOPEN_SOFTMAX_MODE_CHANNEL);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenSoftmaxBackward_V2", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

struct LRNDescriptor {
  LRNDescriptor(unsigned int windowSize, double alpha, double beta, double bias) {
    auto status = miopenCreateLRNDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSetLRNDescriptor(value, miopenLRNCrossChannel, windowSize, alpha, beta, bias);
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen LRN descriptor", status);
    }
  }

  ~LRNDescriptor() {
    if (value != nullptr) miopenDestroyLRNDescriptor(value);
  }

  LRNDescriptor(const LRNDescriptor&) = delete;
  LRNDescriptor& operator=(const LRNDescriptor&) = delete;

  miopenLRNDescriptor_t value = nullptr;
  int error = 0;
};

int lrnForward(int deviceId, void* stream, const TensorND& tensor,
               const void* input, void* output,
               int windowSize, double alpha, double beta, double bias) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor descriptor(tensor);
  if (descriptor.error != 0) return descriptor.error;

  LRNDescriptor lrnDescriptor(static_cast<unsigned int>(windowSize), alpha, beta, bias);
  if (lrnDescriptor.error != 0) return lrnDescriptor.error;

  float alphaScale = 1.0f;
  float betaScale = 0.0f;
  auto callStatus = miopenLRNForward(
      context->handle, lrnDescriptor.value,
      &alphaScale, descriptor.value, input,
      &betaScale, descriptor.value, output,
      /*do_backward=*/false, /*workspace=*/nullptr);
  if (callStatus != miopenStatusSuccess) {
    return miopenFailure("miopenLRNForward", callStatus);
  }
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

int lrnBackward(int deviceId, void* stream, const TensorND& inputTensor, const TensorND& gradOutputTensor,
                const TensorND& gradInputTensor, const void* input, const void* gradOutput, void* gradInput,
                int windowSize, double alpha, double beta, double bias, bool graphCaptureActive) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor xDescriptor(inputTensor);
  if (xDescriptor.error != 0) return xDescriptor.error;
  NdTensorDescriptor dyDescriptor(gradOutputTensor);
  if (dyDescriptor.error != 0) return dyDescriptor.error;
  NdTensorDescriptor dxDescriptor(gradInputTensor);
  if (dxDescriptor.error != 0) return dxDescriptor.error;

  LRNDescriptor lrnDescriptor(static_cast<unsigned int>(windowSize), alpha, beta, bias);
  if (lrnDescriptor.error != 0) return lrnDescriptor.error;

  // The forward output y shares x's layout (descriptor and byte span) in stream-ordered scratch.
  const size_t forwardBytes = tensorBytes(inputTensor);
  if (forwardBytes == 0) return internalFailure("lrnBackward", "invalid tensor byte size", -3001);
  Workspace forwardOutput(context, forwardBytes, graphCaptureActive);
  if (forwardOutput.error != 0) return forwardOutput.error;

  size_t workspaceBytes = 0;
  auto callStatus = miopenLRNGetWorkSpaceSize(xDescriptor.value, &workspaceBytes);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenLRNGetWorkSpaceSize", callStatus);
  Workspace workspace(context, workspaceBytes, graphCaptureActive);
  if (workspace.error != 0) return workspace.error;

  float alphaScale = 1.0f;
  float betaScale = 0.0f;
  callStatus = miopenLRNForward(context->handle, lrnDescriptor.value, &alphaScale, xDescriptor.value, input,
                                &betaScale, xDescriptor.value, forwardOutput.data,
                                /*do_backward=*/true, workspace.data);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenLRNForward(backward preparation)", callStatus);

  callStatus = miopenLRNBackward(context->handle, lrnDescriptor.value, &alphaScale, xDescriptor.value,
                                 forwardOutput.data, dyDescriptor.value, gradOutput, xDescriptor.value, input,
                                 &betaScale, dxDescriptor.value, gradInput, workspace.data);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenLRNBackward", callStatus);
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

struct ReduceTensorDescriptor {
  ReduceTensorDescriptor(IndexReduceOp op, miopenDataType_t computeType) {
    auto status = miopenCreateReduceTensorDescriptor(&value);
    if (status == miopenStatusSuccess) {
      status = miopenSetReduceTensorDescriptor(
          value, op == IndexReduceOp::MAX ? MIOPEN_REDUCE_TENSOR_MAX : MIOPEN_REDUCE_TENSOR_MIN,
          computeType, MIOPEN_NOT_PROPAGATE_NAN, MIOPEN_REDUCE_TENSOR_FLATTENED_INDICES,
          MIOPEN_32BIT_INDICES);
    }
    if (status != miopenStatusSuccess) {
      error = miopenFailure("MIOpen reduce tensor descriptor", status);
    }
  }

  ~ReduceTensorDescriptor() {
    if (value != nullptr) miopenDestroyReduceTensorDescriptor(value);
  }

  ReduceTensorDescriptor(const ReduceTensorDescriptor&) = delete;
  ReduceTensorDescriptor& operator=(const ReduceTensorDescriptor&) = delete;

  miopenReduceTensorDescriptor_t value = nullptr;
  int error = 0;
};

int reduceTensorIndices(int deviceId, void* stream, const TensorND& inputTensor,
                        const TensorND& reducedTensor, const void* input,
                        void* indices, size_t indicesBytes, IndexReduceOp op,
                        bool graphCaptureActive) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor reducedDescriptor(reducedTensor);
  // FLOAT32 data folds in FLOAT32; DOUBLE is not a MIOpen reduce data type.
  ReduceTensorDescriptor reduceDescriptor(op, miopenFloat);
  status = requireDescriptors({inputDescriptor.error, reducedDescriptor.error, reduceDescriptor.error});
  if (status != 0) return status;

  size_t requiredIndexBytes = 0;
  auto callStatus = miopenGetReductionIndicesSize(context->handle, reduceDescriptor.value,
                                                  inputDescriptor.value, reducedDescriptor.value,
                                                  &requiredIndexBytes);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetReductionIndicesSize", callStatus);
  if (requiredIndexBytes > indicesBytes) {
    return internalFailure("miopenReduceTensor",
                           "MIOpen asks for " + std::to_string(requiredIndexBytes) +
                               " index bytes; the INT32 result holds " + std::to_string(indicesBytes),
                           -3002);
  }
  size_t workspaceBytes = 0;
  callStatus = miopenGetReductionWorkspaceSize(context->handle, reduceDescriptor.value,
                                               inputDescriptor.value, reducedDescriptor.value,
                                               &workspaceBytes);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetReductionWorkspaceSize", callStatus);

  Workspace workspace(context, workspaceBytes, graphCaptureActive);
  if (workspace.error != 0) return workspace.error;
  // The reduced VALUE miopenReduceTensor writes beside the indices: scratch
  // the op never reads, released in stream order with the workspace.
  Workspace reducedValue(context, tensorBytes(reducedTensor), graphCaptureActive);
  if (reducedValue.error != 0) return reducedValue.error;
  if (reducedValue.data == nullptr) {
    return internalFailure("miopenReduceTensor", "the reduced value tensor spans no bytes", -3002);
  }

  float alpha = 1.0f;
  float beta = 0.0f;
  callStatus = miopenReduceTensor(context->handle, reduceDescriptor.value, indices, requiredIndexBytes,
                                  workspace.data, workspaceBytes, &alpha, inputDescriptor.value, input,
                                  &beta, reducedDescriptor.value, reducedValue.data);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenReduceTensor", callStatus);
  return 0;  // enqueued on the op stream
}

int convolutionForwardNd(int deviceId, void* stream,
                         const TensorND& inputTensor,
                         const TensorND& weightsTensor,
                         const TensorND& outputTensor,
                         const ConvolutionND& convolution,
                         const void* input, const void* weights,
                         void* output, const TensorND* biasTensor,
                         const void* bias, bool graphCaptureActive) {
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
      biasDescriptor != nullptr ? biasDescriptor->value : nullptr, bias,
      graphCaptureActive);
  if (status != 0) return status;
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

// ADR-0159 B6 item 3: convolution + optional bias + activation as ONE real MIOpen fusion plan
// (ConvActivationFusionPlan above), replacing convolutionForwardNd's own conv[+bias] bridge call
// followed by a separate activationForward call. `*outcome`/`*freshDecision` follow
// batchNormForwardInferenceFusedActivation's own contract exactly (FusionOutcome, miopenBridge.h):
// FUSED executed one kernel; DECLINED_UNSUPPORTED (a deterministic, cached decision -- including
// the common NCHW-layout case, see below) and DECLINED_CAPTURE_MISS (never cached) both mean
// NOTHING here was executed and the caller falls back to convolutionForwardNd followed by its own
// separate activationForward, a second but equally valid way to apply the activation exactly
// once. A nonzero return is ALWAYS a genuine error -- never how a decline is signalled, and never
// absorbed from a real error.
//
// MIOpen conv fusion plans are documented to compile only for certain tensor layouts (NHWC-
// leaning); an NCHW caller's compile will often legitimately decline here (miopenStatusUnsupportedOp)
// -- that is the vendor's own capability negotiation, not a bug, and is handled by the same
// compiledOk-cached decline path as any other unsupported shape/dtype/activation combination. No
// layout special-casing is needed on top of it.
int convolutionForwardNdFusedActivation(int deviceId, void* stream, const TensorND& inputTensor,
                                        const TensorND& weightsTensor, const TensorND& outputTensor,
                                        const ConvolutionND& convolution, const void* input,
                                        const void* weights, void* output, const TensorND* biasTensor,
                                        const void* bias, ActivationMode activationMode,
                                        double activationAlpha, double activationBeta,
                                        double activationGamma, bool graphCaptureActive,
                                        FusionOutcome* outcome, bool* freshDecision) {
  gLastError.clear();
  *outcome = FusionOutcome::DECLINED_UNSUPPORTED;
  *freshDecision = false;
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor weightsDescriptor(weightsTensor);
  NdTensorDescriptor outputDescriptor(outputTensor);
  NdConvolutionDescriptor convolutionDescriptor(convolution);
  status = requireDescriptors({inputDescriptor.error, weightsDescriptor.error, outputDescriptor.error,
                               convolutionDescriptor.error});
  if (status != 0) return status;

  const bool hasBias = biasTensor != nullptr && bias != nullptr;
  std::unique_ptr<NdTensorDescriptor> biasDescriptor;
  if (hasBias) {
    biasDescriptor = std::make_unique<NdTensorDescriptor>(*biasTensor);
    if (biasDescriptor->error != 0) return biasDescriptor->error;
  }

  ConvActivationFusionPlan* cached = nullptr;
  for (auto& entry : context->convActivationFusionPlans) {
    if (entry.matches(inputTensor, weightsTensor, outputTensor, hasBias ? biasTensor : nullptr, convolution,
                      activationMode, activationAlpha, activationBeta, activationGamma)) {
      cached = &entry;
      break;
    }
  }

  // ADR-0155 Section 5 (see batchNormForwardInferenceFusedActivation above / this function's own
  // doc comment): never compile mid-capture, never cache a capture-time decline.
  if (cached == nullptr && graphCaptureActive) {
    *outcome = FusionOutcome::DECLINED_CAPTURE_MISS;
    return 0;
  }

  if (cached == nullptr) {
    ConvActivationFusionPlan built;
    built.inputDataType = inputTensor.dataType;
    built.inputRank = inputTensor.rank;
    for (int i = 0; i < inputTensor.rank; ++i) {
      built.inputDims[i] = inputTensor.dims[i];
      built.inputStrides[i] = inputTensor.strides[i];
    }
    built.weightsDataType = weightsTensor.dataType;
    built.weightsRank = weightsTensor.rank;
    for (int i = 0; i < weightsTensor.rank; ++i) {
      built.weightsDims[i] = weightsTensor.dims[i];
      built.weightsStrides[i] = weightsTensor.strides[i];
    }
    built.outputDataType = outputTensor.dataType;
    built.outputRank = outputTensor.rank;
    for (int i = 0; i < outputTensor.rank; ++i) {
      built.outputDims[i] = outputTensor.dims[i];
      built.outputStrides[i] = outputTensor.strides[i];
    }
    built.hasBias = hasBias;
    if (hasBias) {
      built.biasDataType = biasTensor->dataType;
      built.biasRank = biasTensor->rank;
      for (int i = 0; i < biasTensor->rank; ++i) {
        built.biasDims[i] = biasTensor->dims[i];
        built.biasStrides[i] = biasTensor->strides[i];
      }
    }
    built.convSpatialDims = convolution.spatialDims;
    built.convGroups = convolution.groups;
    for (int i = 0; i < convolution.spatialDims; ++i) {
      built.convPads[i] = convolution.pads[i];
      built.convStrides[i] = convolution.strides[i];
      built.convDilations[i] = convolution.dilations[i];
    }
    built.activationMode = activationMode;
    built.activationAlpha = activationAlpha;
    built.activationBeta = activationBeta;
    built.activationGamma = activationGamma;

    auto planStatus = miopenCreateFusionPlan(&built.plan, miopenVerticalFusion, inputDescriptor.value);
    if (planStatus == miopenStatusSuccess)
      planStatus = miopenCreateOpConvForward(built.plan, &built.convOp, convolutionDescriptor.value,
                                             weightsDescriptor.value);
    if (planStatus == miopenStatusSuccess && hasBias)
      planStatus = miopenCreateOpBiasForward(built.plan, &built.biasOp, biasDescriptor->value);
    if (planStatus == miopenStatusSuccess)
      planStatus =
          miopenCreateOpActivationForward(built.plan, &built.activOp, toMIOpenActivation(activationMode));
    if (planStatus == miopenStatusSuccess) planStatus = miopenCompileFusionPlan(context->handle, built.plan);

    if (planStatus != miopenStatusSuccess && !miopenFusionDeclined(planStatus)) {
      // A REAL error, not MIOpen's own deterministic capability negotiation -- never fall through
      // to the unfused path, which would silently mask it.
      if (built.plan != nullptr) miopenDestroyFusionPlan(built.plan);
      return miopenFailure("miopenCompileFusionPlan(convolution+bias+activation)", planStatus);
    }
    built.compiledOk = planStatus == miopenStatusSuccess;
    if (!built.compiledOk && built.plan != nullptr) {
      // Declined (miopenStatusUnsupportedOp/NotImplemented, including the common NCHW-layout
      // case): nothing to execute with, but the plan object itself still needs destroying --
      // cache only the negative shape key, not a dangling handle (same discipline as
      // NormActivationFusionPlan above).
      miopenDestroyFusionPlan(built.plan);
      built.plan = nullptr;
      built.convOp = nullptr;
      built.biasOp = nullptr;
      built.activOp = nullptr;
    }
    context->convActivationFusionPlans.push_back(built);
    cached = &context->convActivationFusionPlans.back();
    *freshDecision = true;
  }

  if (!cached->compiledOk) {
    *outcome = FusionOutcome::DECLINED_UNSUPPORTED;
    return 0;  // the caller runs the unfused path -- a valid selected schedule, not a fallback
  }

  miopenOperatorArgs_t args = nullptr;
  auto argsStatus = miopenCreateOperatorArgs(&args);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (argsStatus == miopenStatusSuccess)
    argsStatus = miopenSetOpArgsConvForward(args, cached->convOp, &alpha, &beta, weights);
  if (argsStatus == miopenStatusSuccess && cached->hasBias)
    argsStatus = miopenSetOpArgsBiasForward(args, cached->biasOp, &alpha, &beta, bias);
  if (argsStatus == miopenStatusSuccess)
    argsStatus = miopenSetOpArgsActivForward(args, cached->activOp, &alpha, &beta, activationAlpha,
                                             activationBeta, activationGamma);
  if (argsStatus == miopenStatusSuccess) {
#if defined(SD_MIOPEN_HAS_EXECUTE_FUSION_PLAN_V2)
    argsStatus = miopenExecuteFusionPlan_v2(context->handle, cached->plan, inputDescriptor.value, input,
                                            outputDescriptor.value, output, args, nullptr, 0);
#else
    argsStatus = miopenExecuteFusionPlan(context->handle, cached->plan, inputDescriptor.value, input,
                                         outputDescriptor.value, output, args);
#endif
  }
  if (args != nullptr) miopenDestroyOperatorArgs(args);
  if (argsStatus != miopenStatusSuccess) {
    // Unlike a failed COMPILE, a failed EXECUTE of an already-compiled plan is a real error (same
    // reasoning as batchNormForwardInferenceFusedActivation above): silently falling back here
    // would risk double-applying the bias/activation.
    return miopenFailure("miopenExecuteFusionPlan_v2(convolution+bias+activation)", argsStatus);
  }
  *outcome = FusionOutcome::FUSED;
  return 0;
}

int convolutionBackwardNd(int deviceId, void* stream,
                          const TensorND& inputTensor,
                          const TensorND& weightsTensor,
                          const TensorND& gradOutputTensor,
                          const ConvolutionND& convolution,
                          const void* input, const void* weights,
                          const void* gradOutput, void* gradInput,
                          void* gradWeights, const TensorND* gradBiasTensor,
                          void* gradBias, bool graphCaptureActive) {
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
      biasDescriptor != nullptr ? gradBias : nullptr, graphCaptureActive);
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
                    void* gradInput, bool graphCaptureActive) {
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
  Workspace indices(context, indexBytes, graphCaptureActive);
  if (indices.error != 0) return indices.error;

  const size_t forwardBytes = tensorBytes(outputTensor);
  if (forwardBytes == 0) {
    return internalFailure("poolingBackward", "invalid output tensor byte size", -3001);
  }
  Workspace forwardOutput(context, forwardBytes, graphCaptureActive);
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

bool poolingDtypeUsable(int deviceId, void* stream, const PoolingND& pooling, const TensorND& inputTensor,
                        const TensorND& outputTensor) {
  gLastError.clear();
  int status = 0;
  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return false;

  for (const auto& cached : context->poolingDtypeProbes)
    if (cached.matches(inputTensor, outputTensor, pooling)) return cached.usable;

  NdTensorDescriptor inputDescriptor(inputTensor);
  NdTensorDescriptor outputDescriptor(outputTensor);
  PoolingDescriptor poolingDescriptor(pooling, inputTensor);
  bool usable = false;
  if (inputDescriptor.error == 0 && outputDescriptor.error == 0 && poolingDescriptor.error == 0) {
    size_t probeBytes = 0;
    usable = miopenPoolingGetWorkSpaceSizeV2(poolingDescriptor.value, outputDescriptor.value, &probeBytes) ==
             miopenStatusSuccess;
  }

  PoolingDtypeProbe built;
  built.inputDataType = inputTensor.dataType;
  built.inputRank = inputTensor.rank;
  for (int i = 0; i < inputTensor.rank; ++i) built.inputDims[i] = inputTensor.dims[i];
  built.outputDataType = outputTensor.dataType;
  built.outputRank = outputTensor.rank;
  for (int i = 0; i < outputTensor.rank; ++i) built.outputDims[i] = outputTensor.dims[i];
  built.mode = pooling.mode;
  built.poolSpatialDims = pooling.spatialDims;
  for (int i = 0; i < pooling.spatialDims; ++i) {
    built.poolKernel[i] = pooling.kernel[i];
    built.poolPads[i] = pooling.pads[i];
    built.poolStrides[i] = pooling.strides[i];
  }
  built.usable = usable;
  context->poolingDtypeProbes.push_back(built);
  return usable;
}

int rnnParamCount(RnnCell cell) { return rnnParamsPerDirection(cell); }

int rnnParameterLayout(const RnnShape& shape) {
  gLastError.clear();
  int status = validateRnnShape("rnnParameterLayout", shape);
  if (status != 0) return status;
  RnnDescriptor rnn(shape);
  RnnStepDescriptor step(shape);
  status = requireDescriptors({rnn.error, step.error});
  if (status != 0) return status;
  return proveRnnParameterLayout(shape, rnn.value, step.value);
}

int rnnForward(int deviceId, void* stream, const RnnForwardCall& call, bool graphCaptureActive) {
  gLastError.clear();
  const RnnShape& shape = call.shape;
  int status = validateRnnShape("rnnForward", shape);
  if (status != 0) return status;
  if (call.x == nullptr) return internalFailure("rnnForward", "x is required", -3002);
  const int directions = shape.bidirectional ? 2 : 1;
  const int params = rnnParamsPerDirection(shape.cell);
  for (int direction = 0; direction < directions; ++direction)
    for (int param = 0; param < params; ++param)
      if (call.matrices[direction][param] == nullptr)
        return internalFailure("rnnForward", "every parameter matrix is required", -3002);
  if (call.sequenceLengths != nullptr) {
    for (int sample = 0; sample < shape.batch; ++sample) {
      const int length = call.sequenceLengths[sample];
      if (length < 1 || length > shape.maxSequenceLength)
        return internalFailure("rnnForward",
                               "sequence length " + std::to_string(length) + " of sample " + std::to_string(sample) +
                                   " is outside [1, maxSequenceLength]",
                               -3002);
    }
  }

  auto* context = deviceContext(deviceId, stream, status);
  if (context == nullptr) return status;

  const int outputVector = directions * shape.hiddenSize;
  RnnDescriptor rnn(shape);
  RnnStepDescriptor step(shape);
  RnnSeqDescriptor xDescriptor(shape, shape.inputSize, call.sequenceLengths);
  RnnSeqDescriptor yDescriptor(shape, outputVector, call.sequenceLengths);
  TensorND stateTensor{shape.dataType, 3, {directions, shape.batch, shape.hiddenSize, 0, 0},
                       {shape.batch * shape.hiddenSize, shape.hiddenSize, 1, 0, 0}};
  NdTensorDescriptor stateDescriptor(stateTensor);
  OwnedTensorDescriptor weightDescriptor;
  status = requireDescriptors({rnn.error, step.error, xDescriptor.error, yDescriptor.error, stateDescriptor.error,
                               weightDescriptor.error});
  if (status != 0) return status;

  miopenDataType_t dataType;
  if (!toMIOpenDataType(shape.dataType, dataType)) return internalFailure("rnnForward", "unsupported RNN data type", -3002);
  size_t weightBytes = 0;
  auto callStatus = miopenGetRNNParamsSize(context->handle, rnn.value, step.value, &weightBytes, dataType);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetRNNParamsSize", callStatus);
  callStatus = miopenGetRNNParamsDescriptor(context->handle, rnn.value, step.value, weightDescriptor.value, dataType);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetRNNParamsDescriptor", callStatus);

  // The packed weight space: zeroed first, so every bias the caller leaves nullptr is zero, then
  // each matrix / bias copied into place by MIOpen itself (miopenSetRNNLayerParam/Bias enqueue a
  // tensor copy on the bound op stream).
  Workspace weights(context, weightBytes, graphCaptureActive);
  if (weights.error != 0) return weights.error;
  status = hipFailure("hipMemsetAsync(RNN weight space)", hipMemsetAsync(weights.data, 0, weightBytes, context->stream));
  if (status != 0) return status;
  for (int direction = 0; direction < directions; ++direction) {
    for (int param = 0; param < params; ++param) {
      OwnedTensorDescriptor matrix;
      if (matrix.error != 0) return matrix.error;
      callStatus = miopenGetRNNLayerParamOffset(rnn.value, direction, step.value, param, matrix.value, nullptr);
      if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetRNNLayerParamOffset", callStatus);
      callStatus = miopenSetRNNLayerParam(context->handle, rnn.value, direction, step.value, weightDescriptor.value,
                                          weights.data, param, matrix.value, call.matrices[direction][param]);
      if (callStatus != miopenStatusSuccess) return miopenFailure("miopenSetRNNLayerParam", callStatus);

      if (call.biases[direction][param] == nullptr) continue;
      OwnedTensorDescriptor bias;
      if (bias.error != 0) return bias.error;
      callStatus = miopenGetRNNLayerBiasOffset(rnn.value, direction, step.value, param, bias.value, nullptr);
      if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetRNNLayerBiasOffset", callStatus);
      callStatus = miopenSetRNNLayerBias(context->handle, rnn.value, direction, step.value, weightDescriptor.value,
                                         weights.data, param, bias.value, call.biases[direction][param]);
      if (callStatus != miopenStatusSuccess) return miopenFailure("miopenSetRNNLayerBias", callStatus);
    }
  }

  size_t workspaceBytes = 0;
  size_t reserveBytes = 0;
  callStatus = miopenGetRNNTempSpaceSizes(context->handle, rnn.value, xDescriptor.value, miopenRNNInference,
                                          &workspaceBytes, &reserveBytes);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenGetRNNTempSpaceSizes", callStatus);
  Workspace workspace(context, workspaceBytes, graphCaptureActive);
  if (workspace.error != 0) return workspace.error;
  // inference: reserveBytes is documented zero, but whatever MIOpen asks for is provided
  Workspace reserve(context, reserveBytes, graphCaptureActive);
  if (reserve.error != 0) return reserve.error;

  const size_t rowBytes = static_cast<size_t>(outputVector) * elementSize(shape.dataType);
  const size_t outputBytes =
      static_cast<size_t>(shape.maxSequenceLength) * static_cast<size_t>(shape.batch) * rowBytes;
  // MIOpen requires y; an op that returns no per-step output gets a stream-ordered scratch one
  Workspace scratchOutput(context, call.y == nullptr ? outputBytes : 0, graphCaptureActive);
  if (scratchOutput.error != 0) return scratchOutput.error;
  void* y = call.y != nullptr ? call.y : scratchOutput.data;

  const bool lstm = shape.cell == RnnCell::LSTM;
  callStatus = miopenRNNForward(context->handle, rnn.value, miopenRNNInference, xDescriptor.value, call.x,
                                stateDescriptor.value, call.hx, call.hy, stateDescriptor.value,
                                lstm ? call.cx : nullptr, lstm ? call.cy : nullptr, yDescriptor.value, y,
                                weights.data, weightBytes, workspace.data, workspaceBytes, reserve.data,
                                reserveBytes);
  if (callStatus != miopenStatusSuccess) return miopenFailure("miopenRNNForward", callStatus);
  return 0;  // enqueued on the op stream: stream order, not the host, sequences consumers
}

}  // namespace miopen_bridge
}  // namespace platforms
}  // namespace ops
}  // namespace sd
