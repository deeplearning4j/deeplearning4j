/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef SD_ZLUDA_MIOPEN_BRIDGE_H
#define SD_ZLUDA_MIOPEN_BRIDGE_H

#include <cstddef>

namespace sd {
namespace ops {
namespace platforms {
namespace miopen_bridge {

// This header is deliberately SDK-neutral. CUDA/ZLUDA translation units include
// it without seeing HIP or MIOpen declarations; miopenBridge.cpp is an
// isolated translation unit that owns the native ROCm/MIOpen headers.

enum class DataType : int {
  FLOAT32,
  FLOAT16,
  BFLOAT16,
  INT8,
  INT32
};

enum class ActivationMode : int {
  RELU,
  CLIPPED_RELU,
  LOGISTIC,
  TANH,
  ELU,
  SOFT_RELU
};

struct Tensor4D {
  DataType dataType;
  int n;
  int c;
  int h;
  int w;
};

// Largest tensor rank the N-d entry points accept (N, C plus up to three
// spatial dimensions).
constexpr int kMaxTensorRank = 5;
constexpr int kMaxSpatialDims = 3;

// A rank-3..5 tensor in N, C, spatial... dimension order with explicit element
// strides (miopenSetTensorDescriptor). Unused trailing entries are ignored.
struct TensorND {
  DataType dataType;
  int rank;
  int dims[kMaxTensorRank];
  int strides[kMaxTensorRank];
};

// N-d cross-correlation (ND4J convolution semantics) with symmetric padding.
// groups > 1 is a grouped convolution: input channels and output channels
// are split into `groups` equal, independent blocks.
struct ConvolutionND {
  int spatialDims;
  int pads[kMaxSpatialDims];
  int strides[kMaxSpatialDims];
  int dilations[kMaxSpatialDims];
  int groups;
};

enum class PoolingMode : int {
  MAX,
  // divide by the number of real (non-padding) elements in the window
  AVERAGE_EXCLUDE_PADDING,
  // divide by the full window volume
  AVERAGE_INCLUDE_PADDING
};

// N-d pooling with symmetric padding and no dilation.
struct PoolingND {
  PoolingMode mode;
  int spatialDims;
  int kernel[kMaxSpatialDims];
  int pads[kMaxSpatialDims];
  int strides[kMaxSpatialDims];
};

// Returns a thread-local diagnostic for the most recent nonzero bridge status.
const char* lastError();

// Stream contract (every entry point below):
//   `stream` is the op's own CUDA stream handle (the cudaStream_t value from
//   LaunchContext::getCudaStream()), passed opaquely. ZLUDA represents a
//   CUstream/cudaStream_t with the underlying hipStream_t handle (the same ABI
//   ZludaHipMemoryBridge and HipGraphReplayHandle rely on), so the bridge binds
//   its MIOpen handle to that stream with miopenSetStream and enqueues there.
//   Nothing is synchronized: every call returns once its work is enqueued, so
//   later ND4J work on the same stream is ordered after it by the stream
//   itself, exactly like the cuDNN helpers. Asynchronous kernel faults surface
//   at the stream's next synchronization point. Bridge-owned scratch memory is
//   allocated and released in stream order on `stream`.

int activationForward(int deviceId, void* stream, const Tensor4D& tensor,
                      const void* input, void* output,
                      ActivationMode mode, double alpha,
                      double beta, double gamma);

int batchNormForwardInference(int deviceId, void* stream, const Tensor4D& tensor,
                              const Tensor4D& parameterTensor,
                              const void* input, void* output,
                              const void* scale, const void* bias,
                              const void* mean, const void* variance,
                              double epsilon);

int batchNormBackward(int deviceId, void* stream, const Tensor4D& tensor,
                      const Tensor4D& parameterTensor,
                      const void* input, const void* gradOutput,
                      const void* scale, const void* mean,
                      const void* variance, void* gradInput,
                      void* gradScale, void* gradBias,
                      double epsilon);

int softmaxForward(int deviceId, void* stream, const Tensor4D& tensor,
                   const void* input, void* output, bool logSoftmax);

int softmaxBackward(int deviceId, void* stream, const Tensor4D& tensor,
                    const void* input, const void* gradOutput,
                    void* gradInput, bool logSoftmax);

// N-d (2-D or 3-D, optionally grouped) convolution. weightsTensor is
// [outputChannels, inputChannels / groups, kernel...]. biasTensor, when given,
// is [1, outputChannels, 1...] and is added to the output.
int convolutionForwardNd(int deviceId, void* stream,
                         const TensorND& inputTensor,
                         const TensorND& weightsTensor,
                         const TensorND& outputTensor,
                         const ConvolutionND& convolution,
                         const void* input, const void* weights,
                         void* output, const TensorND* biasTensor,
                         const void* bias);

// Any of gradInput, gradWeights and gradBias may be null to skip that
// gradient. Every requested gradient is fully overwritten.
int convolutionBackwardNd(int deviceId, void* stream,
                          const TensorND& inputTensor,
                          const TensorND& weightsTensor,
                          const TensorND& gradOutputTensor,
                          const ConvolutionND& convolution,
                          const void* input, const void* weights,
                          const void* gradOutput, void* gradInput,
                          void* gradWeights, const TensorND* gradBiasTensor,
                          void* gradBias);

// N-d pooling forward. The output tensor's spatial extents must equal
// floor((in + 2 * pad - kernel) / stride) + 1.
int poolingForward(int deviceId, void* stream,
                   const TensorND& inputTensor,
                   const TensorND& outputTensor,
                   const PoolingND& pooling,
                   const void* input, void* output);

// N-d pooling backward: gradInput (shaped like inputTensor) receives the
// gradient of gradOutput (shaped like outputTensor). Max pooling recomputes
// the forward pass to locate each window's maximum.
int poolingBackward(int deviceId, void* stream,
                    const TensorND& inputTensor,
                    const TensorND& outputTensor,
                    const PoolingND& pooling,
                    const void* input, const void* gradOutput,
                    void* gradInput);

}  // namespace miopen_bridge
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_ZLUDA_MIOPEN_BRIDGE_H
