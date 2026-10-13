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
// @author raver119@gmail.com
//

#ifndef SD_CUDNNUTILS_H
#define SD_CUDNNUTILS_H
#include <cudnn.h>
#include <array/DataTypeUtils.h>
#include <system/common.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/cudnn/CudnnVersionProvider.h>
#include <system/platform_boilerplate.h>
static sd::ops::platforms::VersionProviderRegistrar legacyCudnnVersion(
    sd::ops::platforms::HelperNames::CUDNN,
    sd::ops::platforms::cudnn::CudnnVersionProvider::getInfo);

#include <array/DataBuffer.h>

#include <memory>
#include <tuple>
#include <vector>

// ============================================================================
// cuDNN Version Constants (now centralized in CudnnVersionProvider.h)
// These macros are kept for backward compatibility but should be replaced
// with CudnnVersionProvider methods in new code.
// ============================================================================
// cuDNN 8.0.1+ introduced cudnnSetRNNDescriptor_v8 (new RNN API)
#define CUDNN_NEW_RNN_API_VERSION 8001
#define CUDNN_NEW_RNN_API_VER CUDNN_NEW_RNN_API_VERSION
// cuDNN 7.2.1+ introduced RNN clipping support
#define CUDNN_CLIPPING_API_VERSION 7201
#define CUDNN_CLIPPING_API_VER CUDNN_CLIPPING_API_VERSION
// cuDNN 8.0 introduced cudnnSetCTCLossDescriptor_v8 / cudnnGetCTCLossWorkspaceSize_v8 / cudnnCTCLoss_v8 (labels,
// labelLengths and inputLengths in GPU memory). cuDNN 9 deprecates the _v8 descriptor setter for _v9.
#define CUDNN_CTC_DEVICE_API_VERSION 8000

// Use CudnnVersionProvider for runtime version checks:
//   CudnnVersionProvider::hasSwish()
//   CudnnVersionProvider::hasNewRnnApi()
//   CudnnVersionProvider::isVersionCompatible()

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
// Op macros open SD_NS themselves (platform_boilerplate.h) — the DECLARE list
// must sit outside the file-level wrap or SD_NS nests inside itself.

DECLARE_PLATFORM(conv2d, ENGINE_CUDA);
DECLARE_PLATFORM(conv2d_bp, ENGINE_CUDA);

DECLARE_PLATFORM(conv3dnew, ENGINE_CUDA);
DECLARE_PLATFORM(conv3dnew_bp, ENGINE_CUDA);

DECLARE_PLATFORM(depthwise_conv2d, ENGINE_CUDA);
DECLARE_PLATFORM(depthwise_conv2d_bp, ENGINE_CUDA);

DECLARE_PLATFORM(batchnorm, ENGINE_CUDA);
// No batchnorm_bp helper: cudnnBatchNormalizationBackward differentiates through the statistics of the current
// batch (it recomputes them when no saved mean/inverse-variance is passed), while native batchnorm_bp differentiates
// the op as defined, with the caller's mean and variance (generic/nn/batchnorm.cpp). The two agree only when the
// supplied statistics happen to equal the batch statistics, which a CHECK cannot know without reading the data.

DECLARE_PLATFORM(avgpool2d, ENGINE_CUDA);
DECLARE_PLATFORM(avgpool2d_bp, ENGINE_CUDA);

DECLARE_PLATFORM(maxpool2d, ENGINE_CUDA);
DECLARE_PLATFORM(maxpool2d_bp, ENGINE_CUDA);

DECLARE_PLATFORM(avgpool3dnew, ENGINE_CUDA);
DECLARE_PLATFORM(avgpool3dnew_bp, ENGINE_CUDA);

DECLARE_PLATFORM(maxpool3dnew, ENGINE_CUDA);
DECLARE_PLATFORM(maxpool3dnew_bp, ENGINE_CUDA);

DECLARE_PLATFORM(lstmLayer, ENGINE_CUDA);

// CTC runs only on the cuDNN 8+ device-memory API (cudnnCTCLoss_v8): labels and lengths stay on the GPU.
#if CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
DECLARE_PLATFORM(ctc_loss, ENGINE_CUDA);
DECLARE_PLATFORM(ctc_loss_grad, ENGINE_CUDA);
#endif

// Softmax operations
DECLARE_PLATFORM(softmax, ENGINE_CUDA);
DECLARE_PLATFORM(softmax_bp, ENGINE_CUDA);
DECLARE_PLATFORM(log_softmax, ENGINE_CUDA);

// LRN (Local Response Normalization) operations
DECLARE_PLATFORM(lrn, ENGINE_CUDA);
DECLARE_PLATFORM(lrn_bp, ENGINE_CUDA);

// Deconvolution (Transposed Convolution) operations
DECLARE_PLATFORM(deconv2d, ENGINE_CUDA);
DECLARE_PLATFORM(deconv2d_bp, ENGINE_CUDA);
DECLARE_PLATFORM(deconv3d, ENGINE_CUDA);
DECLARE_PLATFORM(deconv3d_bp, ENGINE_CUDA);

// Activation functions (no relu6 / relu_bp / relu6_bp: see activations.cu). No elu / selu forward helpers: native
// elu / selu use the true expm1, cuDNN's ELU the naive exp(x) - 1 that cancels near 0, with no device fix-up short of
// another kernel (see activations.cu and transform.cu).
DECLARE_PLATFORM(relu, ENGINE_CUDA);
DECLARE_PLATFORM(sigmoid, ENGINE_CUDA);
DECLARE_PLATFORM(sigmoid_bp, ENGINE_CUDA);
DECLARE_PLATFORM(tanh, ENGINE_CUDA);
DECLARE_PLATFORM(tanh_bp, ENGINE_CUDA);
DECLARE_PLATFORM(elu_bp, ENGINE_CUDA);

// No conv1d helpers: native conv1d/conv1d_bp execute the conv2d/conv2d_bp ops, which dispatch to the cuDNN
// conv2d helpers below whenever their CHECK admits the reshaped call.

// RNN operations
DECLARE_PLATFORM(gru, ENGINE_CUDA);
DECLARE_PLATFORM(static_rnn, ENGINE_CUDA);
DECLARE_PLATFORM(dynamic_rnn, ENGINE_CUDA);

// Separable convolution (no sconv2d_bp: see sconv2d.cu)
DECLARE_PLATFORM(sconv2d, ENGINE_CUDA);

// Reduce operations
DECLARE_PLATFORM(reduce_sum, ENGINE_CUDA);
DECLARE_PLATFORM(reduce_mean, ENGINE_CUDA);
// No reduce_max / reduce_min helpers: native skips NaN elements (see reduce.cu).
DECLARE_PLATFORM(reduce_prod, ENGINE_CUDA);
DECLARE_PLATFORM(reduce_norm1, ENGINE_CUDA);
DECLARE_PLATFORM(reduce_norm2, ENGINE_CUDA);

// Bias add (no biasadd_bp: see biasadd.cu)
DECLARE_PLATFORM(biasadd, ENGINE_CUDA);

// Element-wise operations (no maximum / minimum: native NaN handling differs, see optensor.cu)
DECLARE_PLATFORM(add, ENGINE_CUDA);
DECLARE_PLATFORM(subtract, ENGINE_CUDA);
DECLARE_PLATFORM(multiply, ENGINE_CUDA);

// Transform operations. No legacy (PLATFORM_TRANSFORM_*) cuDNN helpers: Neg and Sqrt are one memory-bound pass with
// the native kernel's traffic plus host descriptor setup, so they could only slow down the native kernel they preempt.
DECLARE_PLATFORM(identity, ENGINE_CUDA);

// Swish (cuDNN 8.0+) - Use CudnnVersionProvider::hasSwish() for runtime check
#if CUDNN_VERSION >= CUDNN_SWISH_VERSION
DECLARE_PLATFORM(silu, ENGINE_CUDA);
#endif

// No softplus / hardsigmoid helpers: cudnnActivationMode_t has no softplus mode, and cuDNN's clipped ReLU builds
// relu6(x + 3) / 6, not native hardsigmoid min(1, max(0, 0.2 * x + 0.5)).

// No layer_norm helpers: cudnnBatchNormalization* PER_ACTIVATION reduces across samples (batch-norm statistics),
// not per sample over the normalized axes, so it cannot compute native layer_norm / layer_norm_bp.

// Spatial transformer operations
DECLARE_PLATFORM(affine_grid, ENGINE_CUDA);
DECLARE_PLATFORM(grid_sample, ENGINE_CUDA);

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

//////////////////////////////////////////////////////////////////////////
// Returns the CUDA graph capture stream when graph capture is active,
// otherwise returns the normal execution stream from getCudaStream().
// This ensures cuDNN operations are recorded into the CUDA graph during capture.
SD_INLINE cudaStream_t cudnnCaptureAwareStream(cudaStream_t* contextStream) {
  cudaStream_t stream = *contextStream;
  if (tl_graphExecutionActive && tl_graphCaptureStream != nullptr) {
    stream = reinterpret_cast<cudaStream_t>(tl_graphCaptureStream);
  }
  return stream;
}

//////////////////////////////////////////////////////////////////////////

inline void throwIfCudnnFailed(cudnnStatus_t result_status,
                               const char* message = "Cudnn error: ", const char* prefix = nullptr) {
  if (result_status != CUDNN_STATUS_SUCCESS) {
    std::string err_message;
    if (prefix) err_message = std::string(prefix) + ": ";
    err_message += std::string(message);
    err_message += "; Error code: [" + std::to_string(static_cast<int>(result_status)) + "]";
    THROW_EXCEPTION(err_message.c_str());
  }
}

#define STRINGIZE(x) STRINGIZE2(x)
#define STRINGIZE2(x) #x
#define CHECK_CUDNN_FAILURE(result_status) throwIfCudnnFailed(result_status, "")
#define CHECK_CUDNN_FAILURE_MSG(custom_message, result_status) \
  throwIfCudnnFailed(result_status, custom_message, __func__)

template <typename T>
SD_INLINE const T* bufferInHost(NDArray& array) {
  array.syncToHost();
  return reinterpret_cast<const T*>(array.buffer());
}

#define MOVEONLY_DESC_IMPL(DESC)                                                 \
  DESC(const DESC& s) = delete;                                                  \
  DESC& operator=(const DESC& other) = delete;                                   \
  DESC(DESC&& other) noexcept : desc(std::move(other.desc)) { other.desc = {}; } \
  DESC& operator=(DESC&& other) noexcept {                                       \
    if (&other == this) return *this;                                            \
    destroy();                                                                   \
    desc = std::move(other.desc);                                                \
    other.desc = {};                                                             \
    return *this;                                                                \
  }

#define MOVEONLY_DESC_FULL_IMPL(DESC_CLASS, DESC_NAME)                                                         \
  DESC_CLASS() { create(); }                                                                                   \
  DESC_CLASS(cudnn##DESC_NAME##_t created) { desc = created; }                                                 \
  void create() { CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnCreate##DESC_NAME), cudnnCreate##DESC_NAME(&desc)); } \
  void destroy() {                                                                                             \
    if (desc) CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnCreate##DESC_NAME), cudnnDestroy##DESC_NAME(desc));       \
    desc = {};                                                                                                 \
  }                                                                                                            \
  MOVEONLY_DESC_IMPL(DESC_CLASS)                                                                               \
  operator cudnn##DESC_NAME##_t() const { return desc; }                                                       \
  ~DESC_CLASS() { destroy(); }                                                                                 \
  cudnn##DESC_NAME##_t desc;

struct CudnnTensor {
  MOVEONLY_DESC_FULL_IMPL(CudnnTensor, TensorDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetTensorNdDescriptor),
                            cudnnSetTensorNdDescriptor(desc, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void setEx(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetTensorNdDescriptorEx),
                            cudnnSetTensorNdDescriptorEx(desc, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void set4D(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetTensor4dDescriptor),
                            cudnnSetTensor4dDescriptor(desc, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void set4DEx(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetTensor4dDescriptorEx),
                            cudnnSetTensor4dDescriptorEx(desc, std::forward<Args>(args)...));
  }
};

struct CudnnTensorList {
  MOVEONLY_DESC_IMPL(CudnnTensorList)

  CudnnTensorList(int size) {
    desc.resize(size);
    for (int i = 0; i < size; i++) {
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnCreateTensorDescriptor), cudnnCreateTensorDescriptor(&desc[i]));
    }
  }

  template <typename... Args>
  void set(int index, Args&&... args) {
    if (index < desc.size()) {
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetTensorNdDescriptor),
                              cudnnSetTensorNdDescriptor(desc[index], std::forward<Args>(args)...));
    }
  }

  cudnnTensorDescriptor_t get(int i) const {
    if (i < desc.size()) return desc[i];
    return nullptr;
  }

  const cudnnTensorDescriptor_t* getDescriptors() const { return desc.data(); }

  void destroy() {
    for (auto x : desc) {
      CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnDestroyTensorDescriptor), cudnnDestroyTensorDescriptor(x));
    }
    desc = {};
  }

  ~CudnnTensorList() { destroy(); }

  std::vector<cudnnTensorDescriptor_t> desc;
};

struct FilterDesc {
  MOVEONLY_DESC_FULL_IMPL(FilterDesc, FilterDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetFilterNdDescriptor),
                            cudnnSetFilterNdDescriptor(desc, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void set4D(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetFilter4dDescriptor),
                            cudnnSetFilter4dDescriptor(desc, std::forward<Args>(args)...));
  }
};

struct DropoutDesc {
  MOVEONLY_DESC_FULL_IMPL(DropoutDesc, DropoutDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetDropoutDescriptor),
                            cudnnSetDropoutDescriptor(desc, std::forward<Args>(args)...));
  }
};

// RNN Data Descriptor (cuDNN 8.0.1+) - Use CudnnVersionProvider::hasNewRnnApi()
#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VERSION
struct RnnDataDesc {
  MOVEONLY_DESC_FULL_IMPL(RnnDataDesc, RNNDataDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetRNNDataDescriptor),
                            cudnnSetRNNDataDescriptor(desc, std::forward<Args>(args)...));
  }
};
#endif

// cudnnSetRNNDescriptor_v6 and cudnnSetRNNMatrixMathType were removed in cuDNN 9.0
#if CUDNN_VERSION < 9000
SD_INLINE void setRnnDescriptorOldApi(cudnnRNNDescriptor_t rnnDesc, cudnnHandle_t handle, cudnnRNNInputMode_t inputMode,
                                      cudnnDirectionMode_t dirMode, cudnnRNNMode_t cellMode, cudnnRNNAlgo_t algo,
                                      cudnnDataType_t mathPrec, int32_t hiddenSize, int32_t numLayers,
                                      cudnnDropoutDescriptor_t dropoutDesc, bool use_tensor_op = false) {
  auto err = cudnnSetRNNDescriptor_v6(handle, rnnDesc, hiddenSize, numLayers, dropoutDesc, inputMode, dirMode, cellMode,
                                      algo, mathPrec);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetRNNDescriptor_v6), err);
#if CUDNN_VERSION >= 7001
  if (cudnnGetVersion() >= 7001) {
    cudnnMathType_t mathType = use_tensor_op ? CUDNN_TENSOR_OP_MATH : CUDNN_DEFAULT_MATH;
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetRNNMatrixMathType), cudnnSetRNNMatrixMathType(rnnDesc, mathType));
  }
#endif
  return;
}
#endif

struct RnnDesc {
  MOVEONLY_DESC_FULL_IMPL(RnnDesc, RNNDescriptor)

#if CUDNN_VERSION < 9000
  template <typename... Args>
  void setUsingOldAPI(Args&&... args) {
    setRnnDescriptorOldApi(desc, std::forward<Args>(args)...);
  }
#endif

  // New RNN API (cuDNN 8.0.1+) - Use CudnnVersionProvider::hasNewRnnApi()
#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VERSION
  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetRNNDescriptor_v8),
                            cudnnSetRNNDescriptor_v8(desc, std::forward<Args>(args)...));
  }
#endif
};

#if CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
struct CTCLossDesc {
  MOVEONLY_DESC_FULL_IMPL(CTCLossDesc, CTCLossDescriptor)

  // FLOAT compute (cudnnCTCLoss_v8 rejects any other compute/data type). normMode SOFTMAX: probs are unnormalised
  // activations, softmax is applied inside, gradients are w.r.t. those activations. Out-of-bounds (infeasible)
  // samples get zero gradients. cudnnSetCTCLossDescriptor_v8 is deprecated in cuDNN 9 in favour of _v9, which takes
  // cudnnCTCGradMode_t instead of cudnnNanPropagation_t.
  void setDeviceApi(cudnnLossNormalizationMode_t normMode, int maxLabelLength) {
#if CUDNN_VERSION >= 9000
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetCTCLossDescriptor_v9),
                            cudnnSetCTCLossDescriptor_v9(desc, CUDNN_DATA_FLOAT, normMode,
                                                         CUDNN_CTC_ZERO_OOB_GRADIENTS, maxLabelLength));
#else
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetCTCLossDescriptor_v8),
                            cudnnSetCTCLossDescriptor_v8(desc, CUDNN_DATA_FLOAT, normMode, CUDNN_NOT_PROPAGATE_NAN,
                                                         maxLabelLength));
#endif
  }
};
#endif
//////////////////////////////////////////////////////////////////////////

struct PoolingDesc {
  MOVEONLY_DESC_FULL_IMPL(PoolingDesc, PoolingDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetPoolingNdDescriptor),
                            cudnnSetPoolingNdDescriptor(desc, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void set2D(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetPooling2dDescriptor),
                            cudnnSetPooling2dDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
// cudnnOpTensor descriptor (optensor.cu, biasadd.cu)
struct OpTensorDesc {
  MOVEONLY_DESC_FULL_IMPL(OpTensorDesc, OpTensorDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetOpTensorDescriptor),
                            cudnnSetOpTensorDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////

struct ConvolutionDesc {
  MOVEONLY_DESC_FULL_IMPL(ConvolutionDesc, ConvolutionDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionNdDescriptor),
                            cudnnSetConvolutionNdDescriptor(desc, std::forward<Args>(args)...));
  }

  template <typename... Args>
  void set2D(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolution2dDescriptor),
                            cudnnSetConvolution2dDescriptor(desc, std::forward<Args>(args)...));
  }
};

//////////////////////////////////////////////////////////////////////////
SD_INLINE cudnnDataType_t cudnnDataType(DataType dataType) {
  switch (dataType) {
    case FLOAT32:
      return CUDNN_DATA_FLOAT;
    case DOUBLE:
      return CUDNN_DATA_DOUBLE;
    case HALF:
      return CUDNN_DATA_HALF;
    case INT32:
      return CUDNN_DATA_INT32;
    case INT8:
      return CUDNN_DATA_INT8;
    default:
      std::string dt_msg = "Unsupported data type; Actual: [" + DataTypeUtils::asString(dataType) + "]";
      THROW_EXCEPTION(dt_msg.c_str());
  }
}

//////////////////////////////////////////////////////////////////////////
// Layout predicates for PLATFORM_CHECKs. nullptr satisfies both (optional arrays); an empty array satisfies neither.
//
// cudnnIsDenseC: dense row-major buffer (size-1 axes may carry any stride). Required wherever a cuDNN API takes a
// packed buffer: filter descriptors (cudnnSetFilter*Descriptor has no strides), RNN data / hidden-state buffers
// (cudnnSetRNNDataDescriptor and the RNN hx/cx/hy/cy descriptors are built packed), and the parameter blocks the
// helpers address by computed offsets (RNN biases, batchnorm scale/offset/mean/variance).
bool cudnnIsDenseC(NDArray* array);

// cudnnStridesRepresentable: every axis fits an int and every non-unit axis has a stride in [1, INT_MAX], so the
// array's own layout can be described by a strided cuDNN tensor descriptor (no copy, no assumed ordering).
bool cudnnStridesRepresentable(NDArray* array);

// Strided tensor descriptor from the array's real shape and strides. Descriptor dimension i is array axis axes[i]
// (e.g. {0, 3, 1, 2} describes an NHWC array in cuDNN's N, C, H, W dimension order); the no-axes overload keeps the
// array's own axis order. Descriptors with fewer than 4 dimensions get trailing unit dimensions (cuDNN tensor
// descriptors are at least 4-D). Only valid when cudnnStridesRepresentable(&array) holds.
void setCudnnTensorFromArray(CudnnTensor& desc, cudnnDataType_t dataType, NDArray& array,
                             const std::vector<int>& axes);
void setCudnnTensorFromArray(CudnnTensor& desc, cudnnDataType_t dataType, NDArray& array);

// Elementwise cuDNN routines (activation forward/backward, op tensor, add tensor) pair elements by coordinates.
// cudnnElementwiseUsable: every array is non-empty with the shape of the first, and either all are dense row-major
// (described flat as [length, 1, 1, 1], any rank, length <= INT_MAX) or the common rank is 1..5 with representable
// strides (cuDNN takes arbitrary strides only for tensors of up to 5 dimensions; more need packed spatial dims).
bool cudnnElementwiseUsable(const std::vector<NDArray*>& arrays);
// Describes arrays[i] into *descs[i] (dtype from each array): flat when all are dense row-major, real strides otherwise.
void setCudnnElementwiseTensors(const std::vector<NDArray*>& arrays, const std::vector<CudnnTensor*>& descs);

//////////////////////////////////////////////////////////////////////////
// Convolution helpers shared by conv2d/conv3d/depthwise/sconv2d/deconv2d/deconv3d.
//
// cudnnChannelFirstAxes: descriptor axis order N, C, spatial... for an array that is channels-first (identity) or
// channels-last ({0, rank-1, 1, ..., rank-2}); pass it to setCudnnTensorFromArray so data tensors keep their real strides.
std::vector<int> cudnnChannelFirstAxes(int rank, bool channelsFirst);
// CHECK admission: one dtype in {HALF, FLOAT32, DOUBLE} across every non-null operand; `data` arrays (x, y, dx, dy) need
// cudnnStridesRepresentable; `packed` arrays need cudnnIsDenseC because cuDNN takes them packed (filter descriptors have
// no strides; the bias / gradB descriptor is a packed [1, C, 1, ...] tensor).
bool convCudnnOperandsUsable(const std::vector<NDArray*>& data, const std::vector<NDArray*>& packed);
// Transposed convolution (deconv2d/deconv3d) runs as cuDNN backward-data / forward with one symmetric padding per axis.
// cuDNN requires the forward conv of the deconv output extent `o` (padding p, kernel k, stride s, dilation d) to give
// exactly the deconv input extent `i`; native col2im/col2vol pads p at the start and drops the overhang at the end, which
// equals cuDNN's result precisely when this holds. False for negative p or a mismatch (e.g. SAME with odd eK - s).
bool cudnnDeconvExtentMatches(LongType i, LongType o, LongType k, LongType s, LongType p, LongType d);

// Softmax / log-softmax over axis `dim` via cudnnSoftmaxForward/Backward in CUDNN_SOFTMAX_MODE_CHANNEL (normalises
// over descriptor slot 1 for every other slot). All arrays share one shape. Dense row-major arrays of any rank collapse
// to [outer, C, inner, 1]; otherwise arrays of rank <= 4 get a strided 4-D descriptor with the softmax axis in slot 1
// and the remaining axes, in order, in slots 0, 2, 3.
bool cudnnSoftmaxDescribable(const std::vector<NDArray*>& arrays, int dim);
void setCudnnSoftmaxTensors(const std::vector<NDArray*>& arrays, const std::vector<CudnnTensor*>& descs, int dim);
// Numerics: DOUBLE data computes in DOUBLE, HALF/FLOAT data in FLOAT (HALF = PSEUDO_HALF_CONFIG); the math type is
// CUDNN_FMA_MATH (cuDNN 8+) so no algorithm down-converts FLOAT operands to TF32/FP16 tensor-core inputs. Native
// convolution is im2col + GEMM accumulating in FLOAT for HALF/FLOAT data.
cudnnDataType_t cudnnConvComputeType(DataType dataType);
void setCudnnConvMathType(ConvolutionDesc& conv);
// Algorithm choice. cudnnFind* benchmarks every candidate and synchronizes, so its pick is cached per device and per
// descriptor set (read back from the descriptors); repeated shapes never benchmark again. During CUDA graph capture a
// cache miss uses the cudnnGet*_v7 heuristic instead (Find's launches escape the capture) and is not cached. Only
// candidates whose math type equals the descriptor's are accepted.
cudnnConvolutionFwdAlgo_t cudnnConvForwardAlgo(cudnnHandle_t handle, cudnnTensorDescriptor_t x,
                                               cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                                               cudnnTensorDescriptor_t y);
cudnnConvolutionBwdDataAlgo_t cudnnConvBackwardDataAlgo(cudnnHandle_t handle, cudnnFilterDescriptor_t w,
                                                        cudnnTensorDescriptor_t dy,
                                                        cudnnConvolutionDescriptor_t conv,
                                                        cudnnTensorDescriptor_t dx);
cudnnConvolutionBwdFilterAlgo_t cudnnConvBackwardFilterAlgo(cudnnHandle_t handle, cudnnTensorDescriptor_t x,
                                                            cudnnTensorDescriptor_t dy,
                                                            cudnnConvolutionDescriptor_t conv,
                                                            cudnnFilterDescriptor_t dw);

//////////////////////////////////////////////////////////////////////////
// RNN parameter placement. Each linear layer (matrix + bias) is copied to the address cuDNN reports for it, after
// checking the reported element counts, so the copy never depends on an assumed weight-space packing. A null bias
// writes zeros. Copies and memsets go through CudaMemoryPool (the weight space is pool/workspace memory).
#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VERSION
void copyRnnLinLayerV8(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int pseudoLayer, size_t weightsSize,
                       void* weightsSpace, int linLayerId, const void* matrix, LongType matrixElements,
                       const void* bias, LongType biasElements, LongType elementSize, cudaStream_t stream);
#endif
#if CUDNN_VERSION < 9000
void copyRnnLinLayerLegacy(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int pseudoLayer,
                           cudnnTensorDescriptor_t xDesc, cudnnFilterDescriptor_t wDesc, void* weightsSpace,
                           int linLayerId, const void* matrix, LongType matrixElements, const void* bias,
                           LongType biasElements, LongType elementSize, cudaStream_t stream);
#endif

//////////////////////////////////////////////////////////////////////////
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv2dCUDNNPadAsymmetric(
    NDArray* input, NDArray* gradI, const int iH, const int iW, const int oH, const int oW, const int kH,
    const int kW, const int sH, const int sW, const int pH, const int pW, const int dH, const int dW,
    const bool isNCHW);

//////////////////////////////////////////////////////////////////////////
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv3dCUDNNPadAsymmetric(
    NDArray* input, NDArray* gradI, const int iD, const int iH, const int iW, const int oD, const int oH,
    const int oW, const int kD, const int kH, const int kW, const int sD, const int sH, const int sW, const int pD,
    const int pH, const int pW, const int dD, const int dH, const int dW, const bool isNCDHW);

//////////////////////////////////////////////////////////////////////////
// Pooling admission shared by the cuDNN pooling CHECKs (output = forward output or gradO; gradI null in forward):
// HALF/FLOAT32/DOUBLE with one dtype, no dilation (cuDNN pooling has none), padding below the kernel, strides a cuDNN
// descriptor can carry, and for averages only divisor modes 0/1, with include-padding (1) only when every window
// stays inside cuDNN's symmetric padding (native divides by the full kernel volume there).
bool pooling2dCudnnUsable(const char* opName, graph::Context& block, NDArray* input, NDArray* output, NDArray* gradI,
                          bool isAvg);
bool pooling3dCudnnUsable(const char* opName, graph::Context& block, NDArray* input, NDArray* output, NDArray* gradI,
                          bool isAvg);
// native avg-pool divisor mode (IArg extraParam0) -> cuDNN pooling mode: 1 = kernel volume, 0 = real elements
cudnnPoolingMode_t cudnnAvgPoolingMode(int extraParam0);

//////////////////////////////////////////////////////////////////////////
void pooling2dCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, const int kH, const int kW,
                    const int sH, const int sW, const int pH, const int pW, const int dH, const int dW,
                    const bool isNCHW, const cudnnPoolingMode_t mode);

//////////////////////////////////////////////////////////////////////////
void pooling2dBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                      const int kH, const int kW, const int sH, const int sW, const int pH, const int pW, const int dH,
                      const int dW, const bool isNCHW, const cudnnPoolingMode_t mode);

//////////////////////////////////////////////////////////////////////////
void pooling3dCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, const int kD, const int kH,
                    const int kW, const int sD, const int sH, const int sW, const int pD, const int pH, const int pW,
                    const int dD, const int dH, const int dW, const bool isNCDHW, const cudnnPoolingMode_t mode);

//////////////////////////////////////////////////////////////////////////
void pooling3dBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                      const int kD, const int kH, const int kW, const int sD, const int sH, const int sW, const int pD,
                      const int pH, const int pW, const int dD, const int dH, const int dW, const bool isNCDHW,
                      const cudnnPoolingMode_t mode);

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNNUTILS_H
