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
#include <execution/cuda/VendorDelegation.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/CudnnElements.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <system/common.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/cudnn/CudnnVersionProvider.h>
#include <ops/declarable/platform/cudnn/cudnnNumerics.h>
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

// Use CudnnVersionProvider for runtime version checks:
//   CudnnVersionProvider::hasSwish()
//   CudnnVersionProvider::hasNewRnnApi()
//   CudnnVersionProvider::isVersionCompatible()

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {

// ADR-0159: no cuDNN op has a hand PLATFORM_IMPL/PLATFORM_CHECK, so this header declares no DECLARE_PLATFORM. Every
// cuDNN delegation is a derived row registered in cudnnOps.cu (cudnnDelegationOps): the convolution, pooling,
// batchnorm, softmax_bp, LRN, activation, reduce, op-tensor, deconvolution, DENSE_RECURRENCE and
// SPATIAL_TRANSFORM rows, over the primitives in cudnnPrimitives.cu and the per-family files. The notes below record
// why some ops have no cuDNN row at all.
//
// No batchnorm_bp helper: cudnnBatchNormalizationBackward differentiates through the statistics of the current
// batch (it recomputes them when no saved mean/inverse-variance is passed), while native batchnorm_bp differentiates
// the op as defined, with the caller's mean and variance (generic/nn/batchnorm.cpp). The two agree only when the
// supplied statistics happen to equal the batch statistics, which a CHECK cannot know without reading the data.

// Activations: no relu6 / relu_bp / relu6_bp rows. No elu / selu forward rows: native elu / selu use the true expm1,
// cuDNN's ELU the naive exp(x) - 1 that cancels near 0, with no device fix-up short of another kernel. No sigmoid_bp /
// tanh_bp rows: 1 - s and 1 - t * t cancel any difference between cuDNN's forward and native's into the gradient.

// No conv1d rows: native conv1d/conv1d_bp execute the conv2d/conv2d_bp ops, which reach the cuDNN conv2d rows.

// No static_rnn / dynamic_rnn helpers: the derived DENSE_RECURRENCE/1 ELMAN_RNN rows (cudnnOps.cu,
// static_dynamic_rnn.cu cudnnElmanRnnPrimitive) serve them.

// No sconv2d helper: sconv2d is a depthwise stage followed (pointwise wired) by a 1x1 conv2d stage, two cuDNN ops
// for one op, so it has no delegated row. No sconv2d_bp helper: it would be the native body with no cuDNN call.

// No reduce_max / reduce_min rows: native returns the FIRST NaN element's bits (ADR-0182, FIRST_NAN_EXACT) and cuDNN
// documents no NaN rule. No biasadd_bp row. No maximum / minimum rows: native
// NaN handling differs.

// No transform helpers. identity (cudnnTransformTensor with alpha 1), Neg and Sqrt are each one memory-bound pass
// with the native kernel's exact traffic plus host descriptor setup, so they could only slow down the native kernel
// they preempt. No selu: cuDNN has no SELU mode and its ELU is the naive exp(x) - 1 that loses relative accuracy
// near 0, where native uses the true expm1. silu is the derived ELEMENTWISE/1 SILU row (cudnnOps.cu).

// No softplus / hardsigmoid helpers: cudnnActivationMode_t has no softplus mode, and cuDNN's clipped ReLU builds
// relu6(x + 3) / 6, not native hardsigmoid min(1, max(0, 0.2 * x + 0.5)).

// No layer_norm helpers: cudnnBatchNormalization* PER_ACTIVATION reduces across samples (batch-norm statistics),
// not per sample over the normalized axes, so it cannot compute native layer_norm / layer_norm_bp.

// No ctc_loss / ctc_loss_grad rows: cudnnCTCLoss_v8 applies a softmax to its input
// (CUDNN_LOSS_NORMALIZATION_SOFTMAX) where native uses the logits as log-probabilities, so its loss and gradient
// equal native's only after a native kernel edits them (a per-frame log-sum-exp correction). A vendor result is never
// edited by native code (ADR-0184); the native op runs.

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

//////////////////////////////////////////////////////////////////////////
// Stream selection and status checks are the shared vendor-delegation contract
// (execution/cuda/VendorDelegation.h): cuDNN calls are enqueued on
// vendorOpStream(context), and a cuDNN status throws through
// throwIfVendorFailed bound to cuDNN's status type and status text.

#define STRINGIZE(x) STRINGIZE2(x)
#define STRINGIZE2(x) #x
#define CHECK_CUDNN_FAILURE(result_status) \
  ::sd::throwIfVendorFailed((result_status), CUDNN_STATUS_SUCCESS, "cuDNN", nullptr, nullptr, cudnnGetErrorString)
#define CHECK_CUDNN_FAILURE_MSG(custom_message, result_status)                                              \
  ::sd::throwIfVendorFailed((result_status), CUDNN_STATUS_SUCCESS, "cuDNN", __func__, (custom_message), \
                            cudnnGetErrorString)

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

struct ActivationDesc {
  MOVEONLY_DESC_FULL_IMPL(ActivationDesc, ActivationDescriptor)

  template <typename... Args>
  void set(Args&&... args) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetActivationDescriptor),
                            cudnnSetActivationDescriptor(desc, std::forward<Args>(args)...));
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
                                      cudnnDropoutDescriptor_t dropoutDesc) {
  auto err = cudnnSetRNNDescriptor_v6(handle, rnnDesc, hiddenSize, numLayers, dropoutDesc, inputMode, dirMode, cellMode,
                                      algo, mathPrec);
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetRNNDescriptor_v6), err);
#if CUDNN_VERSION >= 7001
  if (cudnnGetVersion() >= 7001) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetRNNMatrixMathType),
                            cudnnSetRNNMatrixMathType(rnnDesc, cudnnStrictMathType()));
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
// cuDNN's ONE storage table (kernelspec/CudnnElements.h). The former switch
// mapped every unknown type through its `default` throw; this preserves
// that -- an unmapped type is still an invariant violation, never silently
// substituted -- while removing the duplicated dtype map.
SD_INLINE cudnnDataType_t cudnnDataType(DataType dataType) {
  cudnnDataType_t out = CUDNN_DATA_FLOAT;
  if (!kernelspec::cudnnMemoryStorage(dataType, out)) {
    std::string dt_msg = "Unsupported data type; Actual: [" + DataTypeUtils::asString(dataType) + "]";
    THROW_EXCEPTION(dt_msg.c_str());
  }
  return out;
}

//////////////////////////////////////////////////////////////////////////
// cuDNN's ONE dtype table. kernelspec/CudnnElements.h says which DataTypes a cudnnDataType_t can hold; this says which of
// them each cuDNN API family computes. Every row registration (cudnnOps.cu, lrn.cu, spatial_transformer.cu)
// and every capability CHECK (cudnnOperandRejection, convCudnnOperandsUsable, pooling2d/3dCudnnUsable) reads its storage
// set from cudnnFamilyStorage, so a row and the CHECK that gates it cannot disagree; widening a family is one edit in
// cudnnUtils.cu. Accumulators come from the central policies (kernelspec::matmulGemmAccumulator for GEMM-lowered rows,
// kernelspec::floatAccumulatorOf for the rest), never from a literal next to the storage.
//
// Exclusions, stated once:
//  * BFLOAT16 is stored by POOLING, CONVOLUTION and MATMUL only. cuDNN's legacy descriptor entry points (cudnn_ops.h,
//    cudnn_cnn.h, cudnn_adv.h) take a cudnnDataType_t and state no per-API type contract in the headers;
//    CUDNN_DATA_BFLOAT16 is an enumerator (cudnn_graph.h:231) and nothing more. A family admits it only where its
//    primitive proves the combination with a non-executing vendor probe (POOLING: the backend RESAMPLE plan;
//    CONVOLUTION: cudnnConvolutionAlgoExists; MATMUL: the backend MATMUL plan) AND the device computes BFLOAT16
//    (cudnnDeviceComputesBfloat16). Every other family has no such probe, so BFLOAT16 stays on the native kernel.
//  * LRN (forward) omits HALF: cuDNN casts the double lrnAlpha / lrnBeta / lrnK arguments to the TENSOR data type
//    (cudnn_ops.h:610), which rounds them to 11 bits for HALF, and the rows' parity domain is FLOAT32 / DOUBLE.
//  * INDEX_REDUCE omits HALF: the index rows decline until kCudnnIndexReduceSemantics is proven, and no HALF
//    search-value parity domain exists.
//  * MATMUL omits DOUBLE: nothing in tree proves a DOUBLE backend MATMUL engine; HALF is registered only where
//    cudnnMatmulComputesHalf() holds (a library-version fact applied by the row registration and by capability()).
//  * CONVOLUTION is also the dtype set of the convolution + bias rows (cudnnConvolutionBiasActivationForward): the cuDNN
//    API reference's table "Supported Combinations of Data Types for cudnnConvolutionBiasActivationForward()" lists DOUBLE,
//    FLOAT, HALF and BFLOAT16 data, each with the bias and the result in the data's own type (the scaling factors and, for
//    HALF and BFLOAT16, the convolution's compute type are FLOAT; for DOUBLE they are DOUBLE), so the fused rows store
//    exactly the types the plain rows do and need no family of their own. The table proves the type, not a descriptor
//    set: cudnnConvolutionForwardAlgoUsable (cudnnUtils.cu) asks the non-executing Algorithm_v7 query whether the one
//    algorithm the IDENTITY activation allows runs this set.
enum class CudnnFamily : int {
  ACTIVATION = 0,       // cudnnActivationForward (relu, sigmoid, tanh, silu, swish)
  ACTIVATION_GRADIENT,  // cudnnActivationBackward (elu_bp)
  OP_TENSOR,            // cudnnOpTensor (add, sub, mul, biasadd)
  REDUCE,               // cudnnReduceTensor (sum, mean, prod, norm1, norm2, norm_max, max, min)
  INDEX_REDUCE,         // cudnnReduceTensor with indices (argmax, argmin)
  NORM,                 // batchnorm forward, softmax_bp
  LRN,                  // cudnnLRNCrossChannelForward
  LRN_BACKWARD,         // cudnnLRNCrossChannelBackward
  POOLING,              // backend RESAMPLE pooling, forward and backward
  CONVOLUTION,          // convolution, depthwise and transposed convolution, forward and backward
  DENSE_RECURRENCE,     // lstmLayer, gru, elman rnn
  AFFINE_GRID,          // cudnnSpatialTfGridGeneratorForward
  GRID_SAMPLE,          // cudnnSpatialTfSamplerForward
  MATMUL,               // backend MATMUL
  COUNT
};

// The storage types `family` computes, in row-registration order.
const std::vector<DataType>& cudnnFamilyStorage(CudnnFamily family);
bool cudnnFamilyStores(CudnnFamily family, DataType storage);

// The cuDNN compute-type rule, the one place it is stated: kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32 --
// DOUBLE data computes in DOUBLE, every other float storage (HALF, BFLOAT16, FLOAT32) computes in FLOAT. It is the
// convolution compute type, the reduce / op-tensor / RNN math precision, the matmul compute type, and the type of the
// alpha / beta scaling factors (cudnn_ops.h:1026 documents it as `type = (typeOf(x) == double) ? double : float`;
// cudnn_adv.h:142 names mathPrec as the RNN compute precision).
cudnnDataType_t cudnnComputeType(DataType storage);
// The alpha / beta scaling factor cuDNN reads for data of `storage`: `as64` when the compute type is DOUBLE, else `as32`.
const void* cudnnScalingFactor(DataType storage, const float& as32, const double& as64);

//////////////////////////////////////////////////////////////////////////
// Layout predicates for PLATFORM_CHECKs. nullptr satisfies both (optional arrays); an empty array satisfies neither.
// Both delegate to the one central kernelspec::VendorTensorLayout (isDenseC / stridesFitInt32); the null/empty
// short-circuit is kept here because several call sites (lstmLayer.cu, gru.cu, static_dynamic_rnn.cu, biasadd.cu,
// batchnorm.cu, spatial_transformer.cu) pass optional arguments that may legitimately be nullptr.
//
// cudnnIsDenseC: dense row-major buffer (size-1 axes may carry any stride). Required wherever a cuDNN API takes a
// packed buffer: filter descriptors (cudnnSetFilter*Descriptor has no strides), RNN data / hidden-state buffers
// (cudnnSetRNNDataDescriptor and the RNN hx/cx/hy/cy descriptors are built packed), and the parameter blocks the
// helpers address by computed offsets (RNN biases, batchnorm scale/offset/mean/variance).
bool cudnnIsDenseC(NDArray* array);

// cudnnStridesRepresentable: every axis fits an int and every non-unit axis has a stride in [1, INT_MAX], so the
// array's own layout can be described by a strided cuDNN tensor descriptor (no copy, no assumed ordering).
bool cudnnStridesRepresentable(NDArray* array);

//////////////////////////////////////////////////////////////////////////
// Central cuDNN operand admission (kernelspec::cudnnOperandRule + vendorOperandRejection): every operand is
// non-null, non-empty, one dtype that cuDNN's primitive memory API stores and that cudnnFamilyStorage(`family`) lists --
// the same set the family's rows register -- rank in
// [minRank, maxRank], non-negative int32-representable explicit strides, no zero stride. "" when admitted,
// otherwise the first reason. `consumer` names the op in the reason string (e.g. "cuDNN relu").
std::string cudnnOperandRejection(const char* consumer, std::initializer_list<NDArray*> operands, CudnnFamily family,
                                  int minRank = 0, int maxRank = CUDNN_DIM_MAX);
std::string cudnnOperandRejection(const char* consumer, const std::vector<NDArray*>& operands, CudnnFamily family,
                                  int minRank = 0, int maxRank = CUDNN_DIM_MAX);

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
// CHECK admission: one dtype in cudnnFamilyStorage(CudnnFamily::CONVOLUTION) across every non-null operand; `data` arrays (x, y, dx, dy) need
// cudnnStridesRepresentable; `packed` arrays need cudnnIsDenseC because cuDNN takes them packed (filter descriptors have
// no strides; the bias / gradB descriptor is a packed [1, C, 1, ...] tensor).
bool convCudnnOperandsUsable(const std::vector<NDArray*>& data, const std::vector<NDArray*>& packed);
// Transposed convolution (deconv2d/deconv3d) runs as cuDNN backward-data / forward with one symmetric padding per axis.
// cuDNN requires the forward conv of the deconv output extent `o` (padding p, kernel k, stride s, dilation d) to give
// exactly the deconv input extent `i`; native col2im/col2vol pads p at the start and drops the overhang at the end, which
// equals cuDNN's result precisely when this holds. False for negative p or a mismatch (e.g. SAME with odd eK - s).
bool cudnnDeconvExtentMatches(LongType i, LongType o, LongType k, LongType s, LongType p, LongType d);

// Descriptors for the cuDNN calls that normalise over axis `dim` through descriptor slot 1 (cudnnSoftmaxBackward in
// CUDNN_SOFTMAX_MODE_CHANNEL for softmax_bp; the LRN calls put their channel window on the same slot). All arrays
// share one shape. Dense row-major arrays of any rank collapse
// to [outer, C, inner, 1]; otherwise arrays of rank <= 4 get a strided 4-D descriptor with the softmax axis in slot 1
// and the remaining axes, in order, in slots 0, 2, 3.
bool cudnnSoftmaxDescribable(const std::vector<NDArray*>& arrays, int dim);
void setCudnnSoftmaxTensors(const std::vector<NDArray*>& arrays, const std::vector<CudnnTensor*>& descs, int dim);
// Numerics (the one policy is cudnnNumerics.h): the convolution compute type is cudnnComputeType (DOUBLE data computes
// in DOUBLE, HALF/BFLOAT16/FLOAT data in FLOAT; HALF = PSEUDO_HALF_CONFIG); the math type is cudnnStrictMathType()
// (CUDNN_FMA_MATH on cuDNN 8+) so no algorithm down-converts FLOAT operands to TF32/FP16 tensor-core inputs. Native
// convolution is im2col + GEMM accumulating in kernelspec::matmulGemmAccumulator (FLOAT for HALF/BFLOAT16/FLOAT data,
// DOUBLE for DOUBLE data), the accumulator the convolution rows register.
void setCudnnConvMathType(ConvolutionDesc& conv);
// Algorithm choice. cudnnFind* benchmarks every candidate and synchronizes, so its pick is cached per device and per
// descriptor set (read back from the descriptors); repeated shapes never benchmark again. During CUDA graph capture a
// cache miss uses the cudnnGet*_v7 heuristic instead (Find's launches escape the capture) and is not cached. Only
// candidates cudnnConvAlgoAcceptable admits are accepted: the descriptor's own math type, and deterministic (a backward
// algorithm cuDNN reports as non-deterministic accumulates through atomics and is never chosen).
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

// Which of the three non-executing Algorithm_v7 probes cudnnConvolutionAlgoExists below runs.
// `x`/`w`/`y` always carry the FORWARD-pass roles (input, filter, forward output/gradOutput)
// regardless of `direction`, matching cudnnConvBackwardDataAlgo/cudnnConvBackwardFilterAlgo's own
// fixed argument order.
enum class CudnnConvProbeDirection : int { FORWARD, BACKWARD_DATA, BACKWARD_WEIGHTS };

// Vendor-authoritative, per-shape BFLOAT16 (or any dtype) admission for convolution: true when
// cuDNN's own Algorithm_v7 heuristic reports a usable algorithm for this exact descriptor set.
// See the definition in cudnnUtils.cu for the full rationale and its relationship to
// cudnnDeviceComputesBfloat16.
bool cudnnConvolutionAlgoExists(cudnnHandle_t handle, CudnnConvProbeDirection direction, cudnnTensorDescriptor_t x,
                                cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                                cudnnTensorDescriptor_t y);

// The fused-call counterpart of cudnnConvolutionAlgoExists, for a call that fixes its algorithm
// (cudnnConvolutionBiasActivationForward with IDENTITY runs only CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM):
// "" when the non-executing cudnnGetConvolutionForwardAlgorithm_v7 query lists `algo` ITSELF, not merely some algorithm,
// and cudnnConvAlgoAcceptable (cudnnNumerics.h: success, the descriptor's own math type, deterministic) accepts it for
// this exact descriptor set; otherwise the reason it does not. Never launches, so it is legal in capability() and under
// capture. `x`/`w`/`y` carry the forward-pass roles.
std::string cudnnConvolutionForwardAlgoUsable(cudnnHandle_t handle, cudnnConvolutionFwdAlgo_t algo,
                                              cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w,
                                              cudnnConvolutionDescriptor_t conv, cudnnTensorDescriptor_t y);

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
// CAUSAL padding (paddingMode==2) is always "pad before only": the native im2col
// gather (helpers/cpu/im2col.cpp's imRow = -pH + kRow*dH + colH*sH, mirrored by
// the CUDA im2col kernel) places kRow==kH-1 at imRow==colH*sH exactly whenever
// pH==(kH-1)*dH, so every output position's kernel window ends at its own input
// position and never reads past it -- the entire pH/pW amount is consumed
// before the real data, none after. cuDNN/MIOpen's convolution descriptor only
// accepts one symmetric pad value per axis, so (unlike checkConv2dCUDNNPadAsymmetric's
// occasional +-1 fixup for SAME) causal UNCONDITIONALLY needs the full pH/pW
// moved into the buffer itself: prepend pH rows / pW cols of zero, run the
// cuDNN/MIOpen descriptor with that axis's pad set to 0, and (for the backward
// pass) crop gradI back down starting at offset pH/pW rather than offset 0.
// Callers must zero the pH/pW they pass to the forward/backward cuDNN call
// after invoking this (the padding already lives in the enlarged buffer).
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv2dCUDNNPadCausal(
    NDArray* input, NDArray* gradI, const int pH, const int pW, const bool isNCHW);

//////////////////////////////////////////////////////////////////////////
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv3dCUDNNPadAsymmetric(
    NDArray* input, NDArray* gradI, const int iD, const int iH, const int iW, const int oD, const int oH,
    const int oW, const int kD, const int kH, const int kW, const int sD, const int sH, const int sW, const int pD,
    const int pH, const int pW, const int dD, const int dH, const int dW, const bool isNCDHW);

//////////////////////////////////////////////////////////////////////////
// Pooling admission shared by the cuDNN pooling CHECKs (output = forward output or gradO; gradI null in forward):
// cudnnFamilyStorage(CudnnFamily::POOLING) with one dtype, no dilation (cuDNN pooling has none), padding below the kernel, strides a cuDNN
// descriptor can carry, and for averages only divisor modes 0/1, with include-padding (1) only when every window
// stays inside cuDNN's symmetric padding (native divides by the full kernel volume there).
// kernel/stride/pad/dilation/layout/avg-divisor mode come from `contract`, the central CONVOLUTION contract of the
// op's own call (kernelspec::describeEagerConvolutionContract over output 0 -- gradI for a _bp op); an unsupported
// contract declines with its reason.
bool pooling2dCudnnUsable(const char* opName, const kernelspec::ConvolutionContract& contract, NDArray* input,
                          NDArray* output, NDArray* gradI, bool isAvg);
bool pooling3dCudnnUsable(const char* opName, const kernelspec::ConvolutionContract& contract, NDArray* input,
                          NDArray* output, NDArray* gradI, bool isAvg);

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNNUTILS_H
