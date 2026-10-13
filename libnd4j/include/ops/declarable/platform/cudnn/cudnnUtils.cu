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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/convolutions.h>
#include <system/RequirementsHelper.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

#include "cudnnUtils.h"

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN

//////////////////////////////////////////////////////////////////////////
bool cudnnIsDenseC(NDArray* array) {
  if (array == nullptr) return true;
  if (array->isEmpty()) return false;
  const int rank = array->rankOf();
  const auto shape = array->shapeOf();
  const auto strides = array->stridesOf();
  LongType expected = 1;
  for (int i = rank - 1; i >= 0; --i) {
    if (shape[i] == 1) continue;
    if (strides[i] != expected) return false;
    expected *= shape[i];
  }
  return true;
}

//////////////////////////////////////////////////////////////////////////
bool cudnnStridesRepresentable(NDArray* array) {
  if (array == nullptr) return true;
  if (array->isEmpty()) return false;
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  const int rank = array->rankOf();
  const auto shape = array->shapeOf();
  const auto strides = array->stridesOf();
  for (int i = 0; i < rank; ++i) {
    if (shape[i] < 1 || shape[i] > intMax) return false;
    if (shape[i] != 1 && (strides[i] < 1 || strides[i] > intMax)) return false;
  }
  return true;
}

//////////////////////////////////////////////////////////////////////////
void setCudnnTensorFromArray(CudnnTensor& desc, cudnnDataType_t dataType, NDArray& array,
                             const std::vector<int>& axes) {
  if (!cudnnStridesRepresentable(&array)) {
    THROW_EXCEPTION("cuDNN tensor descriptor: array shape/strides do not fit a strided cuDNN descriptor");
  }
  const int rank = array.rankOf();
  const int nbDims = static_cast<int>(axes.size());
  if (nbDims < 1 || nbDims > CUDNN_DIM_MAX) {
    THROW_EXCEPTION("cuDNN tensor descriptor: unsupported number of descriptor dimensions");
  }
  // a unit axis can carry any stride (NDArray may store 0 for it); cuDNN wants positive strides, so it gets the
  // extent of the whole view, which never aliases another element
  LongType extent = 1;
  for (int i = 0; i < rank; ++i) {
    if (array.sizeAt(i) != 1) extent = std::max<LongType>(extent, array.sizeAt(i) * array.strideAt(i));
  }
  if (extent > static_cast<LongType>(std::numeric_limits<int>::max())) extent = 1;

  std::vector<int> dims, strides;
  dims.reserve(std::max(nbDims, 4));
  strides.reserve(std::max(nbDims, 4));
  for (int d = 0; d < nbDims; ++d) {
    const int axis = axes[d];
    if (axis < 0 || axis >= rank) THROW_EXCEPTION("cuDNN tensor descriptor: axis out of range");
    const LongType size = array.sizeAt(axis);
    const LongType stride = array.strideAt(axis);
    dims.push_back(static_cast<int>(size));
    strides.push_back(size == 1 && (stride < 1 || stride > extent) ? static_cast<int>(extent)
                                                                   : static_cast<int>(stride));
  }
  while (dims.size() < 4) {
    dims.push_back(1);
    strides.push_back(1);
  }
  desc.set(dataType, static_cast<int>(dims.size()), dims.data(), strides.data());
}

void setCudnnTensorFromArray(CudnnTensor& desc, cudnnDataType_t dataType, NDArray& array) {
  std::vector<int> axes(static_cast<size_t>(array.rankOf()));
  for (int i = 0; i < array.rankOf(); ++i) axes[i] = i;
  setCudnnTensorFromArray(desc, dataType, array, axes);
}

//////////////////////////////////////////////////////////////////////////
static bool cudnnElementwiseFlat(const std::vector<NDArray*>& arrays) {
  for (auto array : arrays)
    if (!cudnnIsDenseC(array)) return false;
  return arrays.empty() ||
         arrays[0]->lengthOf() <= static_cast<LongType>(std::numeric_limits<int>::max());
}

bool cudnnElementwiseUsable(const std::vector<NDArray*>& arrays) {
  if (arrays.empty()) return false;
  NDArray* first = arrays[0];
  for (auto array : arrays) {
    if (array == nullptr || array->isEmpty()) return false;
    if (!array->isSameShape(first)) return false;
  }
  if (cudnnElementwiseFlat(arrays)) return true;
  // strided descriptors: cuDNN's elementwise routines take arbitrary strides for 4-D and 5-D tensors only
  const int rank = first->rankOf();
  if (rank < 1 || rank > 5) return false;
  for (auto array : arrays)
    if (!cudnnStridesRepresentable(array)) return false;
  return true;
}

void setCudnnElementwiseTensors(const std::vector<NDArray*>& arrays, const std::vector<CudnnTensor*>& descs) {
  if (arrays.size() != descs.size()) THROW_EXCEPTION("cuDNN elementwise descriptors: array/descriptor count mismatch");
  if (!cudnnElementwiseUsable(arrays)) {
    THROW_EXCEPTION("cuDNN elementwise descriptors: arrays are not describable for an elementwise cuDNN call");
  }
  if (cudnnElementwiseFlat(arrays)) {
    // every array is dense row-major with one shape, so element i sits at offset i in each buffer
    const int length = static_cast<int>(arrays[0]->lengthOf());
    for (size_t i = 0; i < arrays.size(); ++i)
      descs[i]->set4D(CUDNN_TENSOR_NCHW, cudnnDataType(arrays[i]->dataType()), length, 1, 1, 1);
    return;
  }
  for (size_t i = 0; i < arrays.size(); ++i)
    setCudnnTensorFromArray(*descs[i], cudnnDataType(arrays[i]->dataType()), *arrays[i]);
}

//////////////////////////////////////////////////////////////////////////
static bool cudnnSoftmaxCollapsible(const std::vector<NDArray*>& arrays, int dim) {
  for (auto array : arrays)
    if (!cudnnIsDenseC(array)) return false;
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  NDArray* first = arrays[0];
  LongType outer = 1, inner = 1;
  for (int i = 0; i < dim; ++i) outer *= first->sizeAt(i);
  for (int i = dim + 1; i < first->rankOf(); ++i) inner *= first->sizeAt(i);
  return first->lengthOf() <= intMax && outer <= intMax && inner <= intMax && first->sizeAt(dim) <= intMax;
}

bool cudnnSoftmaxDescribable(const std::vector<NDArray*>& arrays, int dim) {
  if (arrays.empty()) return false;
  NDArray* first = arrays[0];
  if (first == nullptr) return false;
  const int rank = first->rankOf();
  if (rank < 1 || dim < 0 || dim >= rank) return false;
  for (auto array : arrays) {
    if (array == nullptr || array->isEmpty()) return false;
    if (!array->isSameShape(first)) return false;
  }
  if (cudnnSoftmaxCollapsible(arrays, dim)) return true;
  // strided: the softmax axis goes to descriptor slot 1 (C), the other axes (at most 3) to N, H, W
  if (rank > 4) return false;
  for (auto array : arrays)
    if (!cudnnStridesRepresentable(array)) return false;
  return true;
}

void setCudnnSoftmaxTensors(const std::vector<NDArray*>& arrays, const std::vector<CudnnTensor*>& descs, int dim) {
  if (arrays.size() != descs.size()) THROW_EXCEPTION("cuDNN softmax descriptors: array/descriptor count mismatch");
  if (!cudnnSoftmaxDescribable(arrays, dim)) {
    THROW_EXCEPTION("cuDNN softmax descriptors: arrays are not describable for a cuDNN softmax call");
  }
  NDArray* first = arrays[0];
  const int rank = first->rankOf();
  if (cudnnSoftmaxCollapsible(arrays, dim)) {
    // dense row-major, one shape: [outer, C, inner, 1] addresses every element exactly once
    LongType outer = 1, inner = 1;
    for (int i = 0; i < dim; ++i) outer *= first->sizeAt(i);
    for (int i = dim + 1; i < rank; ++i) inner *= first->sizeAt(i);
    for (size_t i = 0; i < arrays.size(); ++i)
      descs[i]->set4D(CUDNN_TENSOR_NCHW, cudnnDataType(arrays[i]->dataType()), static_cast<int>(outer),
                      static_cast<int>(first->sizeAt(dim)), static_cast<int>(inner), 1);
    return;
  }
  const int slots[3] = {0, 2, 3};
  for (size_t a = 0; a < arrays.size(); ++a) {
    NDArray* array = arrays[a];
    // unit axes carry the extent of the whole view as their stride (positive, never aliasing an element)
    LongType extent = 1;
    for (int i = 0; i < rank; ++i)
      if (array->sizeAt(i) != 1) extent = std::max<LongType>(extent, array->sizeAt(i) * array->strideAt(i));
    if (extent > static_cast<LongType>(std::numeric_limits<int>::max())) extent = 1;
    int dims[4] = {1, 1, 1, 1};
    int strides[4] = {static_cast<int>(extent), static_cast<int>(extent), static_cast<int>(extent),
                      static_cast<int>(extent)};
    int next = 0;
    for (int axis = 0; axis < rank; ++axis) {
      const int slot = axis == dim ? 1 : slots[next++];
      dims[slot] = static_cast<int>(array->sizeAt(axis));
      if (array->sizeAt(axis) != 1) strides[slot] = static_cast<int>(array->strideAt(axis));
    }
    descs[a]->set(cudnnDataType(array->dataType()), 4, dims, strides);
  }
}

//////////////////////////////////////////////////////////////////////////
std::vector<int> cudnnChannelFirstAxes(int rank, bool channelsFirst) {
  std::vector<int> axes(static_cast<size_t>(rank));
  if (channelsFirst || rank < 3) {
    for (int i = 0; i < rank; ++i) axes[i] = i;
    return axes;
  }
  axes[0] = 0;
  axes[1] = rank - 1;
  for (int i = 2; i < rank; ++i) axes[i] = i - 1;
  return axes;
}

//////////////////////////////////////////////////////////////////////////
bool convCudnnOperandsUsable(const std::vector<NDArray*>& data, const std::vector<NDArray*>& packed) {
  DataType type = DataType::UNKNOWN;
  for (auto group : {&data, &packed}) {
    for (auto array : *group) {
      if (array == nullptr) continue;
      if (array->isEmpty()) return false;
      const DataType t = array->dataType();
      if (t != HALF && t != FLOAT32 && t != DOUBLE) return false;
      if (type == DataType::UNKNOWN) type = t;
      if (t != type) return false;
    }
  }
  for (auto array : data)
    if (!cudnnStridesRepresentable(array)) return false;
  for (auto array : packed)
    if (!cudnnIsDenseC(array)) return false;
  return type != DataType::UNKNOWN;
}

//////////////////////////////////////////////////////////////////////////
bool cudnnDeconvExtentMatches(LongType i, LongType o, LongType k, LongType s, LongType p, LongType d) {
  if (i < 1 || o < 1 || k < 1 || s < 1 || d < 1 || p < 0) return false;
  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  if (p > intMax || s > intMax || d > intMax) return false;
  const LongType eK = (k - 1) * d + 1;
  if (o + 2 * p < eK) return false;
  return (o + 2 * p - eK) / s + 1 == i;
}

//////////////////////////////////////////////////////////////////////////
cudnnDataType_t cudnnConvComputeType(DataType dataType) {
  return dataType == DOUBLE ? CUDNN_DATA_DOUBLE : CUDNN_DATA_FLOAT;
}

void setCudnnConvMathType(ConvolutionDesc& conv) {
#if CUDNN_VERSION >= 8000
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionMathType), cudnnSetConvolutionMathType(conv, CUDNN_FMA_MATH));
#else
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionMathType),
                          cudnnSetConvolutionMathType(conv, CUDNN_DEFAULT_MATH));
#endif
}

//////////////////////////////////////////////////////////////////////////
// Convolution algorithm cache. The key is read back from the descriptors themselves (dtype, dims, strides, filter
// format, pads/strides/dilations, mode, compute type, group count, math type) plus the current device, so it cannot
// drift from what the call site actually configured.
static void convKeyAppend(std::string& key, int value) {
  key += std::to_string(value);
  key += ',';
}

static void convKeyTensor(std::string& key, cudnnTensorDescriptor_t desc) {
  cudnnDataType_t dataType;
  int nbDims = 0;
  int dims[CUDNN_DIM_MAX];
  int strides[CUDNN_DIM_MAX];
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetTensorNdDescriptor),
                          cudnnGetTensorNdDescriptor(desc, CUDNN_DIM_MAX, &dataType, &nbDims, dims, strides));
  key += "T";
  convKeyAppend(key, static_cast<int>(dataType));
  for (int i = 0; i < nbDims; ++i) {
    convKeyAppend(key, dims[i]);
    convKeyAppend(key, strides[i]);
  }
}

static void convKeyFilter(std::string& key, cudnnFilterDescriptor_t desc) {
  cudnnDataType_t dataType;
  cudnnTensorFormat_t format;
  int nbDims = 0;
  int dims[CUDNN_DIM_MAX];
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetFilterNdDescriptor),
                          cudnnGetFilterNdDescriptor(desc, CUDNN_DIM_MAX, &dataType, &format, &nbDims, dims));
  key += "W";
  convKeyAppend(key, static_cast<int>(dataType));
  convKeyAppend(key, static_cast<int>(format));
  for (int i = 0; i < nbDims; ++i) convKeyAppend(key, dims[i]);
}

static cudnnMathType_t convMathType(cudnnConvolutionDescriptor_t desc) {
  cudnnMathType_t mathType;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionMathType), cudnnGetConvolutionMathType(desc, &mathType));
  return mathType;
}

static void convKeyConv(std::string& key, cudnnConvolutionDescriptor_t desc) {
  int arrayLength = 0;
  int pads[CUDNN_DIM_MAX];
  int strides[CUDNN_DIM_MAX];
  int dilations[CUDNN_DIM_MAX];
  cudnnConvolutionMode_t mode;
  cudnnDataType_t computeType;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionNdDescriptor),
                          cudnnGetConvolutionNdDescriptor(desc, CUDNN_DIM_MAX, &arrayLength, pads, strides, dilations,
                                                          &mode, &computeType));
  int groups = 1;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionGroupCount), cudnnGetConvolutionGroupCount(desc, &groups));
  key += "C";
  convKeyAppend(key, static_cast<int>(mode));
  convKeyAppend(key, static_cast<int>(computeType));
  convKeyAppend(key, groups);
  convKeyAppend(key, static_cast<int>(convMathType(desc)));
  for (int i = 0; i < arrayLength; ++i) {
    convKeyAppend(key, pads[i]);
    convKeyAppend(key, strides[i]);
    convKeyAppend(key, dilations[i]);
  }
}

static std::string convKeyPrefix(const char* kind) {
  int device = 0;
  const cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    std::string message = std::string("cuDNN convolution algorithm cache: cudaGetDevice failed: ") +
                          cudaGetErrorString(status);
    THROW_EXCEPTION(message.c_str());
  }
  std::string key(kind);
  key += "@";
  convKeyAppend(key, device);
  return key;
}

static std::mutex& convAlgoMutex() {
  static std::mutex mutex;
  return mutex;
}

static std::unordered_map<std::string, int>& convAlgoCache() {
  static std::unordered_map<std::string, int> cache;
  return cache;
}

static bool convAlgoLookup(const std::string& key, int& algo) {
  std::lock_guard<std::mutex> lock(convAlgoMutex());
  auto it = convAlgoCache().find(key);
  if (it == convAlgoCache().end()) return false;
  algo = it->second;
  return true;
}

static void convAlgoStore(const std::string& key, int algo) {
  std::lock_guard<std::mutex> lock(convAlgoMutex());
  convAlgoCache()[key] = algo;
}

// first (fastest for Find, best-ranked for the heuristic) candidate that runs with the descriptor's own math type, so
// a result can never switch the call to tensor-op / TF32 math
template <typename Perf>
static int pickConvAlgo(const Perf* perf, int count, cudnnMathType_t mathType, const char* what) {
  for (int i = 0; i < count; ++i)
    if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].mathType == mathType) return static_cast<int>(perf[i].algo);
  std::string message = std::string(what) + ": no algorithm supports these descriptors with the requested math type";
  THROW_EXCEPTION(message.c_str());
  return 0;
}

cudnnConvolutionFwdAlgo_t cudnnConvForwardAlgo(cudnnHandle_t handle, cudnnTensorDescriptor_t x,
                                               cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                                               cudnnTensorDescriptor_t y) {
  std::string key = convKeyPrefix("fwd");
  convKeyTensor(key, x);
  convKeyFilter(key, w);
  convKeyConv(key, conv);
  convKeyTensor(key, y);
  int algo = 0;
  if (convAlgoLookup(key, algo)) return static_cast<cudnnConvolutionFwdAlgo_t>(algo);

  const cudnnMathType_t mathType = convMathType(conv);
  cudnnConvolutionFwdAlgoPerf_t perf[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
  int count = 0;
  if (tl_graphExecutionActive) {
    // Find's benchmark launches run on cuDNN-internal streams and would invalidate the capture
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionForwardAlgorithm_v7),
                            cudnnGetConvolutionForwardAlgorithm_v7(handle, x, w, conv, y,
                                                                   CUDNN_CONVOLUTION_FWD_ALGO_COUNT, &count, perf));
    return static_cast<cudnnConvolutionFwdAlgo_t>(pickConvAlgo(perf, count, mathType, "cudnnConvForwardAlgo"));
  }
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnFindConvolutionForwardAlgorithm),
                          cudnnFindConvolutionForwardAlgorithm(handle, x, w, conv, y, CUDNN_CONVOLUTION_FWD_ALGO_COUNT,
                                                               &count, perf));
  algo = pickConvAlgo(perf, count, mathType, "cudnnConvForwardAlgo");
  convAlgoStore(key, algo);
  return static_cast<cudnnConvolutionFwdAlgo_t>(algo);
}

cudnnConvolutionBwdDataAlgo_t cudnnConvBackwardDataAlgo(cudnnHandle_t handle, cudnnFilterDescriptor_t w,
                                                        cudnnTensorDescriptor_t dy,
                                                        cudnnConvolutionDescriptor_t conv,
                                                        cudnnTensorDescriptor_t dx) {
  std::string key = convKeyPrefix("bwdData");
  convKeyFilter(key, w);
  convKeyTensor(key, dy);
  convKeyConv(key, conv);
  convKeyTensor(key, dx);
  int algo = 0;
  if (convAlgoLookup(key, algo)) return static_cast<cudnnConvolutionBwdDataAlgo_t>(algo);

  const cudnnMathType_t mathType = convMathType(conv);
  cudnnConvolutionBwdDataAlgoPerf_t perf[CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT];
  int count = 0;
  if (tl_graphExecutionActive) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionBackwardDataAlgorithm_v7),
                            cudnnGetConvolutionBackwardDataAlgorithm_v7(
                                handle, w, dy, conv, dx, CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT, &count, perf));
    return static_cast<cudnnConvolutionBwdDataAlgo_t>(
        pickConvAlgo(perf, count, mathType, "cudnnConvBackwardDataAlgo"));
  }
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnFindConvolutionBackwardDataAlgorithm),
                          cudnnFindConvolutionBackwardDataAlgorithm(handle, w, dy, conv, dx,
                                                                    CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT, &count,
                                                                    perf));
  algo = pickConvAlgo(perf, count, mathType, "cudnnConvBackwardDataAlgo");
  convAlgoStore(key, algo);
  return static_cast<cudnnConvolutionBwdDataAlgo_t>(algo);
}

cudnnConvolutionBwdFilterAlgo_t cudnnConvBackwardFilterAlgo(cudnnHandle_t handle, cudnnTensorDescriptor_t x,
                                                            cudnnTensorDescriptor_t dy,
                                                            cudnnConvolutionDescriptor_t conv,
                                                            cudnnFilterDescriptor_t dw) {
  std::string key = convKeyPrefix("bwdFilter");
  convKeyTensor(key, x);
  convKeyTensor(key, dy);
  convKeyConv(key, conv);
  convKeyFilter(key, dw);
  int algo = 0;
  if (convAlgoLookup(key, algo)) return static_cast<cudnnConvolutionBwdFilterAlgo_t>(algo);

  const cudnnMathType_t mathType = convMathType(conv);
  cudnnConvolutionBwdFilterAlgoPerf_t perf[CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT];
  int count = 0;
  if (tl_graphExecutionActive) {
    CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetConvolutionBackwardFilterAlgorithm_v7),
                            cudnnGetConvolutionBackwardFilterAlgorithm_v7(
                                handle, x, dy, conv, dw, CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT, &count, perf));
    return static_cast<cudnnConvolutionBwdFilterAlgo_t>(
        pickConvAlgo(perf, count, mathType, "cudnnConvBackwardFilterAlgo"));
  }
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnFindConvolutionBackwardFilterAlgorithm),
                          cudnnFindConvolutionBackwardFilterAlgorithm(handle, x, dy, conv, dw,
                                                                      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT, &count,
                                                                      perf));
  algo = pickConvAlgo(perf, count, mathType, "cudnnConvBackwardFilterAlgo");
  convAlgoStore(key, algo);
  return static_cast<cudnnConvolutionBwdFilterAlgo_t>(algo);
}

//////////////////////////////////////////////////////////////////////////
static void rnnRequireCuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::string message = std::string("cuDNN RNN weight placement: ") + what + " failed: " + cudaGetErrorString(status);
    THROW_EXCEPTION(message.c_str());
  }
}

static void rnnPlaceBlock(void* dst, const void* src, LongType elements, LongType elementSize, cudaStream_t stream,
                          const char* what) {
  const size_t bytes = static_cast<size_t>(elements * elementSize);
  if (bytes == 0) return;
  if (src != nullptr)
    rnnRequireCuda(sd::memory::CudaMemoryPool::memcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), what);
  else
    rnnRequireCuda(sd::memory::CudaMemoryPool::memsetAsync(dst, 0, bytes, stream), what);
}

static void rnnRequireElements(LongType reported, LongType expected, const char* what) {
  if (reported != expected) {
    std::string message = std::string("cuDNN RNN weight placement: ") + what + " has " + std::to_string(reported) +
                          " elements in the cuDNN weight space, expected " + std::to_string(expected);
    THROW_EXCEPTION(message.c_str());
  }
}

#if CUDNN_VERSION >= CUDNN_NEW_RNN_API_VERSION
static LongType rnnTensorElements(cudnnTensorDescriptor_t desc) {
  cudnnDataType_t dataType;
  int nbDims = 0;
  int dims[CUDNN_DIM_MAX];
  int strides[CUDNN_DIM_MAX];
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetTensorNdDescriptor),
                          cudnnGetTensorNdDescriptor(desc, CUDNN_DIM_MAX, &dataType, &nbDims, dims, strides));
  LongType elements = 1;
  for (int i = 0; i < nbDims; ++i) elements *= dims[i];
  return elements;
}

void copyRnnLinLayerV8(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int pseudoLayer, size_t weightsSize,
                       void* weightsSpace, int linLayerId, const void* matrix, LongType matrixElements,
                       const void* bias, LongType biasElements, LongType elementSize, cudaStream_t stream) {
  CudnnTensor mDesc, bDesc;
  void* mAddr = nullptr;
  void* bAddr = nullptr;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetRNNWeightParams),
                          cudnnGetRNNWeightParams(handle, rnnDesc, pseudoLayer, weightsSize, weightsSpace, linLayerId,
                                                  mDesc, &mAddr, bDesc, &bAddr));
  if (mAddr == nullptr || bAddr == nullptr) {
    THROW_EXCEPTION("cuDNN RNN weight placement: cudnnGetRNNWeightParams returned no matrix/bias location");
  }
  rnnRequireElements(rnnTensorElements(mDesc), matrixElements, "linear-layer matrix");
  rnnRequireElements(rnnTensorElements(bDesc), biasElements, "linear-layer bias");
  rnnPlaceBlock(mAddr, matrix, matrixElements, elementSize, stream, "weight matrix copy");
  rnnPlaceBlock(bAddr, bias, biasElements, elementSize, stream, "bias copy");
}
#endif

#if CUDNN_VERSION < 9000
static LongType rnnFilterElements(cudnnFilterDescriptor_t desc) {
  cudnnDataType_t dataType;
  cudnnTensorFormat_t format;
  int nbDims = 0;
  int dims[CUDNN_DIM_MAX];
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetFilterNdDescriptor),
                          cudnnGetFilterNdDescriptor(desc, CUDNN_DIM_MAX, &dataType, &format, &nbDims, dims));
  LongType elements = 1;
  for (int i = 0; i < nbDims; ++i) elements *= dims[i];
  return elements;
}

void copyRnnLinLayerLegacy(cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, int pseudoLayer,
                           cudnnTensorDescriptor_t xDesc, cudnnFilterDescriptor_t wDesc, void* weightsSpace,
                           int linLayerId, const void* matrix, LongType matrixElements, const void* bias,
                           LongType biasElements, LongType elementSize, cudaStream_t stream) {
  FilterDesc mDesc, bDesc;
  void* mAddr = nullptr;
  void* bAddr = nullptr;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetRNNLinLayerMatrixParams),
                          cudnnGetRNNLinLayerMatrixParams(handle, rnnDesc, pseudoLayer, xDesc, wDesc, weightsSpace,
                                                          linLayerId, mDesc, &mAddr));
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetRNNLinLayerBiasParams),
                          cudnnGetRNNLinLayerBiasParams(handle, rnnDesc, pseudoLayer, xDesc, wDesc, weightsSpace,
                                                        linLayerId, bDesc, &bAddr));
  if (mAddr == nullptr || bAddr == nullptr) {
    THROW_EXCEPTION("cuDNN RNN weight placement: cudnnGetRNNLinLayer*Params returned no matrix/bias location");
  }
  rnnRequireElements(rnnFilterElements(mDesc), matrixElements, "linear-layer matrix");
  rnnRequireElements(rnnFilterElements(bDesc), biasElements, "linear-layer bias");
  rnnPlaceBlock(mAddr, matrix, matrixElements, elementSize, stream, "weight matrix copy");
  rnnPlaceBlock(bAddr, bias, biasElements, elementSize, stream, "bias copy");
}
#endif

//////////////////////////////////////////////////////////////////////////
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv2dCUDNNPadAsymmetric(
    NDArray* input, NDArray* gradI, const int iH, const int iW, const int oH, const int oW, const int kH,
    const int kW, const int sH, const int sW, const int pH, const int pW, const int dH, const int dW,
    const bool isNCHW) {
  const auto pHsum = ((oH - 1) * sH + ((kH - 1) * dH + 1) - iH);
  const auto pWsum = ((oW - 1) * sW + ((kW - 1) * dW + 1) - iW);

  const bool isPHasymm = pH != (pHsum - pH);
  const bool isPWasymm = pW != (pWsum - pW);
  std::unique_ptr<NDArray> uNewInput = {}, uNewGradI = {};

  if (!isPHasymm && !isPWasymm) return std::make_tuple(std::move(uNewInput), std::move(uNewGradI));

  auto* newShapePtr = input->getShapeAsVector();
  std::vector<LongType> newShape = *newShapePtr;
  delete newShapePtr;

  const int iHposition = isNCHW ? 2 : 1;

  if (isPHasymm) newShape[iHposition] += 1;
  if (isPWasymm) newShape[iHposition + 1] += 1;

  uNewInput.reset(new NDArray(input->ordering(), newShape, input->dataType(), input->getContext()));

  if (isNCHW)
    (*uNewInput)({0, 0, 0, 0, 0, input->sizeAt(2), 0, input->sizeAt(3)})->assign(input);
  else
    (*uNewInput)({0, 0, 0, input->sizeAt(1), 0, input->sizeAt(2), 0, 0})->assign(input);

  if (gradI != nullptr)
    uNewGradI.reset(new NDArray(gradI->ordering(), newShape, gradI->dataType(), gradI->getContext()));
  return std::make_tuple(std::move(uNewInput), std::move(uNewGradI));
}

//////////////////////////////////////////////////////////////////////////
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv3dCUDNNPadAsymmetric(
    NDArray* input, NDArray* gradI, const int iD, const int iH, const int iW, const int oD, const int oH,
    const int oW, const int kD, const int kH, const int kW, const int sD, const int sH, const int sW, const int pD,
    const int pH, const int pW, const int dD, const int dH, const int dW, const bool isNCDHW) {
  const auto pDsum = ((oD - 1) * sD + ((kD - 1) * dD + 1) - iD);
  const auto pHsum = ((oH - 1) * sH + ((kH - 1) * dH + 1) - iH);
  const auto pWsum = ((oW - 1) * sW + ((kW - 1) * dW + 1) - iW);

  const bool isPDasymm = pD != (pDsum - pD);
  const bool isPHasymm = pH != (pHsum - pH);
  const bool isPWasymm = pW != (pWsum - pW);
  std::unique_ptr<NDArray> uNewInput = {}, uNewGradI = {};
  if (!isPDasymm && !isPHasymm && !isPWasymm) return std::make_tuple(std::move(uNewInput), std::move(uNewGradI));

  auto* newShapePtr = input->getShapeAsVector();
  std::vector<LongType> newShape = *newShapePtr;
  delete newShapePtr;

  const int iDposition = isNCDHW ? 2 : 1;

  if (isPDasymm) newShape[iDposition] += 1;
  if (isPHasymm) newShape[iDposition + 1] += 1;
  if (isPWasymm) newShape[iDposition + 2] += 1;

  uNewInput.reset(new NDArray(input->ordering(), newShape, input->dataType(), input->getContext()));

  if (isNCDHW)
    (*uNewInput)({0, 0, 0, 0, 0, input->sizeAt(2), 0, input->sizeAt(3), 0, input->sizeAt(4)})->assign(input);
  else
    (*uNewInput)({0, 0, 0, input->sizeAt(1), 0, input->sizeAt(2), 0, input->sizeAt(3), 0, 0})->assign(input);

  if (gradI != nullptr)
    uNewGradI.reset(new NDArray(gradI->ordering(), newShape, gradI->dataType(), gradI->getContext()));
  return std::make_tuple(std::move(uNewInput), std::move(uNewGradI));
}

//////////////////////////////////////////////////////////////////////////
// cuDNN pools over [-p, in + p) with symmetric padding and clips every window to that range; native pools over
// [-p, in) with any extra SAME padding at the end. Max pooling and exclude-padding averages then agree (both only see
// real elements, and every window starts inside the input). Include-padding averages divide by the full kernel
// volume natively, which cuDNN reproduces only when every window ends inside in + p.
static bool poolingWindowsInsidePaddedInput(LongType in, LongType out, LongType k, LongType s, LongType p) {
  return (out - 1) * s + k <= in + 2 * p;
}

static bool poolingTypeSupported(DataType type) { return type == HALF || type == FLOAT32 || type == DOUBLE; }

cudnnPoolingMode_t cudnnAvgPoolingMode(const int extraParam0) {
  // native: extraParam0 == 1 divides by the kernel volume, extraParam0 == 0 by the count of real elements
  return extraParam0 == 1 ? CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING : CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
}

//////////////////////////////////////////////////////////////////////////
bool pooling2dCudnnUsable(const char* opName, graph::Context& block, NDArray* input, NDArray* output, NDArray* gradI,
                          const bool isAvg) {
  Requirements req(opName);
  auto iArgs = block.getIArguments();
  if (!req.expectTrue(makeInfoVariable(iArgs->size() >= (isAvg ? 10u : 9u), "IARGS_PRESENT"),
                      "pooling needs kernel/stride/padding/dilation/mode arguments"))
    return false;
  const LongType kH = iArgs->at(0), kW = iArgs->at(1), sH = iArgs->at(2), sW = iArgs->at(3);
  LongType pH = iArgs->at(4), pW = iArgs->at(5);
  const LongType dH = iArgs->at(6), dW = iArgs->at(7);
  const bool isSame = static_cast<bool>(iArgs->at(8));
  const int extraParam0 = isAvg ? static_cast<int>(iArgs->at(9)) : 0;
  const bool isNCHW = iArgs->size() > 10 ? !iArgs->at(10) : true;

  if (!(req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 4) &&
        req.expectEq(makeInfoVariable(output->rankOf(), RANK_MSG_INPUT_ "#output"), 4) &&
        req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->rankOf() == 4, RANK_MSG_OUTPUT0))))
    return false;

  const LongType iH = input->sizeAt(isNCHW ? 2 : 1), iW = input->sizeAt(isNCHW ? 3 : 2);
  const LongType oH = output->sizeAt(isNCHW ? 2 : 1), oW = output->sizeAt(isNCHW ? 3 : 2);
  if (isSame && dH == 1 && dW == 1) ConvolutionUtils::calcPadding2D(pH, pW, oH, oW, iH, iW, kH, kW, sH, sW, dH, dW);

  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  const DataType type = input->dataType();
  req.expectTrue(makeInfoVariable(poolingTypeSupported(type), TYPE_MSG_INPUT0), "HALF, FLOAT32 or DOUBLE") &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_INPUT_ "#output"), makeInfoVariable(type, TYPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->dataType() == type, TYPE_MSG_OUTPUT0)) &&
      req.expectTrue(makeInfoVariable(dH == 1 && dW == 1, "DILATION_IS_1"), "cuDNN pooling has no dilation") &&
      req.expectTrue(makeInfoVariable(kH >= 1 && kW >= 1 && sH >= 1 && sW >= 1 && kH <= intMax && kW <= intMax &&
                                          sH <= intMax && sW <= intMax,
                                      "KERNEL_STRIDE_POSITIVE")) &&
      req.expectTrue(makeInfoVariable(pH >= 0 && pW >= 0 && pH < kH && pW < kW, "PADDING_BELOW_KERNEL")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(input), "STRIDES_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(output), "STRIDES_OUTPUT_OR_GRADO")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(gradI), "STRIDES_GRADI")) &&
      req.expectTrue(makeInfoVariable(!isAvg || extraParam0 == 0 || extraParam0 == 1, "AVG_DIVISOR_MODE_0_OR_1")) &&
      req.expectTrue(makeInfoVariable(!isAvg || extraParam0 != 1 ||
                                          (poolingWindowsInsidePaddedInput(iH, oH, kH, sH, pH) &&
                                           poolingWindowsInsidePaddedInput(iW, oW, kW, sW, pW)),
                                      "INCLUDE_PADDING_WINDOWS_INSIDE_SYMMETRIC_PADDING"));
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
bool pooling3dCudnnUsable(const char* opName, graph::Context& block, NDArray* input, NDArray* output, NDArray* gradI,
                          const bool isAvg) {
  Requirements req(opName);
  auto iArgs = block.getIArguments();
  if (!req.expectTrue(makeInfoVariable(iArgs->size() >= (isAvg ? 14u : 13u), "IARGS_PRESENT"),
                      "pooling needs kernel/stride/padding/dilation/mode arguments"))
    return false;
  const LongType kD = iArgs->at(0), kH = iArgs->at(1), kW = iArgs->at(2);
  const LongType sD = iArgs->at(3), sH = iArgs->at(4), sW = iArgs->at(5);
  LongType pD = iArgs->at(6), pH = iArgs->at(7), pW = iArgs->at(8);
  const LongType dD = iArgs->at(9), dH = iArgs->at(10), dW = iArgs->at(11);
  const bool isSame = iArgs->at(12) != 0;
  const int extraParam0 = isAvg ? static_cast<int>(iArgs->at(13)) : 0;
  const bool isNCDHW = iArgs->size() > 14 ? !iArgs->at(14) : true;

  if (!(req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 5) &&
        req.expectEq(makeInfoVariable(output->rankOf(), RANK_MSG_INPUT_ "#output"), 5) &&
        req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->rankOf() == 5, RANK_MSG_OUTPUT0))))
    return false;

  const int firstSpatial = isNCDHW ? 2 : 1;
  const LongType iD = input->sizeAt(firstSpatial), iH = input->sizeAt(firstSpatial + 1),
                 iW = input->sizeAt(firstSpatial + 2);
  const LongType oD = output->sizeAt(firstSpatial), oH = output->sizeAt(firstSpatial + 1),
                 oW = output->sizeAt(firstSpatial + 2);
  if (isSame && dD == 1 && dH == 1 && dW == 1)
    ConvolutionUtils::calcPadding3D(pD, pH, pW, oD, oH, oW, iD, iH, iW, kD, kH, kW, sD, sH, sW, dD, dH, dW);

  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  const DataType type = input->dataType();
  req.expectTrue(makeInfoVariable(poolingTypeSupported(type), TYPE_MSG_INPUT0), "HALF, FLOAT32 or DOUBLE") &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_INPUT_ "#output"), makeInfoVariable(type, TYPE_MSG_INPUT0)) &&
      req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->dataType() == type, TYPE_MSG_OUTPUT0)) &&
      req.expectTrue(makeInfoVariable(dD == 1 && dH == 1 && dW == 1, "DILATION_IS_1"), "cuDNN pooling has no dilation") &&
      req.expectTrue(makeInfoVariable(kD >= 1 && kH >= 1 && kW >= 1 && sD >= 1 && sH >= 1 && sW >= 1 &&
                                          kD <= intMax && kH <= intMax && kW <= intMax && sD <= intMax &&
                                          sH <= intMax && sW <= intMax,
                                      "KERNEL_STRIDE_POSITIVE")) &&
      req.expectTrue(makeInfoVariable(pD >= 0 && pH >= 0 && pW >= 0 && pD < kD && pH < kH && pW < kW,
                                      "PADDING_BELOW_KERNEL")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(input), "STRIDES_INPUT0")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(output), "STRIDES_OUTPUT_OR_GRADO")) &&
      req.expectTrue(makeInfoVariable(cudnnStridesRepresentable(gradI), "STRIDES_GRADI")) &&
      req.expectTrue(makeInfoVariable(!isAvg || extraParam0 == 0 || extraParam0 == 1, "AVG_DIVISOR_MODE_0_OR_1")) &&
      req.expectTrue(makeInfoVariable(!isAvg || extraParam0 != 1 ||
                                          (poolingWindowsInsidePaddedInput(iD, oD, kD, sD, pD) &&
                                           poolingWindowsInsidePaddedInput(iH, oH, kH, sH, pH) &&
                                           poolingWindowsInsidePaddedInput(iW, oW, kW, sW, pW)),
                                      "INCLUDE_PADDING_WINDOWS_INSIDE_SYMMETRIC_PADDING"));
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
void pooling2dCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, const int kH, const int kW,
                    const int sH, const int sW, const int pH, const int pW, const int dH, const int dW,
                    const bool isNCHW, const cudnnPoolingMode_t mode) {
  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC, indIiH,
                                             indWiC, indWoC, indWkH, indOoH);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  // input descriptor, output descriptor: real strides in cuDNN's N, C, H, W dimension order
  const std::vector<int> nchwAxes = isNCHW ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{0, 3, 1, 2};
  CudnnTensor x, z;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, nchwAxes);
  setCudnnTensorFromArray(z, cudnnDataType(output->dataType()), *output, nchwAxes);

  // description of pooling
  PoolingDesc pooling;
  pooling.set2D(mode, CUDNN_PROPAGATE_NAN, kH, kW, pH, pW, sH, sW);

  // provide scaling parameters
  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input});

  // run calculation
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnPoolingForward),
      cudnnPoolingForward(*handle, pooling, alpha, x, input->specialBuffer(), beta, z, output->specialBuffer()));

  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
void pooling2dBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                      const int kH, const int kW, const int sH, const int sW, const int pH, const int pW, const int dH,
                      const int dW, const bool isNCHW, const cudnnPoolingMode_t mode) {
  LongType bS, iC, iH, iW, oC, oH,
      oW;  // batch size, input channels, input height/width, output channels, output height/width;
  LongType indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *input, *gradO, bS, iC, iH, iW, oC, oH, oW, indIOioC, indIiH,
                                             indWiC, indWoC, indWkH, indOoH);

  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  // input, gradI and gradO descriptors: real strides in cuDNN's N, C, H, W dimension order
  const std::vector<int> nchwAxes = isNCHW ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{0, 3, 1, 2};
  CudnnTensor x, dx, dz;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, nchwAxes);
  setCudnnTensorFromArray(dx, cudnnDataType(gradI->dataType()), *gradI, nchwAxes);
  setCudnnTensorFromArray(dz, cudnnDataType(gradO->dataType()), *gradO, nchwAxes);

  // description of pooling
  PoolingDesc pooling;

  pooling.set2D(mode, CUDNN_PROPAGATE_NAN, kH, kW, pH, pW, sH, sW);

  // provide scaling parameters
  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      gradO->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      gradO->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  if (mode == CUDNN_POOLING_MAX) {
    // cuDNN max-pool backward locates each window's maximum through the forward output y, so y is recomputed into
    // a dense buffer of gradO's shape (gradO itself is not the forward output)
    std::vector<LongType> yShape;
    for (int i = 0; i < gradO->rankOf(); ++i) yShape.push_back(gradO->sizeAt(i));
    NDArray y('c', yShape, gradO->dataType(), gradO->getContext());
    CudnnTensor yDesc;
    setCudnnTensorFromArray(yDesc, cudnnDataType(y.dataType()), y, nchwAxes);

    NDArray::prepareSpecialUse({gradI, &y}, {input, gradO});
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnPoolingForward),
        cudnnPoolingForward(*handle, pooling, alpha, x, input->specialBuffer(), beta, yDesc, y.specialBuffer()));
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnPoolingBackward),
        cudnnPoolingBackward(*handle, pooling, alpha, yDesc, y.specialBuffer(), dz, gradO->specialBuffer(), x,
                             input->specialBuffer(), beta, dx, gradI->specialBuffer()));
    NDArray::registerSpecialUse({gradI, &y}, {input, gradO});
  } else {
    NDArray::prepareSpecialUse({gradI}, {input, gradO});
    // average pooling backward does not read y, cuDNN only needs its descriptor
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnPoolingBackward),
        cudnnPoolingBackward(*handle, pooling, alpha, dz, gradO->specialBuffer(), dz, gradO->specialBuffer(), x,
                             input->specialBuffer(), beta, dx, gradI->specialBuffer()));
    NDArray::registerSpecialUse({gradI}, {input, gradO});
  }
}

//////////////////////////////////////////////////////////////////////////
// cuDNN's N, C, D, H, W dimension order for an NCDHW or NDHWC array
static std::vector<int> pooling3dAxes(const bool isNCDHW) {
  return isNCDHW ? std::vector<int>{0, 1, 2, 3, 4} : std::vector<int>{0, 4, 1, 2, 3};
}

//////////////////////////////////////////////////////////////////////////
void pooling3dCUDNN(const LaunchContext* context, NDArray* input, NDArray* output, const int kD, const int kH,
                    const int kW, const int sD, const int sH, const int sW, const int pD, const int pH, const int pW,
                    const int dD, const int dH, const int dW, const bool isNCDHW, const cudnnPoolingMode_t mode) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const int numDims = 5;

  const int pSizes[] = {pD, pH, pW};
  const int sSizes[] = {sD, sH, sW};
  const int kSizes[] = {kD, kH, kW};

  // input descriptor, output descriptor: real strides in cuDNN's N, C, D, H, W dimension order
  const std::vector<int> axes = pooling3dAxes(isNCDHW);
  CudnnTensor x, z;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, axes);
  setCudnnTensorFromArray(z, cudnnDataType(output->dataType()), *output, axes);

  // description of pooling
  PoolingDesc pooling;
  pooling.set(mode, CUDNN_PROPAGATE_NAN, numDims - 2, kSizes, pSizes, sSizes);

  // provide scaling parameters
  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      output->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  NDArray::prepareSpecialUse({output}, {input});

  // run calculation
  CHECK_CUDNN_FAILURE_MSG(
      STRINGIZE(cudnnPoolingForward),
      cudnnPoolingForward(*handle, pooling, alpha, x, input->specialBuffer(), beta, z, output->specialBuffer()));

  NDArray::registerSpecialUse({output}, {input});
}

//////////////////////////////////////////////////////////////////////////
void pooling3dBpCUDNN(const LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI,
                      const int kD, const int kH, const int kW, const int sD, const int sH, const int sW, const int pD,
                      const int pH, const int pW, const int dD, const int dH, const int dW, const bool isNCDHW,
                      const cudnnPoolingMode_t mode) {
  auto handle = reinterpret_cast<cudnnHandle_t*>(context->getCuDnnHandle());
  auto stream = cudnnCaptureAwareStream(context->getCudaStream());
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetStream), cudnnSetStream(*handle, stream));

  const int numDims = 5;

  const int pSizes[] = {pD, pH, pW};
  const int sSizes[] = {sD, sH, sW};
  const int kSizes[] = {kD, kH, kW};

  // input, gradI and gradO descriptors: real strides in cuDNN's N, C, D, H, W dimension order
  const std::vector<int> axes = pooling3dAxes(isNCDHW);
  CudnnTensor x, dx, dz;
  setCudnnTensorFromArray(x, cudnnDataType(input->dataType()), *input, axes);
  setCudnnTensorFromArray(dx, cudnnDataType(gradI->dataType()), *gradI, axes);
  setCudnnTensorFromArray(dz, cudnnDataType(gradO->dataType()), *gradO, axes);

  // description of pooling
  PoolingDesc pooling;
  pooling.set(mode, CUDNN_PROPAGATE_NAN, numDims - 2, kSizes, pSizes, sSizes);

  // provide scaling parameters
  static const float alpha32(1), beta32(0);
  static const double alpha64(1), beta64(0);
  const void* alpha =
      gradO->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&alpha32) : reinterpret_cast<const void*>(&alpha64);
  const void* beta =
      gradO->sizeOfT() <= 4 ? reinterpret_cast<const void*>(&beta32) : reinterpret_cast<const void*>(&beta64);

  if (mode == CUDNN_POOLING_MAX) {
    // cuDNN max-pool backward locates each window's maximum through the forward output y, so y is recomputed into
    // a dense buffer of gradO's shape
    std::vector<LongType> yShape;
    for (int i = 0; i < gradO->rankOf(); ++i) yShape.push_back(gradO->sizeAt(i));
    NDArray y('c', yShape, gradO->dataType(), gradO->getContext());
    CudnnTensor yDesc;
    setCudnnTensorFromArray(yDesc, cudnnDataType(y.dataType()), y, axes);

    NDArray::prepareSpecialUse({gradI, &y}, {input, gradO});
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnPoolingForward),
        cudnnPoolingForward(*handle, pooling, alpha, x, input->specialBuffer(), beta, yDesc, y.specialBuffer()));
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnPoolingBackward),
        cudnnPoolingBackward(*handle, pooling, alpha, yDesc, y.specialBuffer(), dz, gradO->specialBuffer(), x,
                             input->specialBuffer(), beta, dx, gradI->specialBuffer()));
    NDArray::registerSpecialUse({gradI, &y}, {input, gradO});
  } else {
    NDArray::prepareSpecialUse({gradI}, {input, gradO});
    // average pooling backward does not read y, cuDNN only needs its descriptor
    CHECK_CUDNN_FAILURE_MSG(
        STRINGIZE(cudnnPoolingBackward),
        cudnnPoolingBackward(*handle, pooling, alpha, dz, gradO->specialBuffer(), dz, gradO->specialBuffer(), x,
                             input->specialBuffer(), beta, dx, gradI->specialBuffer()));
    NDArray::registerSpecialUse({gradI}, {input, gradO});
  }
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
