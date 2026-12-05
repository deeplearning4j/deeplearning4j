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

#include <graph/kernelspec/ConvolutionPadding.h>
#include <graph/kernelspec/MatmulContract.h>
#include <helpers/DebugHelper.h>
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
// Delegates to the one central kernelspec::VendorTensorLayout; the null/empty short-circuit is kept because
// several call sites pass optional arguments that may legitimately be nullptr or (declined) empty.
bool cudnnIsDenseC(NDArray* array) {
  if (array == nullptr) return true;
  if (array->isEmpty()) return false;
  return kernelspec::vendorTensorLayoutOf(*array).isDenseC();
}

//////////////////////////////////////////////////////////////////////////
// stridesFitInt32() alone only bounds magnitude; the original hand-rolled loop also required every non-unit
// stride to be positive (cuDNN never takes a zero or negative stride), so that is checked explicitly too.
bool cudnnStridesRepresentable(NDArray* array) {
  if (array == nullptr) return true;
  if (array->isEmpty()) return false;
  const kernelspec::VendorTensorLayout layout = kernelspec::vendorTensorLayoutOf(*array);
  return !layout.hasNegativeStride() && !layout.hasZeroStride() && layout.stridesFitInt32();
}

//////////////////////////////////////////////////////////////////////////
void setCudnnTensorFromArray(CudnnTensor& desc, cudnnDataType_t dataType, NDArray& array,
                             const std::vector<int>& axes) {
  if (!cudnnStridesRepresentable(&array)) {
    THROW_EXCEPTION("cuDNN tensor descriptor: array shape/strides do not fit a strided cuDNN descriptor");
  }
  // The one central kernelspec::VendorTensorLayout already carries the dense-chain-respecting stride for every
  // size-1 axis (vendorStrides); a unit axis is never actually addressed, so any positive stride describes it
  // correctly, and vendorStrides is the one place that rule is computed (replacing the former per-call "whole-view
  // extent" substitution).
  const kernelspec::VendorTensorLayout layout = kernelspec::vendorTensorLayoutOf(array);
  const int rank = layout.rank;
  const int nbDims = static_cast<int>(axes.size());
  if (nbDims < 1 || nbDims > CUDNN_DIM_MAX) {
    THROW_EXCEPTION("cuDNN tensor descriptor: unsupported number of descriptor dimensions");
  }

  std::vector<int> dims, strides;
  dims.reserve(std::max(nbDims, 4));
  strides.reserve(std::max(nbDims, 4));
  for (int d = 0; d < nbDims; ++d) {
    const int axis = axes[d];
    if (axis < 0 || axis >= rank) THROW_EXCEPTION("cuDNN tensor descriptor: axis out of range");
    dims.push_back(static_cast<int>(layout.dims[axis]));
    strides.push_back(static_cast<int>(layout.vendorStrides[axis]));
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
// The ONE cuDNN dtype table (cudnnUtils.h states what each family is and which types it leaves out, and why). The
// array is indexed by CudnnFamily; the row registrations and the capability CHECKs both read it.
const std::vector<DataType>& cudnnFamilyStorage(CudnnFamily family) {
  static const std::vector<DataType> tables[] = {
      /* ACTIVATION          */ {HALF, FLOAT32, DOUBLE},
      /* ACTIVATION_GRADIENT */ {HALF, FLOAT32, DOUBLE},
      /* OP_TENSOR           */ {HALF, FLOAT32, DOUBLE},
      /* REDUCE              */ {HALF, FLOAT32, DOUBLE},
      /* INDEX_REDUCE        */ {FLOAT32, DOUBLE},
      /* NORM                */ {HALF, FLOAT32, DOUBLE},
      /* LRN                 */ {FLOAT32, DOUBLE},
      /* LRN_BACKWARD        */ {HALF, FLOAT32, DOUBLE},
      /* POOLING             */ {HALF, FLOAT32, BFLOAT16, DOUBLE},
      /* CONVOLUTION         */ {HALF, BFLOAT16, FLOAT32, DOUBLE},
      /* DENSE_RECURRENCE    */ {HALF, FLOAT32, DOUBLE},
      /* AFFINE_GRID         */ {HALF, FLOAT32, DOUBLE},
      /* GRID_SAMPLE         */ {HALF, FLOAT32, DOUBLE},
      /* MATMUL              */ {FLOAT32, BFLOAT16, HALF},
  };
  static_assert(sizeof(tables) / sizeof(tables[0]) == static_cast<size_t>(CudnnFamily::COUNT),
                "every CudnnFamily needs exactly one storage list");
  const size_t index = static_cast<size_t>(family);
  if (index >= static_cast<size_t>(CudnnFamily::COUNT)) THROW_EXCEPTION("cuDNN dtype table: unknown family");
  return tables[index];
}

bool cudnnFamilyStores(CudnnFamily family, DataType storage) {
  const std::vector<DataType>& storages = cudnnFamilyStorage(family);
  return std::find(storages.begin(), storages.end(), storage) != storages.end();
}

//////////////////////////////////////////////////////////////////////////
// The cuDNN compute-type rule (cudnnUtils.h): the central DOUBLE_OR_FLOAT32 accumulator policy, mapped to its cuDNN
// enumerator.
cudnnDataType_t cudnnComputeType(DataType storage) {
  return cudnnDataType(kernelspec::floatAccumulatorOf(storage, kernelspec::FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32));
}

const void* cudnnScalingFactor(DataType storage, const float& as32, const double& as64) {
  return cudnnComputeType(storage) == CUDNN_DATA_DOUBLE ? static_cast<const void*>(&as64)
                                                        : static_cast<const void*>(&as32);
}

//////////////////////////////////////////////////////////////////////////
std::string cudnnOperandRejection(const char* consumer, const std::vector<NDArray*>& operands, CudnnFamily family,
                                  int minRank, int maxRank) {
  kernelspec::VendorOperandRule rule = kernelspec::cudnnOperandRule(consumer);
  rule.minRank = minRank;
  rule.maxRank = maxRank;
  rule.computeTypes = cudnnFamilyStorage(family);
  return kernelspec::vendorOperandRejection(rule, operands);
}

std::string cudnnOperandRejection(const char* consumer, std::initializer_list<NDArray*> operands, CudnnFamily family,
                                  int minRank, int maxRank) {
  return cudnnOperandRejection(consumer, std::vector<NDArray*>(operands.begin(), operands.end()), family, minRank,
                               maxRank);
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
// Central cuDNN operand admission (kernelspec::cudnnOperandRule + vendorOperandRejection). `data` arrays (x, y, dx,
// dy) need only explicit non-negative int32-representable strides (STRIDED); `packed` arrays (filters, the
// bias/gradB descriptor) are addressed by cuDNN as a dense buffer (DENSE_C). Both groups share one dtype in
// cudnnFamilyStorage(CudnnFamily::CONVOLUTION); a null entry is a legitimately absent optional operand (bias), not a
// rejection, so nulls are filtered out of each group before admission rather than rejected outright.
std::string convCudnnOperandRejection(const std::vector<NDArray*>& data, const std::vector<NDArray*>& packed) {
  DataType type = DataType::UNKNOWN;
  for (auto group : {&data, &packed}) {
    for (auto array : *group) {
      if (array == nullptr) continue;
      const DataType t = array->dataType();
      if (type == DataType::UNKNOWN) {
        type = t;
      } else if (t != type) {
        return "cuDNN convolution: operand dtype " + DataTypeUtils::asString(t) + " differs from " +
               DataTypeUtils::asString(type);
      }
    }
  }
  if (type == DataType::UNKNOWN) return "cuDNN convolution: no operand supplied";

  // An empty filtered group (every entry in that group was the legitimately-absent optional operand) is not a
  // rejection; vendorOperandRejection itself declines an empty list ("no operands"), so only non-empty groups call it.
  std::vector<NDArray*> nonNullData;
  for (auto array : data) if (array != nullptr) nonNullData.push_back(array);
  if (!nonNullData.empty()) {
    const std::string why = cudnnOperandRejection("cuDNN convolution", nonNullData, CudnnFamily::CONVOLUTION);
    if (!why.empty()) return why;
  }

  std::vector<NDArray*> nonNullPacked;
  for (auto array : packed) if (array != nullptr) nonNullPacked.push_back(array);
  if (!nonNullPacked.empty()) {
    kernelspec::VendorOperandRule packedRule = kernelspec::cudnnOperandRule("cuDNN convolution");
    packedRule.computeTypes = cudnnFamilyStorage(CudnnFamily::CONVOLUTION);
    packedRule.layout = kernelspec::VendorLayoutRule::DENSE_C;
    const std::string why = kernelspec::vendorOperandRejection(packedRule, nonNullPacked);
    if (!why.empty()) return why;
  }

  return "";
}

bool convCudnnOperandsUsable(const std::vector<NDArray*>& data, const std::vector<NDArray*>& packed) {
  return convCudnnOperandRejection(data, packed).empty();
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
void setCudnnConvMathType(ConvolutionDesc& conv) {
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnSetConvolutionMathType),
                          cudnnSetConvolutionMathType(conv, cudnnStrictMathType()));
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

// True while the handle's stream (vendorOpStream: the capture stream under capture) is being captured into a CUDA
// graph. Ground truth on that stream (DebugHelper::streamIsBeingCaptured, the same stream sd::vendorCaptureActive asks
// about) decides it; the capture-region flags are not consulted. cudnnFind* benchmarks on cuDNN-internal streams and
// would invalidate a capture.
static bool convAlgoCapturing(cudnnHandle_t handle) {
  cudaStream_t stream = nullptr;
  CHECK_CUDNN_FAILURE_MSG(STRINGIZE(cudnnGetStream), cudnnGetStream(handle, &stream));
  return DebugHelper::streamIsBeingCaptured(&stream);
}

// The algorithm a cudnnFind* / cudnnGet*Algorithm_v7 result yields: the first (fastest for Find, best-ranked for the
// heuristic) candidate cudnnConvAlgoAcceptable admits (cudnnNumerics.h): it runs with the descriptor's own math type, so
// a result can never switch the call to tensor-op / TF32 math, and cuDNN reports it deterministic, so a backward pass
// never accumulates through atomics
template <typename Perf>
static int pickConvAlgo(const Perf* perf, int count, cudnnMathType_t mathType, const char* what) {
  for (int i = 0; i < count; ++i)
    if (cudnnConvAlgoAcceptable(perf[i], mathType)) return static_cast<int>(perf[i].algo);
  std::string message =
      std::string(what) + ": no deterministic algorithm supports these descriptors with the requested math type";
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
  if (convAlgoCapturing(handle)) {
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
  if (convAlgoCapturing(handle)) {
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
  if (convAlgoCapturing(handle)) {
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
// Vendor-authoritative BFLOAT16 admission for convolution (ADR-0159 Section B6):
// cudnnGetConvolution{Forward,BackwardData,BackwardFilter}Algorithm_v7 -- the SAME non-executing
// heuristic query cudnnConvForwardAlgo/cudnnConvBackwardDataAlgo/cudnnConvBackwardFilterAlgo above
// already use under capture (convAlgoCapturing) -- report a per-candidate status for every
// algorithm cuDNN knows, with no benchmarking and no kernel launch, so this is capture-safe and
// legal to call from a plain (non-capturing) capability() admission check too, unlike
// cudnnFindConvolution*Algorithm (which benchmarks real kernel launches). True when at least one
// candidate passes cudnnConvAlgoAcceptable (the same filter pickConvAlgo uses above: success, the
// descriptor's own math type, deterministic). cudnnDeviceComputesBfloat16 (cudnnPrimitives.cu) answers "can this GPU
// architecture run BFLOAT16 tensor ops at all" (a true SM-generation fact); this answers the
// finer, per-shape question "does cuDNN have a usable algorithm for THIS exact descriptor set",
// the same class of gap miopen_bridge::convolutionSolverUsable closes for MIOpen -- both are
// required, neither replaces the other. Declines (false) on ANY non-success, including the
// query's own call status: never throws, since the point is a graceful admission answer for a
// capability() check, not a crash.
bool cudnnConvolutionAlgoExists(cudnnHandle_t handle, CudnnConvProbeDirection direction, cudnnTensorDescriptor_t x,
                                cudnnFilterDescriptor_t w, cudnnConvolutionDescriptor_t conv,
                                cudnnTensorDescriptor_t y) {
  const cudnnMathType_t mathType = convMathType(conv);
  int count = 0;
  switch (direction) {
    case CudnnConvProbeDirection::FORWARD: {
      cudnnConvolutionFwdAlgoPerf_t perf[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
      if (cudnnGetConvolutionForwardAlgorithm_v7(handle, x, w, conv, y, CUDNN_CONVOLUTION_FWD_ALGO_COUNT, &count,
                                                 perf) != CUDNN_STATUS_SUCCESS)
        return false;
      for (int i = 0; i < count; ++i)
        if (cudnnConvAlgoAcceptable(perf[i], mathType)) return true;
      return false;
    }
    case CudnnConvProbeDirection::BACKWARD_DATA: {
      cudnnConvolutionBwdDataAlgoPerf_t perf[CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT];
      if (cudnnGetConvolutionBackwardDataAlgorithm_v7(handle, w, y, conv, x, CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT,
                                                      &count, perf) != CUDNN_STATUS_SUCCESS)
        return false;
      for (int i = 0; i < count; ++i)
        if (cudnnConvAlgoAcceptable(perf[i], mathType)) return true;
      return false;
    }
    case CudnnConvProbeDirection::BACKWARD_WEIGHTS: {
      cudnnConvolutionBwdFilterAlgoPerf_t perf[CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT];
      if (cudnnGetConvolutionBackwardFilterAlgorithm_v7(handle, x, y, conv, w,
                                                        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT, &count,
                                                        perf) != CUDNN_STATUS_SUCCESS)
        return false;
      for (int i = 0; i < count; ++i)
        if (cudnnConvAlgoAcceptable(perf[i], mathType)) return true;
      return false;
    }
  }
  return false;
}

//////////////////////////////////////////////////////////////////////////
// The fused conv + bias call fixes its algorithm (cudnnConvolutionBiasActivationForward with IDENTITY is legal only with
// IMPLICIT_PRECOMP_GEMM), so "some algorithm exists" (cudnnConvolutionAlgoExists) is the wrong question: the answer has
// to be about that one algorithm. Same non-executing Algorithm_v7 query, and the one acceptance rule every legacy
// algorithm candidate goes through (cudnnConvAlgoAcceptable, cudnnNumerics.h: it ran, runs with the descriptor's math
// type, is deterministic), so this row claims native's reproducible result on exactly the terms the searched rows do.
std::string cudnnConvolutionForwardAlgoUsable(cudnnHandle_t handle, cudnnConvolutionFwdAlgo_t algo,
                                              cudnnTensorDescriptor_t x, cudnnFilterDescriptor_t w,
                                              cudnnConvolutionDescriptor_t conv, cudnnTensorDescriptor_t y) {
  const cudnnMathType_t mathType = convMathType(conv);
  cudnnConvolutionFwdAlgoPerf_t perf[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
  int count = 0;
  const cudnnStatus_t queried =
      cudnnGetConvolutionForwardAlgorithm_v7(handle, x, w, conv, y, CUDNN_CONVOLUTION_FWD_ALGO_COUNT, &count, perf);
  if (queried != CUDNN_STATUS_SUCCESS)
    return std::string("cudnnGetConvolutionForwardAlgorithm_v7 failed: ") + cudnnGetErrorString(queried);
  for (int i = 0; i < count; ++i) {
    if (perf[i].algo != algo) continue;
    if (cudnnConvAlgoAcceptable(perf[i], mathType)) return "";
    return std::string("cuDNN does not accept the algorithm for this descriptor set (its status is ") +
           cudnnGetErrorString(perf[i].status) +
           "; it must also run the descriptor's own math type and be deterministic)";
  }
  return "cuDNN's Algorithm_v7 query does not list the algorithm for this descriptor set";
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
  const LongType pHsum = kernelspec::convolutionTotalPad(iH, oH, kH, sH, dH);
  const LongType pWsum = kernelspec::convolutionTotalPad(iW, oW, kW, sW, dW);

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
// See the doc comment on the declaration (cudnnUtils.h) for why this is
// unconditional (whenever pH or pW is non-zero) and why the real data lands
// at offset pH/pW rather than offset 0 the way checkConv2dCUDNNPadAsymmetric's
// occasional extra row/col does.
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv2dCUDNNPadCausal(
    NDArray* input, NDArray* gradI, const int pH, const int pW, const bool isNCHW) {
  std::unique_ptr<NDArray> uNewInput = {}, uNewGradI = {};

  if (pH <= 0 && pW <= 0) return std::make_tuple(std::move(uNewInput), std::move(uNewGradI));

  auto* newShapePtr = input->getShapeAsVector();
  std::vector<LongType> newShape = *newShapePtr;
  delete newShapePtr;

  const int iHposition = isNCHW ? 2 : 1;

  newShape[iHposition] += pH;
  newShape[iHposition + 1] += pW;

  // A fresh NDArray's buffer is zero-initialized, so the prepended pH rows /
  // pW cols left outside the assign below are already the causal zero-pad.
  uNewInput.reset(new NDArray(input->ordering(), newShape, input->dataType(), input->getContext()));

  if (isNCHW)
    (*uNewInput)({0, 0, 0, 0, pH, pH + input->sizeAt(2), pW, pW + input->sizeAt(3)})->assign(input);
  else
    (*uNewInput)({0, 0, pH, pH + input->sizeAt(1), pW, pW + input->sizeAt(2), 0, 0})->assign(input);

  if (gradI != nullptr)
    uNewGradI.reset(new NDArray(gradI->ordering(), newShape, gradI->dataType(), gradI->getContext()));
  return std::make_tuple(std::move(uNewInput), std::move(uNewGradI));
}

//////////////////////////////////////////////////////////////////////////
std::tuple<std::unique_ptr<NDArray>, std::unique_ptr<NDArray>> checkConv3dCUDNNPadAsymmetric(
    NDArray* input, NDArray* gradI, const int iD, const int iH, const int iW, const int oD, const int oH,
    const int oW, const int kD, const int kH, const int kW, const int sD, const int sH, const int sW, const int pD,
    const int pH, const int pW, const int dD, const int dH, const int dW, const bool isNCDHW) {
  const LongType pDsum = kernelspec::convolutionTotalPad(iD, oD, kD, sD, dD);
  const LongType pHsum = kernelspec::convolutionTotalPad(iH, oH, kH, sH, dH);
  const LongType pWsum = kernelspec::convolutionTotalPad(iW, oW, kW, sW, dW);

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

//////////////////////////////////////////////////////////////////////////
bool pooling2dCudnnUsable(const char* opName, const kernelspec::ConvolutionContract& contract, NDArray* input,
                          NDArray* output, NDArray* gradI, const bool isAvg) {
  Requirements req(opName);
  if (!req.expectTrue(makeInfoVariable(contract.supported(), contract.reason.c_str()))) return false;
  const LongType kH = contract.kernel[0], kW = contract.kernel[1], sH = contract.stride[0], sW = contract.stride[1];
  // padBefore is native pooling's own resolved padding (the contract decodes pooling's bool isSameMode exactly as
  // native does: any nonzero value is SAME via calcPadding2D)
  const LongType pH = contract.padBefore[0], pW = contract.padBefore[1];
  const LongType dH = contract.dilation[0], dW = contract.dilation[1];
  const bool avgIncludePad = isAvg && contract.avgPoolIncludePad;  // extraParam0 == 1
  const bool avgDivisorMode01 = !isAvg || contract.avgPoolDivides;   // extraParam0 is 0 or 1
  const bool isNCHW = contract.isNCHW;

  if (!(req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 4) &&
        req.expectEq(makeInfoVariable(output->rankOf(), RANK_MSG_INPUT_ "#output"), 4) &&
        req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->rankOf() == 4, RANK_MSG_OUTPUT0))))
    return false;

  const LongType iH = input->sizeAt(isNCHW ? 2 : 1), iW = input->sizeAt(isNCHW ? 3 : 2);
  const LongType oH = output->sizeAt(isNCHW ? 2 : 1), oW = output->sizeAt(isNCHW ? 3 : 2);

  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  std::vector<NDArray*> poolingOperands = {input, output};
  if (gradI != nullptr) poolingOperands.push_back(gradI);
  const std::string poolingWhy = cudnnOperandRejection(opName, poolingOperands, CudnnFamily::POOLING);
  req.expectTrue(makeInfoVariable(poolingWhy.empty(), "CUDNN_OPERANDS"), poolingWhy.c_str()) &&
      req.expectTrue(makeInfoVariable(dH == 1 && dW == 1, "DILATION_IS_1"), "cuDNN pooling has no dilation") &&
      req.expectTrue(makeInfoVariable(kH >= 1 && kW >= 1 && sH >= 1 && sW >= 1 && kH <= intMax && kW <= intMax &&
                                          sH <= intMax && sW <= intMax,
                                      "KERNEL_STRIDE_POSITIVE")) &&
      req.expectTrue(makeInfoVariable(pH >= 0 && pW >= 0 && pH < kH && pW < kW, "PADDING_BELOW_KERNEL")) &&
      req.expectTrue(makeInfoVariable(avgDivisorMode01, "AVG_DIVISOR_MODE_0_OR_1")) &&
      req.expectTrue(makeInfoVariable(!avgIncludePad ||
                                          (poolingWindowsInsidePaddedInput(iH, oH, kH, sH, pH) &&
                                           poolingWindowsInsidePaddedInput(iW, oW, kW, sW, pW)),
                                      "INCLUDE_PADDING_WINDOWS_INSIDE_SYMMETRIC_PADDING"));
  req.logTheSuccess();
  return req;
}

//////////////////////////////////////////////////////////////////////////
bool pooling3dCudnnUsable(const char* opName, const kernelspec::ConvolutionContract& contract, NDArray* input,
                          NDArray* output, NDArray* gradI, const bool isAvg) {
  Requirements req(opName);
  if (!req.expectTrue(makeInfoVariable(contract.supported(), contract.reason.c_str()))) return false;
  const LongType kD = contract.kernel[0], kH = contract.kernel[1], kW = contract.kernel[2];
  const LongType sD = contract.stride[0], sH = contract.stride[1], sW = contract.stride[2];
  // see pooling2dCudnnUsable: padBefore is native pooling's own resolved (nonzero-is-SAME) padding
  const LongType pD = contract.padBefore[0], pH = contract.padBefore[1], pW = contract.padBefore[2];
  const LongType dD = contract.dilation[0], dH = contract.dilation[1], dW = contract.dilation[2];
  const bool avgIncludePad = isAvg && contract.avgPoolIncludePad;  // extraParam0 == 1
  const bool avgDivisorMode01 = !isAvg || contract.avgPoolDivides;   // extraParam0 is 0 or 1
  const bool isNCDHW = contract.isNCHW;

  if (!(req.expectEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT0), 5) &&
        req.expectEq(makeInfoVariable(output->rankOf(), RANK_MSG_INPUT_ "#output"), 5) &&
        req.expectTrue(makeInfoVariable(gradI == nullptr || gradI->rankOf() == 5, RANK_MSG_OUTPUT0))))
    return false;

  const int firstSpatial = isNCDHW ? 2 : 1;
  const LongType iD = input->sizeAt(firstSpatial), iH = input->sizeAt(firstSpatial + 1),
                 iW = input->sizeAt(firstSpatial + 2);
  const LongType oD = output->sizeAt(firstSpatial), oH = output->sizeAt(firstSpatial + 1),
                 oW = output->sizeAt(firstSpatial + 2);

  const LongType intMax = static_cast<LongType>(std::numeric_limits<int>::max());
  std::vector<NDArray*> poolingOperands = {input, output};
  if (gradI != nullptr) poolingOperands.push_back(gradI);
  const std::string poolingWhy = cudnnOperandRejection(opName, poolingOperands, CudnnFamily::POOLING);
  req.expectTrue(makeInfoVariable(poolingWhy.empty(), "CUDNN_OPERANDS"), poolingWhy.c_str()) &&
      req.expectTrue(makeInfoVariable(dD == 1 && dH == 1 && dW == 1, "DILATION_IS_1"), "cuDNN pooling has no dilation") &&
      req.expectTrue(makeInfoVariable(kD >= 1 && kH >= 1 && kW >= 1 && sD >= 1 && sH >= 1 && sW >= 1 &&
                                          kD <= intMax && kH <= intMax && kW <= intMax && sD <= intMax &&
                                          sH <= intMax && sW <= intMax,
                                      "KERNEL_STRIDE_POSITIVE")) &&
      req.expectTrue(makeInfoVariable(pD >= 0 && pH >= 0 && pW >= 0 && pD < kD && pH < kH && pW < kW,
                                      "PADDING_BELOW_KERNEL")) &&
      req.expectTrue(makeInfoVariable(avgDivisorMode01, "AVG_DIVISOR_MODE_0_OR_1")) &&
      req.expectTrue(makeInfoVariable(!avgIncludePad ||
                                          (poolingWindowsInsidePaddedInput(iD, oD, kD, sD, pD) &&
                                           poolingWindowsInsidePaddedInput(iH, oH, kH, sH, pH) &&
                                           poolingWindowsInsidePaddedInput(iW, oW, kW, sW, pW)),
                                      "INCLUDE_PADDING_WINDOWS_INSIDE_SYMMETRIC_PADDING"));
  req.logTheSuccess();
  return req;
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
