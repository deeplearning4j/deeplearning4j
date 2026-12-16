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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <math/WrappingArithmetic.h>
#include <math/templatemath.h>

#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/merge_exact_order.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/op_types.h>

#include <numeric>
#include <type_traits>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {
namespace {

constexpr int kMergeShmemPtrs = 64;

inline bool mergeAllSameDense(const LongType* refShapeInfo, const std::vector<NDArray*>& arrs, int count) {
  if (shape::isDenseRowMajor(refShapeInfo)) {
    bool allC = true;
    for (int i = 0; i < count; ++i) {
      if (!shape::equalsSoft(refShapeInfo, arrs[i]->shapeInfo()) || !shape::isDenseRowMajor(arrs[i]->shapeInfo())) {
        allC = false;
        break;
      }
    }
    if (allC) return true;
  }
  if (shape::strideDescendingCAscendingF(const_cast<LongType*>(refShapeInfo))) {
    for (int i = 0; i < count; ++i) {
      if (!shape::haveSameShapeAndStrides(refShapeInfo, arrs[i]->shapeInfo())) return false;
    }
    return true;
  }
  return false;
}

inline bool mergeAllSameShape(const LongType* refShapeInfo, const std::vector<NDArray*>& arrs, int count) {
  for (int i = 0; i < count; ++i) {
    if (!shape::equalsSoft(refShapeInfo, arrs[i]->shapeInfo())) return false;
  }
  return true;
}

SD_DEVICE SD_INLINE LongType mergeComputeOffset(LongType e, const LongType* shapeInfo) {
  const int r = static_cast<int>(shape::rank(shapeInfo));
  const LongType* sh = shape::shapeOf(shapeInfo);
  const LongType* st = shape::stride(shapeInfo);
  LongType off = 0;
  if (e <= 0xFFFFFFFFLL) {
    uint32_t rem = static_cast<uint32_t>(e);
    for (int d = r - 1; d >= 0; --d) {
      const uint32_t dim = static_cast<uint32_t>(sh[d]);
      const uint32_t c = rem % dim;
      rem /= dim;
      off += static_cast<LongType>(c) * st[d];
    }
  } else {
    LongType rem = e;
    for (int d = r - 1; d >= 0; --d) {
      const LongType dim = sh[d];
      const LongType c = rem % dim;
      rem /= dim;
      off += c * st[d];
    }
  }
  return off;
}

SD_DEVICE SD_INLINE LongType mergeOffsetFromCoords(const LongType* coords, const LongType* shapeInfo) {
  const int r = static_cast<int>(shape::rank(shapeInfo));
  const LongType* st = shape::stride(shapeInfo);
  LongType off = 0;
  for (int d = 0; d < r; ++d) {
    off += coords[d] * st[d];
  }
  return off;
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T, typename Z>
static SD_KERNEL void mergeMaxIndexCudaLauncher(void** inArrs, void** inShapes, const int numArrays, void* voutput,
                                                const LongType* outputShape, LongType length, bool allDense,
                                                bool sameShape) {
  auto output = reinterpret_cast<Z*>(voutput);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int rankOutput;
  __shared__ LongType shOutShape[SD_MAX_RANK];
  __shared__ LongType shOutStride[SD_MAX_RANK];
  __shared__ void* shInArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shInArrs[i] = inArrs[i];
    }
  }
  if (!allDense && threadIdx.x == 0) {
    rankOutput = static_cast<int>(shape::rank(outputShape));
    const LongType* sOut = shape::shapeOf(outputShape);
    const LongType* stOut = shape::stride(outputShape);
    for (int d = 0; d < rankOutput; ++d) {
      shOutShape[d] = sOut[d];
      shOutStride[d] = stOut[d];
    }
  }
  __syncthreads();

  void* const* arrPtrs = useShPtrs ? shInArrs : inArrs;

  if (allDense) {
    for (LongType e = tid; e < length; e += step) {
      T mVal = reinterpret_cast<const T*>(arrPtrs[0])[e];
      Z mIdx(0);
      for (int i = 1; i < numArrays; ++i) {
        const T val = reinterpret_cast<const T*>(arrPtrs[i])[e];
        if (sd::math::sd_mergeMaxWins<T>(val, mVal)) {
          mIdx = static_cast<Z>(i);
          mVal = val;
        }
      }
      output[e] = mIdx;
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType outputOffset = 0;
    LongType rem = e;
    for (int d = rankOutput - 1; d >= 0; --d) {
      const LongType dim = shOutShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      outputOffset += c * shOutStride[d];
    }

    auto x0 = reinterpret_cast<const T*>(arrPtrs[0]);
    auto xShape0 = reinterpret_cast<const LongType*>(inShapes[0]);
    const LongType xOffset0 = sameShape ? mergeOffsetFromCoords(coords, xShape0) : mergeComputeOffset(e, xShape0);

    T mVal = x0[xOffset0];
    Z mIdx(0);

    for (int i = 1; i < numArrays; ++i) {
      auto x = reinterpret_cast<const T*>(arrPtrs[i]);
      auto xShape = reinterpret_cast<const LongType*>(inShapes[i]);
      const LongType xOffset = sameShape ? mergeOffsetFromCoords(coords, xShape) : mergeComputeOffset(e, xShape);
      const T val = x[xOffset];
      if (sd::math::sd_mergeMaxWins<T>(val, mVal)) {
        mIdx = static_cast<Z>(i);
        mVal = val;
      }
    }

    output[outputOffset] = mIdx;
  }
}


template <typename T, typename Z>
static void mergeMaxIndex_(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  int nArrSize = static_cast<int>(inArrs.size());
  const bool allDense = mergeAllSameDense(output.shapeInfo(), inArrs, nArrSize);
  const bool sameShape = allDense || mergeAllSameShape(output.shapeInfo(), inArrs, nArrSize);
  std::vector<const void*> inBuffers(nArrSize);
  std::vector<const void*> inShapes;
  if (!allDense) inShapes.resize(nArrSize);

  for (int e = 0; e < nArrSize; e++) {
    inBuffers[e] = inArrs[e]->specialBuffer();
    if (!allDense) inShapes[e] = inArrs[e]->specialShapeInfo();
  }

  PointersManager manager(context, "mergeMaxIndex");

  auto pInBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(inBuffers.data(), inBuffers.size() * sizeof(void*)));
  void** pInShapes =
      allDense ? nullptr
               : reinterpret_cast<void**>(manager.replicatePointer(inShapes.data(), inShapes.size() * sizeof(void*)));
  auto length = output.lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);
  mergeMaxIndexCudaLauncher<T, Z><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z, *context->getCudaStream()>>>(
      pInBuffers, pInShapes, nArrSize, output.specialBuffer(), output.specialShapeInfo(), length, allDense, sameShape);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeMaxIndexCudaLauncher failed");
}

//////////////////////////////////////////////////////////////////////////
// mergeMaxIndexCudaLauncher for inputs of different storage types (or one storage the typed kernel has no
// instantiation for): each input is read in its own type through the per-input dtype table and compared through the
// exact cross-type order (helpers/merge_exact_order.h, shared with the CPU fold), so no input is reinterpreted at
// another input's width and no value is rounded.
template <typename Z>
static SD_KERNEL void mergeMaxIndexExactCudaLauncher(void** inArrs, void** inShapes, const DataType* inTypes,
                                                     const int numArrays, void* voutput, const LongType* outputShape,
                                                     LongType length, bool allDense, bool sameShape) {
  auto output = reinterpret_cast<Z*>(voutput);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int rankOutput;
  __shared__ LongType shOutShape[SD_MAX_RANK];
  __shared__ LongType shOutStride[SD_MAX_RANK];
  __shared__ void* shInArrs[kMergeShmemPtrs];
  __shared__ DataType shInTypes[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shInArrs[i] = inArrs[i];
      shInTypes[i] = inTypes[i];
    }
  }
  if (!allDense && threadIdx.x == 0) {
    rankOutput = static_cast<int>(shape::rank(outputShape));
    const LongType* sOut = shape::shapeOf(outputShape);
    const LongType* stOut = shape::stride(outputShape);
    for (int d = 0; d < rankOutput; ++d) {
      shOutShape[d] = sOut[d];
      shOutStride[d] = stOut[d];
    }
  }
  __syncthreads();

  void* const* arrPtrs = useShPtrs ? shInArrs : inArrs;
  const DataType* typePtrs = useShPtrs ? shInTypes : inTypes;

  if (allDense) {
    for (LongType e = tid; e < length; e += step) {
      MergeExactKey mVal = mergeExactKeyAt(arrPtrs[0], e, typePtrs[0]);
      Z mIdx(0);
      for (int i = 1; i < numArrays; ++i) {
        const MergeExactKey val = mergeExactKeyAt(arrPtrs[i], e, typePtrs[i]);
        if (mergeExactWins(val, mVal)) {
          mIdx = static_cast<Z>(i);
          mVal = val;
        }
      }
      output[e] = mIdx;
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType outputOffset = 0;
    LongType rem = e;
    for (int d = rankOutput - 1; d >= 0; --d) {
      const LongType dim = shOutShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      outputOffset += c * shOutStride[d];
    }

    auto xShape0 = reinterpret_cast<const LongType*>(inShapes[0]);
    const LongType xOffset0 = sameShape ? mergeOffsetFromCoords(coords, xShape0) : mergeComputeOffset(e, xShape0);

    MergeExactKey mVal = mergeExactKeyAt(arrPtrs[0], xOffset0, typePtrs[0]);
    Z mIdx(0);

    for (int i = 1; i < numArrays; ++i) {
      auto xShape = reinterpret_cast<const LongType*>(inShapes[i]);
      const LongType xOffset = sameShape ? mergeOffsetFromCoords(coords, xShape) : mergeComputeOffset(e, xShape);
      const MergeExactKey val = mergeExactKeyAt(arrPtrs[i], xOffset, typePtrs[i]);
      if (mergeExactWins(val, mVal)) {
        mIdx = static_cast<Z>(i);
        mVal = val;
      }
    }

    output[outputOffset] = mIdx;
  }
}

template <typename Z>
static void mergeMaxIndexExact_(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  int nArrSize = static_cast<int>(inArrs.size());
  const bool allDense = mergeAllSameDense(output.shapeInfo(), inArrs, nArrSize);
  const bool sameShape = allDense || mergeAllSameShape(output.shapeInfo(), inArrs, nArrSize);
  std::vector<const void*> inBuffers(nArrSize);
  std::vector<const void*> inShapes;
  if (!allDense) inShapes.resize(nArrSize);
  std::vector<DataType> inTypes(nArrSize);

  for (int e = 0; e < nArrSize; e++) {
    inBuffers[e] = inArrs[e]->specialBuffer();
    if (!allDense) inShapes[e] = inArrs[e]->specialShapeInfo();
    inTypes[e] = inArrs[e]->dataType();
  }

  PointersManager manager(context, "mergeMaxIndexExact");

  auto pInBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(inBuffers.data(), inBuffers.size() * sizeof(void*)));
  void** pInShapes =
      allDense ? nullptr
               : reinterpret_cast<void**>(manager.replicatePointer(inShapes.data(), inShapes.size() * sizeof(void*)));
  auto pInTypes =
      reinterpret_cast<const DataType*>(manager.replicatePointer(inTypes.data(), inTypes.size() * sizeof(DataType)));
  auto length = output.lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);
  mergeMaxIndexExactCudaLauncher<Z><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z,
                                      *context->getCudaStream()>>>(pInBuffers, pInShapes, pInTypes, nArrSize,
                                                                   output.specialBuffer(), output.specialShapeInfo(),
                                                                   length, allDense, sameShape);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeMaxIndexExactCudaLauncher failed");
}

// The typed kernel runs when every input shares one storage its SD_NUMERIC_TYPES instantiation covers (BOOL and FP8
// are outside it). Every other call -- mixed storages, or a shared BOOL/FP8 storage (mergemax_bp's routing pass
// admits BOOL) -- takes the exact kernel: reading every input as input 0's type would read a narrower input past its
// end and a wider one as garbage. The CPU fold makes the same split.
static bool mergeMaxIndexOneTypedStorage(const std::vector<NDArray*>& inArrs) {
  const DataType first = inArrs[0]->dataType();
  if (first == DataType::BOOL || first == DataType::FLOAT8 || first == DataType::FLOAT8_E5M2) return false;
  for (NDArray* array : inArrs)
    if (array->dataType() != first) return false;
  return true;
}

void mergeMaxIndex(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  const bool typed = mergeMaxIndexOneTypedStorage(inArrs);
  // Admission before prepareSpecialUse, so a refused call leaves no open bracket.
  if (!typed) {
    for (NDArray* array : inArrs) {
      if (!isMergeExactType(array->dataType())) {
        const std::string message = "mergemaxindex: input type " + DataTypeUtils::asString(array->dataType()) +
                                    " has no exact order against the other inputs";
        THROW_EXCEPTION(message.c_str());
      }
    }
  }

  NDArray::prepareSpecialUse({&output}, inArrs);

  if (typed) {
    BUILD_DOUBLE_SELECTOR(inArrs[0]->dataType(), output.dataType(), mergeMaxIndex_, (context, inArrs, output),
                          SD_NUMERIC_TYPES, SD_INDEXING_TYPES);
  } else {
    BUILD_SINGLE_SELECTOR(output.dataType(), mergeMaxIndexExact_, (context, inArrs, output), SD_INDEXING_TYPES);
  }

  NDArray::registerSpecialUse({&output}, inArrs);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void mergeMaxCudaLauncher(void** inArrs, void** inShapes, const int numArrays, void* voutput,
                                           const LongType* outputShape, LongType length, bool allDense,
                                           bool sameShape) {
  auto output = reinterpret_cast<T*>(voutput);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int rankOutput;
  __shared__ LongType shOutShape[SD_MAX_RANK];
  __shared__ LongType shOutStride[SD_MAX_RANK];
  __shared__ void* shInArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shInArrs[i] = inArrs[i];
    }
  }
  if (!allDense && threadIdx.x == 0) {
    rankOutput = static_cast<int>(shape::rank(outputShape));
    const LongType* sOut = shape::shapeOf(outputShape);
    const LongType* stOut = shape::stride(outputShape);
    for (int d = 0; d < rankOutput; ++d) {
      shOutShape[d] = sOut[d];
      shOutStride[d] = stOut[d];
    }
  }
  __syncthreads();

  void* const* arrPtrs = useShPtrs ? shInArrs : inArrs;

  if (allDense) {
    for (LongType e = tid; e < length; e += step) {
      T mVal = reinterpret_cast<const T*>(arrPtrs[0])[e];
      for (int i = 1; i < numArrays; ++i) {
        const T val = reinterpret_cast<const T*>(arrPtrs[i])[e];
        if (sd::math::sd_mergeMaxWins<T>(val, mVal)) {
          mVal = val;
        }
      }
      output[e] = mVal;
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType outputOffset = 0;
    LongType rem = e;
    for (int d = rankOutput - 1; d >= 0; --d) {
      const LongType dim = shOutShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      outputOffset += c * shOutStride[d];
    }

    auto x0 = reinterpret_cast<const T*>(arrPtrs[0]);
    auto xShape0 = reinterpret_cast<const LongType*>(inShapes[0]);
    const LongType xOffset0 = sameShape ? mergeOffsetFromCoords(coords, xShape0) : mergeComputeOffset(e, xShape0);

    T mVal = x0[xOffset0];

    for (int i = 1; i < numArrays; ++i) {
      auto x = reinterpret_cast<const T*>(arrPtrs[i]);
      auto xShape = reinterpret_cast<const LongType*>(inShapes[i]);
      const LongType xOffset = sameShape ? mergeOffsetFromCoords(coords, xShape) : mergeComputeOffset(e, xShape);
      const T val = x[xOffset];
      if (sd::math::sd_mergeMaxWins<T>(val, mVal)) {
        mVal = val;
      }
    }

    output[outputOffset] = mVal;
  }
}

template <typename T>
static void mergeMax_(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  int nArrsSize = static_cast<int>(inArrs.size());
  const bool allDense = mergeAllSameDense(output.shapeInfo(), inArrs, nArrsSize);
  const bool sameShape = allDense || mergeAllSameShape(output.shapeInfo(), inArrs, nArrsSize);

  std::vector<const void*> inBuffers(nArrsSize);
  std::vector<const void*> inShapes;
  if (!allDense) inShapes.resize(nArrsSize);

  for (int e = 0; e < nArrsSize; e++) {
    inBuffers[e] = inArrs[e]->specialBuffer();
    if (!allDense) inShapes[e] = inArrs[e]->specialShapeInfo();
  }

  PointersManager manager(context, "mergeMax");

  auto pInBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(inBuffers.data(), inBuffers.size() * sizeof(void*)));
  void** pInShapes =
      allDense ? nullptr
               : reinterpret_cast<void**>(manager.replicatePointer(inShapes.data(), inShapes.size() * sizeof(void*)));
  auto length = output.lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);
  mergeMaxCudaLauncher<T><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z, *context->getCudaStream()>>>(
      pInBuffers, pInShapes, nArrsSize, output.specialBuffer(), output.specialShapeInfo(), length, allDense, sameShape);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeMaxCudaLauncher failed");
}

void mergeMax(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  NDArray::prepareSpecialUse({&output}, inArrs);

  BUILD_SINGLE_SELECTOR(output.dataType(), mergeMax_, (context, inArrs, output), SD_COMMON_TYPES);

  NDArray::registerSpecialUse({&output}, inArrs);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void mergeMaxBpCudaLauncher(void** inArrs, void** inShapes, const void* vgradient,
                                             const LongType* gradientShape, const int numArrays, void** outArrs,
                                             void** outShapes, LongType length, bool bSameOrderAndEws1) {
  const auto grad = reinterpret_cast<const T*>(vgradient);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int gradRank;
  __shared__ LongType shGradShape[SD_MAX_RANK];
  __shared__ LongType shGradStride[SD_MAX_RANK];
  __shared__ void* shInArrs[kMergeShmemPtrs];
  __shared__ void* shOutArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shInArrs[i] = inArrs[i];
      shOutArrs[i] = outArrs[i];
    }
  }
  if (!bSameOrderAndEws1 && threadIdx.x == 0) {
    gradRank = static_cast<int>(shape::rank(gradientShape));
    const LongType* gShape = shape::shapeOf(gradientShape);
    const LongType* gStride = shape::stride(gradientShape);
    for (int d = 0; d < gradRank; ++d) {
      shGradShape[d] = gShape[d];
      shGradStride[d] = gStride[d];
    }
  }
  __syncthreads();

  void* const* inPtrs = useShPtrs ? shInArrs : inArrs;
  void* const* outPtrs = useShPtrs ? shOutArrs : outArrs;

  if (bSameOrderAndEws1) {
    for (LongType e = tid; e < length; e += step) {
      T mVal = reinterpret_cast<const T*>(inPtrs[0])[e];
      int nMaxIndex = 0;
      for (int i = 1; i < numArrays; ++i) {
        const T val = reinterpret_cast<const T*>(inPtrs[i])[e];
        if (sd::math::sd_mergeMaxWins<T>(val, mVal)) {
          mVal = val;
          nMaxIndex = i;
        }
      }
      reinterpret_cast<T*>(outPtrs[nMaxIndex])[e] = grad[e];
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType gradOffset = 0;
    LongType rem = e;
    for (int d = gradRank - 1; d >= 0; --d) {
      const LongType dim = shGradShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      gradOffset += c * shGradStride[d];
    }

    auto x0 = reinterpret_cast<const T*>(inPtrs[0]);
    const LongType xOffset0 = mergeOffsetFromCoords(coords, reinterpret_cast<const LongType*>(inShapes[0]));
    T mVal = x0[xOffset0];
    int nMaxIndex = 0;

    for (int i = 1; i < numArrays; ++i) {
      auto x = reinterpret_cast<const T*>(inPtrs[i]);
      const LongType xOffset = mergeOffsetFromCoords(coords, reinterpret_cast<const LongType*>(inShapes[i]));
      const T val = x[xOffset];
      if (sd::math::sd_mergeMaxWins<T>(val, mVal)) {
        mVal = val;
        nMaxIndex = i;
      }
    }

    auto output = reinterpret_cast<T*>(outPtrs[nMaxIndex]);
    const LongType zOffset = mergeOffsetFromCoords(coords, reinterpret_cast<const LongType*>(outShapes[nMaxIndex]));
    output[zOffset] = grad[gradOffset];
  }
}


template <typename T>
static void mergeMaxBp_(LaunchContext* context, const std::vector<NDArray*>& inArrs,
                        std::vector<NDArray*>& outArrs, int nArrSize, bool bSameOrderAndEws1) {
  std::vector<const void*> inBuffers(nArrSize), outBuffers(nArrSize);
  std::vector<const void*> inShapes, outShapes;
  if (!bSameOrderAndEws1) {
    inShapes.resize(nArrSize);
    outShapes.resize(nArrSize);
  }

  for (int e = 0; e < nArrSize; e++) {
    inBuffers[e] = inArrs[e]->specialBuffer();
    outBuffers[e] = outArrs[e]->specialBuffer();
    if (!bSameOrderAndEws1) {
      inShapes[e] = inArrs[e]->specialShapeInfo();
      outShapes[e] = outArrs[e]->specialShapeInfo();
    }
  }

  PointersManager manager(context, "mergeMaxBp");

  auto pInBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(inBuffers.data(), inBuffers.size() * sizeof(void*)));
  void** pInShapes =
      bSameOrderAndEws1
          ? nullptr
          : reinterpret_cast<void**>(manager.replicatePointer(inShapes.data(), inShapes.size() * sizeof(void*)));

  auto pOutBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(outBuffers.data(), outBuffers.size() * sizeof(void*)));
  void** pOutShapes =
      bSameOrderAndEws1
          ? nullptr
          : reinterpret_cast<void**>(manager.replicatePointer(outShapes.data(), outShapes.size() * sizeof(void*)));

  auto length = inArrs[nArrSize]->lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);

  mergeMaxBpCudaLauncher<T><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z, *context->getCudaStream()>>>(
      pInBuffers, pInShapes, inArrs[nArrSize]->specialBuffer(), inArrs[nArrSize]->specialShapeInfo(), nArrSize,
      pOutBuffers, pOutShapes, length, bSameOrderAndEws1);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeMaxBpCudaLauncher failed");
}

void mergeMaxBp(LaunchContext* context, const std::vector<NDArray*>& inArrs, std::vector<NDArray*>& outArrs) {
  // not use gradient
  int nArrSize = static_cast<int>(inArrs.size() - 1);

  const std::vector<NDArray*>& out = reinterpret_cast<const std::vector<NDArray*>&>(outArrs);

  NDArray::prepareSpecialUse(out, inArrs);

  const LongType* gradShapeInfo = inArrs[nArrSize]->shapeInfo();
  const bool bSameOrderAndEws1 =
      mergeAllSameDense(gradShapeInfo, inArrs, nArrSize) && mergeAllSameDense(gradShapeInfo, outArrs, nArrSize);

  BUILD_SINGLE_SELECTOR(inArrs[nArrSize]->dataType(), mergeMaxBp_,
                        (context, inArrs, outArrs, nArrSize, bSameOrderAndEws1), SD_COMMON_TYPES);

  NDArray::registerSpecialUse(out, inArrs);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void mergeAvgCudaLauncher(void** inArrs, void** inShapes, const int numArrays, void* voutput,
                                           const LongType* outputShape, LongType length, bool allDense,
                                           bool sameShape) {
  auto output = reinterpret_cast<T*>(voutput);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int rankOutput;
  __shared__ LongType shOutShape[SD_MAX_RANK];
  __shared__ LongType shOutStride[SD_MAX_RANK];
  __shared__ void* shInArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shInArrs[i] = inArrs[i];
    }
  }
  if (!allDense && threadIdx.x == 0) {
    rankOutput = static_cast<int>(shape::rank(outputShape));
    const LongType* sOut = shape::shapeOf(outputShape);
    const LongType* stOut = shape::stride(outputShape);
    for (int d = 0; d < rankOutput; ++d) {
      shOutShape[d] = sOut[d];
      shOutStride[d] = stOut[d];
    }
  }
  __syncthreads();

  void* const* arrPtrs = useShPtrs ? shInArrs : inArrs;
  // the sum and its division by the number of arrays are in the aggregation type
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT denom = static_cast<AccT>(numArrays);

  if (allDense) {
    for (LongType e = tid; e < length; e += step) {
      AccT sum = static_cast<AccT>(0);
      for (int i = 0; i < numArrays; ++i) {
        sum += static_cast<AccT>(reinterpret_cast<const T*>(arrPtrs[i])[e]);
      }
      output[e] = static_cast<T>(sum / denom);
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType outputOffset = 0;
    LongType rem = e;
    for (int d = rankOutput - 1; d >= 0; --d) {
      const LongType dim = shOutShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      outputOffset += c * shOutStride[d];
    }

    AccT sum = static_cast<AccT>(0);
    for (int i = 0; i < numArrays; ++i) {
      auto x = reinterpret_cast<const T*>(arrPtrs[i]);
      auto xShape = reinterpret_cast<const LongType*>(inShapes[i]);
      const LongType xOffset = sameShape ? mergeOffsetFromCoords(coords, xShape) : mergeComputeOffset(e, xShape);
      sum += static_cast<AccT>(x[xOffset]);
    }

    output[outputOffset] = static_cast<T>(sum / denom);
  }
}

template <typename T>
static void mergeAvg_(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  const int nArrSize = static_cast<int>(inArrs.size());
  const bool allDense = mergeAllSameDense(output.shapeInfo(), inArrs, nArrSize);
  const bool sameShape = allDense || mergeAllSameShape(output.shapeInfo(), inArrs, nArrSize);

  std::vector<const void*> inBuffers(nArrSize);
  std::vector<const void*> inShapes;
  if (!allDense) inShapes.resize(nArrSize);

  for (int e = 0; e < nArrSize; e++) {
    inBuffers[e] = inArrs[e]->specialBuffer();
    if (!allDense) inShapes[e] = inArrs[e]->specialShapeInfo();
  }

  PointersManager manager(context, "mergeAvg");

  auto pInBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(inBuffers.data(), inBuffers.size() * sizeof(void*)));
  void** pInShapes =
      allDense ? nullptr
               : reinterpret_cast<void**>(manager.replicatePointer(inShapes.data(), inShapes.size() * sizeof(void*)));
  auto length = output.lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);

  mergeAvgCudaLauncher<T><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z, *context->getCudaStream()>>>(
      pInBuffers, pInShapes, nArrSize, output.specialBuffer(), output.specialShapeInfo(), length, allDense, sameShape);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeAvgCudaLauncher failed");
}

void mergeAvg(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  NDArray::prepareSpecialUse({&output}, inArrs);

  BUILD_SINGLE_SELECTOR(output.dataType(), mergeAvg_, (context, inArrs, output), SD_FLOAT_TYPES);

  NDArray::registerSpecialUse({&output}, inArrs);
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void mergeAvgBpCudaLauncher(const void* vgradient, const LongType* gradientShape, void** outArrs,
                                             void** outShapes, const int numArrays, LongType length,
                                             bool bSameOrderAndEws1) {
  const auto grad = reinterpret_cast<const T*>(vgradient);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int gradRank;
  __shared__ LongType shGradShape[SD_MAX_RANK];
  __shared__ LongType shGradStride[SD_MAX_RANK];
  __shared__ void* shOutArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shOutArrs[i] = outArrs[i];
    }
  }
  if (!bSameOrderAndEws1 && threadIdx.x == 0) {
    gradRank = static_cast<int>(shape::rank(gradientShape));
    const LongType* gShape = shape::shapeOf(gradientShape);
    const LongType* gStride = shape::stride(gradientShape);
    for (int d = 0; d < gradRank; ++d) {
      shGradShape[d] = gShape[d];
      shGradStride[d] = gStride[d];
    }
  }
  __syncthreads();

  void* const* outPtrs = useShPtrs ? shOutArrs : outArrs;
  const T denom = static_cast<T>(numArrays);

  if (bSameOrderAndEws1) {
    for (LongType e = tid; e < length; e += step) {
      const T avgGrad = grad[e] / denom;
      for (int i = 0; i < numArrays; ++i) {
        reinterpret_cast<T*>(outPtrs[i])[e] = avgGrad;
      }
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType gradOffset = 0;
    LongType rem = e;
    for (int d = gradRank - 1; d >= 0; --d) {
      const LongType dim = shGradShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      gradOffset += c * shGradStride[d];
    }

    const T avgGrad = grad[gradOffset] / denom;
    for (int i = 0; i < numArrays; ++i) {
      auto output = reinterpret_cast<T*>(outPtrs[i]);
      const LongType zOffset = mergeOffsetFromCoords(coords, reinterpret_cast<const LongType*>(outShapes[i]));
      output[zOffset] = avgGrad;
    }
  }
}


template <typename T>
static void mergeAvgBp_(LaunchContext* context, NDArray& gradient, std::vector<NDArray*>& outArrs,
                        bool bSameOrderAndEws1) {
  int nArrSize = static_cast<int>(outArrs.size());

  std::vector<const void*> outBuffers(nArrSize);
  std::vector<const void*> outShapes;
  if (!bSameOrderAndEws1) outShapes.resize(nArrSize);

  for (int e = 0; e < nArrSize; e++) {
    outBuffers[e] = outArrs[e]->specialBuffer();
    if (!bSameOrderAndEws1) outShapes[e] = outArrs[e]->specialShapeInfo();
  }

  PointersManager manager(context, "mergeAvgBp");

  auto pOutBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(outBuffers.data(), outBuffers.size() * sizeof(void*)));
  void** pOutShapes =
      bSameOrderAndEws1
          ? nullptr
          : reinterpret_cast<void**>(manager.replicatePointer(outShapes.data(), outShapes.size() * sizeof(void*)));

  auto length = gradient.lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);

  mergeAvgBpCudaLauncher<T><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z, *context->getCudaStream()>>>(
      gradient.specialBuffer(), gradient.specialShapeInfo(), pOutBuffers, pOutShapes, nArrSize, length,
      bSameOrderAndEws1);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeAvgBpCudaLauncher failed");
}

void mergeAvgBp(LaunchContext* context, NDArray& gradient, std::vector<NDArray*>& outArrs) {
  const std::vector<NDArray*>& out = reinterpret_cast<const std::vector<NDArray*>&>(outArrs);

  NDArray::prepareSpecialUse(out, {&gradient});

  const bool bSameOrderAndEws1 = mergeAllSameDense(gradient.shapeInfo(), outArrs, static_cast<int>(outArrs.size()));

  // mergeavg_bp's gradient can only be as wide as mergeavg's own domain
  // (ALL_FLOATS, merge_avg.cpp's DECLARE_TYPES(mergeavg)): a mean's gradient
  // is never meaningfully integer or bool. Match the CPU selector and the
  // descriptor exactly -- SD_FLOAT_TYPES, not SD_COMMON_TYPES.
  BUILD_SINGLE_SELECTOR(gradient.dataType(), mergeAvgBp_, (context, gradient, outArrs, bSameOrderAndEws1),
                        SD_FLOAT_TYPES);

  NDArray::registerSpecialUse(out, {&gradient});
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void mergeAddCudaLauncher(void** inArrs, void** inShapes, const int numArrays, void* voutput,
                                           const LongType* outputShape, LongType length, bool allDense,
                                           bool sameShape) {
  auto output = reinterpret_cast<T*>(voutput);

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int rankOutput;
  __shared__ LongType shOutShape[SD_MAX_RANK];
  __shared__ LongType shOutStride[SD_MAX_RANK];
  __shared__ void* shInArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shInArrs[i] = inArrs[i];
    }
  }
  if (!allDense && threadIdx.x == 0) {
    rankOutput = static_cast<int>(shape::rank(outputShape));
    const LongType* sOut = shape::shapeOf(outputShape);
    const LongType* stOut = shape::stride(outputShape);
    for (int d = 0; d < rankOutput; ++d) {
      shOutShape[d] = sOut[d];
      shOutStride[d] = stOut[d];
    }
  }
  __syncthreads();

  void* const* arrPtrs = useShPtrs ? shInArrs : inArrs;

  // An integer sum runs in AggregateType<T>'s wrapping arithmetic (a signed sum may overflow) and narrows once; float
  // types keep their T-typed steps (widening would round once instead of per step) and bool keeps its logical-OR +=.
  using Acc = std::conditional_t<std::is_integral<T>::value && !std::is_same<T, bool>::value,
                                 sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>, T>;

  if (allDense) {
    for (LongType e = tid; e < length; e += step) {
      Acc sum = static_cast<Acc>(0);
      for (int i = 0; i < numArrays; ++i) {
        sum += static_cast<Acc>(reinterpret_cast<const T*>(arrPtrs[i])[e]);
      }
      output[e] = static_cast<T>(sum);
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType outputOffset = 0;
    LongType rem = e;
    for (int d = rankOutput - 1; d >= 0; --d) {
      const LongType dim = shOutShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      outputOffset += c * shOutStride[d];
    }

    Acc sum = static_cast<Acc>(0);
    for (int i = 0; i < numArrays; ++i) {
      auto x = reinterpret_cast<const T*>(arrPtrs[i]);
      auto xShape = reinterpret_cast<const LongType*>(inShapes[i]);
      const LongType xOffset = sameShape ? mergeOffsetFromCoords(coords, xShape) : mergeComputeOffset(e, xShape);
      sum += static_cast<Acc>(x[xOffset]);
    }

    output[outputOffset] = static_cast<T>(sum);
  }
}

template <typename T>
static void mergeAdd_(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  int nArrSize = static_cast<int>(inArrs.size());
  const bool allDense = mergeAllSameDense(output.shapeInfo(), inArrs, nArrSize);
  const bool sameShape = allDense || mergeAllSameShape(output.shapeInfo(), inArrs, nArrSize);

  std::vector<const void*> inBuffers(nArrSize);
  std::vector<const void*> inShapes;
  if (!allDense) inShapes.resize(nArrSize);

  for (int e = 0; e < nArrSize; e++) {
    inBuffers[e] = inArrs[e]->specialBuffer();
    if (!allDense) inShapes[e] = inArrs[e]->specialShapeInfo();
  }

  PointersManager manager(context, "mergeAdd");

  auto pInBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(inBuffers.data(), inBuffers.size() * sizeof(void*)));
  void** pInShapes =
      allDense ? nullptr
               : reinterpret_cast<void**>(manager.replicatePointer(inShapes.data(), inShapes.size() * sizeof(void*)));
  auto length = output.lengthOf();

  dim3 mergeLaunchDims = mergeDims(length);

  mergeAddCudaLauncher<T><<<mergeLaunchDims.y, mergeLaunchDims.x, mergeLaunchDims.z, *context->getCudaStream()>>>(
      pInBuffers, pInShapes, nArrSize, output.specialBuffer(), output.specialShapeInfo(), length, allDense, sameShape);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeAddCudaLauncher failed");
}
BUILD_SINGLE_TEMPLATE( void mergeAdd_,
                      (sd::LaunchContext * context, const std::vector<NDArray*>& inArrs, NDArray& output),
                      SD_COMMON_TYPES);

void mergeAdd(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  NDArray::prepareSpecialUse({&output}, inArrs);

  // BOOL sums are the logical OR (bool +=).
  BUILD_SINGLE_SELECTOR(output.dataType(), mergeAdd_, (context, inArrs, output), SD_COMMON_TYPES);

  NDArray::registerSpecialUse({&output}, inArrs);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static SD_KERNEL void mergeAddBpCudaLauncher(const void* vgradient, const LongType* gradientShape, void** outArrs,
                                             void** outShapes, const int numArrays, LongType length,
                                             bool bSameOrderAndEws1) {
  const auto grad = reinterpret_cast<const T*>(vgradient);
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

  __shared__ int gradRank;
  __shared__ LongType shGradShape[SD_MAX_RANK];
  __shared__ LongType shGradStride[SD_MAX_RANK];
  __shared__ void* shOutArrs[kMergeShmemPtrs];

  const bool useShPtrs = (numArrays <= kMergeShmemPtrs);
  if (useShPtrs) {
    for (int i = threadIdx.x; i < numArrays; i += blockDim.x) {
      shOutArrs[i] = outArrs[i];
    }
  }
  if (!bSameOrderAndEws1 && threadIdx.x == 0) {
    gradRank = static_cast<int>(shape::rank(gradientShape));
    const LongType* gShape = shape::shapeOf(gradientShape);
    const LongType* gStride = shape::stride(gradientShape);
    for (int d = 0; d < gradRank; ++d) {
      shGradShape[d] = gShape[d];
      shGradStride[d] = gStride[d];
    }
  }
  __syncthreads();

  void* const* outPtrs = useShPtrs ? shOutArrs : outArrs;

  if (bSameOrderAndEws1) {
    for (LongType e = tid; e < length; e += step) {
      const T gradVal = grad[e];
      for (int i = 0; i < numArrays; ++i) {
        reinterpret_cast<T*>(outPtrs[i])[e] = gradVal;
      }
    }
    return;
  }

  LongType coords[SD_MAX_RANK];
  for (LongType e = tid; e < length; e += step) {
    LongType gradOffset = 0;
    LongType rem = e;
    for (int d = gradRank - 1; d >= 0; --d) {
      const LongType dim = shGradShape[d];
      const LongType c = rem % dim;
      rem /= dim;
      coords[d] = c;
      gradOffset += c * shGradStride[d];
    }

    const T gradVal = grad[gradOffset];
    for (int i = 0; i < numArrays; ++i) {
      auto output = reinterpret_cast<T*>(outPtrs[i]);
      const LongType zOffset = mergeOffsetFromCoords(coords, reinterpret_cast<const LongType*>(outShapes[i]));
      output[zOffset] = gradVal;
    }
  }
}


template <typename T>
static void mergeAddBp_(LaunchContext* context, NDArray& gradient, std::vector<NDArray*>& outArrs,
                        bool bSameOrderAndEws1, const dim3& dims) {
  int nArrSize = static_cast<int>(outArrs.size());

  std::vector<const void*> outBuffers(nArrSize);
  std::vector<const void*> outShapes;
  if (!bSameOrderAndEws1) outShapes.resize(nArrSize);

  for (int e = 0; e < nArrSize; e++) {
    outBuffers[e] = outArrs[e]->specialBuffer();
    if (!bSameOrderAndEws1) outShapes[e] = outArrs[e]->specialShapeInfo();
  }

  PointersManager manager(context, "mergeAddBp");

  auto pOutBuffers =
      reinterpret_cast<void**>(manager.replicatePointer(outBuffers.data(), outBuffers.size() * sizeof(void*)));
  void** pOutShapes =
      bSameOrderAndEws1
          ? nullptr
          : reinterpret_cast<void**>(manager.replicatePointer(outShapes.data(), outShapes.size() * sizeof(void*)));

  auto length = gradient.lengthOf();

  // Registry key "merge_add_bp": GRID = cap on the blocks (the kernel grid-strides), BLOCK = threads per block,
  // SHARED = dynamic shared bytes.
  mergeAddBpCudaLauncher<T><<<dims.x, dims.y, dims.z, *context->getCudaStream()>>>(
      gradient.specialBuffer(), gradient.specialShapeInfo(), pOutBuffers, pOutShapes, nArrSize, length,
      bSameOrderAndEws1);
  sd::DebugHelper::checkErrorCode(context->getCudaStream(), "mergeAddBpCudaLauncher failed");
}

void mergeAddBp(LaunchContext* context, NDArray& gradient, std::vector<NDArray*>& outArrs) {
  // Geometry validated before the bracket opens.
  const dim3 dims = getGridStrideLaunchDims("merge_add_bp", gradient.lengthOf());
  const std::vector<NDArray*>& out = reinterpret_cast<const std::vector<NDArray*>&>(outArrs);
  NDArray::prepareSpecialUse(out, {&gradient});

  const bool bSameOrderAndEws1 = mergeAllSameDense(gradient.shapeInfo(), outArrs, static_cast<int>(outArrs.size()));

  // mergeadd's own domain, SD_COMMON_TYPES (mergeAdd_ above, and helpers/cpu/merge.cpp's mergeAdd_/mergeAddBp_).
  BUILD_SINGLE_SELECTOR(gradient.dataType(), mergeAddBp_, (context, gradient, outArrs, bSameOrderAndEws1, dims),
                        SD_COMMON_TYPES);

  NDArray::registerSpecialUse(out, {&gradient});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
