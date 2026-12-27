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
#include <memory/cuda/CudaMemoryPool.h>

#include <ops/declarable/helpers/transforms.h>

#include <numeric>
#include <string>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

static bool concatIsDenseCHost(NDArray* arr) {
  const LongType* si = arr->shapeInfo();
  const int r = shape::rank(si);
  if (r == 0) return true;
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename T>
SD_KERNEL static void concatDenseCCuda(const void* const* inBuffers, const LongType* axisEnds,
                                       const int numInputs, void* vz, const LongType zLen,
                                       const LongType totalAxis, const LongType innerSize) {
  T* z = reinterpret_cast<T*>(vz);
  constexpr int kMaxSharedInputs = 128;
  __shared__ const void* shBufs[kMaxSharedInputs];
  __shared__ LongType shEnds[kMaxSharedInputs];
  const bool useShared = (numInputs <= kMaxSharedInputs);
  if (useShared) {
    for (int k = threadIdx.x; k < numInputs; k += blockDim.x) {
      shBufs[k] = inBuffers[k];
      shEnds[k] = axisEnds[k];
    }
    __syncthreads();
  }

  const void* const* bufs = useShared ? shBufs : inBuffers;
  const LongType* ends = useShared ? shEnds : axisEnds;

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const bool useU32 = (zLen <= 0xFFFFFFFFLL);
  const bool unitInner = (innerSize == 1);

  for (LongType i = tid; i < zLen; i += step) {
    LongType outer, ax, inner;
    if (useU32) {
      const uint32_t ui = static_cast<uint32_t>(i);
      const uint32_t uTotalAx = static_cast<uint32_t>(totalAxis);
      if (unitInner) {
        const uint32_t o = ui / uTotalAx;
        outer = static_cast<LongType>(o);
        ax = static_cast<LongType>(ui - o * uTotalAx);
        inner = 0;
      } else {
        const uint32_t uInner = static_cast<uint32_t>(innerSize);
        const uint32_t q = ui / uInner;
        inner = static_cast<LongType>(ui - q * uInner);
        const uint32_t o = q / uTotalAx;
        outer = static_cast<LongType>(o);
        ax = static_cast<LongType>(q - o * uTotalAx);
      }
    } else {
      if (unitInner) {
        outer = i / totalAxis;
        ax = i - outer * totalAxis;
        inner = 0;
      } else {
        const LongType q = i / innerSize;
        inner = i - q * innerSize;
        outer = q / totalAxis;
        ax = q - outer * totalAxis;
      }
    }

    int lo = 0;
    if (numInputs <= 8) {
      while (lo + 1 < numInputs && ax >= ends[lo]) ++lo;
    } else {
      int hi = numInputs - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (ax < ends[mid]) hi = mid;
        else lo = mid + 1;
      }
    }

    const LongType prevEnd = (lo == 0) ? 0 : ends[lo - 1];
    const LongType inAxis = ends[lo] - prevEnd;
    const LongType localAx = ax - prevEnd;
    const T* src = reinterpret_cast<const T*>(bufs[lo]);
    z[i] = src[(outer * inAxis + localAx) * innerSize + inner];
  }
}

template <typename T>
SD_HOST static void concatDenseCCudaLauncher(const int blocksPerGrid, const int threadsPerBlock,
                                             const int sharedMem, const cudaStream_t* stream,
                                             const void* const* inBuffers, const LongType* axisEnds,
                                             const int numInputs, void* vz, const LongType zLen,
                                             const LongType totalAxis, const LongType innerSize) {
  concatDenseCCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      inBuffers, axisEnds, numInputs, vz, zLen, totalAxis, innerSize);
  DebugHelper::checkGlobalErrorCode("concatDenseCCuda failed");
}

///////////////////////////////////////////////////////////////////
///
///

template <typename T>
SD_KERNEL static void concatCuda(void* pVx, void* pxShapeInfo, void* vz, const sd::LongType* zShapeInfo,
                                 const int axis) {
  T* z = reinterpret_cast<T*>(vz);

  __shared__ LongType zLen, totalThreads;
  __shared__ LongType zRank, axisInnerStride;
  __shared__ LongType* zShape;
  __shared__ LongType* zStride;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

    // Cache shape information
    zRank = shape::rank(zShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);
    zStride = shape::stride(zShapeInfo);

    LongType inner = 1;
    for (int d = axis + 1; d < static_cast<int>(zRank); ++d) {
      inner *= zShape[d];
    }
    axisInnerStride = inner;
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType zAxisSize = zShape[axis];

  for (LongType i = tid; i < zLen; i += totalThreads) {
    LongType axisCoord = (zAxisSize > 1) ? ((i / axisInnerStride) % zAxisSize) : static_cast<LongType>(0);

    int inArrIdx = 0;
    LongType* xShapeInfo = reinterpret_cast<sd::LongType**>(pxShapeInfo)[inArrIdx];
    while (axisCoord >= xShapeInfo[axis + 1]) {
      axisCoord -= xShapeInfo[axis + 1];
      xShapeInfo = reinterpret_cast<sd::LongType**>(pxShapeInfo)[++inArrIdx];
    }

    const int xRank = static_cast<int>(shape::rank(xShapeInfo));
    const LongType* xStride = shape::stride(xShapeInfo);

    LongType rem = i;
    LongType zOffset = 0;
    LongType xOffset = 0;
    for (int d = static_cast<int>(zRank) - 1; d >= 0; --d) {
      const LongType dim = zShape[d];
      LongType c = 0;
      if (dim > 1) {
        c = rem % dim;
        rem /= dim;
      }
      zOffset += c * zStride[d];
      if (d < xRank) {
        xOffset += (d == axis ? axisCoord : c) * xStride[d];
      }
    }

    const auto* x = reinterpret_cast<T*>(reinterpret_cast<void**>(pVx)[inArrIdx]);
    z[zOffset] = x[xOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void concatCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, void* pVx, void* pxShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const int axis) {
  concatCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(pVx, pxShapeInfo, vz, zShapeInfo, axis);
  DebugHelper::checkGlobalErrorCode("concat general case failed(...) failed");
}


//////////////////////////////////////////////////////////////////////////
void concat(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int axis) {
  const int numInArrs = inArrs.size();

  // Handle case where there are no input arrays
  if (numInArrs == 0) {
    return;
  }

  // Handle case where output is empty - check both isEmpty() flag AND length
  // Arrays with shape like [0,1] might not have ARRAY_EMPTY flag but still have no data
  if (output.isEmpty() || output.lengthOf() == 0) {
    return;
  }

  // A non-empty output without storage is a lifecycle error, not an empty concat.
  // Returning success here leaves the output unwritten and poisons downstream CUDA
  // work, which then fails far away from the owning operation with error 700.
  if (output.getDataBuffer() == nullptr) {
    THROW_EXCEPTION("helpers::concat: non-empty output has no DataBuffer");
  }

#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  // FP8 is outside SD_COMMON_TYPES, and concatCuda moves elements without reading their values. Every
  // input carries the output's dtype (the concat op casts into it first) and FP8 storage is one byte per
  // element, so the UINT8 instantiation copies every FP8 encoding (NaN, -0, subnormals) bit for bit.
  const DataType outType = output.dataType();
  const bool fp8Storage = outType == FLOAT8 || outType == FLOAT8_E5M2;
  if (fp8Storage) {
    for (auto* input : inArrs) {
      if (input == nullptr || input->isEmpty() || input->dataType() == outType) continue;
      std::string message = "helpers::concat: an FP8 output copies storage and needs its dtype for every input, got " +
                            DataTypeUtils::asString(input->dataType()) + " into " + DataTypeUtils::asString(outType);
      THROW_EXCEPTION(message.c_str());
    }
  }
#endif

  NDArray::prepareSpecialUse({&output}, inArrs);

  const int outRank = output.rankOf();
  bool allDenseC = (outRank > 0 && axis >= 0 && axis < outRank && concatIsDenseCHost(&output));
  bool anyAliasOut = false;
  std::vector<const void*> hDenseBufs;
  std::vector<LongType> hAxisEnds;
  std::vector<size_t> hCopyBytes;
  if (allDenseC) {
    hDenseBufs.reserve(numInArrs);
    hAxisEnds.reserve(numInArrs);
    hCopyBytes.reserve(numInArrs);
    LongType runningAxis = 0;
    const void* outSpec = output.specialBuffer();
    const size_t elemSize = output.sizeOfT();
    for (int i = 0; i < numInArrs; ++i) {
      bool isEffectivelyEmpty =
          inArrs[i]->isEmpty() || inArrs[i]->lengthOf() == 0 || inArrs[i]->getDataBuffer() == nullptr;
      if (isEffectivelyEmpty) continue;
      if (!concatIsDenseCHost(inArrs[i]) || inArrs[i]->rankOf() != outRank || inArrs[i]->sizeAt(axis) <= 0) {
        allDenseC = false;
        break;
      }
      const void* inSpec = inArrs[i]->specialBuffer();
      if (inSpec == outSpec) anyAliasOut = true;
      hDenseBufs.push_back(inSpec);
      runningAxis += inArrs[i]->sizeAt(axis);
      hAxisEnds.push_back(runningAxis);
      hCopyBytes.push_back(static_cast<size_t>(inArrs[i]->lengthOf()) * elemSize);
    }
    if (allDenseC && (hDenseBufs.empty() || runningAxis != output.sizeAt(axis))) {
      allDenseC = false;
    }
  }

  if (allDenseC && axis == 0 && !anyAliasOut) {
    auto* dst = static_cast<int8_t*>(output.specialBuffer());
    size_t byteOff = 0;
    for (size_t k = 0; k < hDenseBufs.size(); ++k) {
      const size_t bytes = hCopyBytes[k];
      const cudaError_t copyStatus = sd::memory::CudaMemoryPool::memcpyAsync(
          dst + byteOff, hDenseBufs[k], bytes, cudaMemcpyDeviceToDevice, *context->getCudaStream());
      if (copyStatus != cudaSuccess)
        THROW_EXCEPTION(("concat cuda: dense axis-0 device copy failed: " +
                         std::string(cudaGetErrorString(copyStatus))).c_str());
      byteOff += bytes;
    }
    NDArray::registerSpecialUse({&output}, inArrs);
    return;
  }

  if (allDenseC) {
    LongType innerSize = 1;
    for (int d = axis + 1; d < outRank; ++d) innerSize *= output.sizeAt(d);
    const LongType totalAxis = output.sizeAt(axis);
    const LongType zLen = output.lengthOf();
    const int numDense = static_cast<int>(hDenseBufs.size());
    const size_t elemSize = output.sizeOfT();

    // Round 141: Vectorized 16B (uint4) / 8B (uint2) / 4B (uint32_t) dense-C concat fast path.
    // Cuts element loop iterations, integer divisions, and global memory transactions by 4x-16x!
    uintptr_t alignMask = reinterpret_cast<uintptr_t>(output.specialBuffer());
    for (const void* ptr : hDenseBufs) {
      alignMask |= reinterpret_cast<uintptr_t>(ptr);
    }
    int vecBytes = 0;
    bool vecScaleAxis = false;
    const LongType innerBytes = innerSize * static_cast<LongType>(elemSize);
    for (const int cand : {16, 8, 4}) {
      if (static_cast<size_t>(cand) <= elemSize && cand != 16) continue;
      if (static_cast<size_t>(cand) < elemSize) continue;
      if ((alignMask & static_cast<uintptr_t>(cand - 1)) != 0u) continue;
      if ((innerBytes % cand) == 0) {
        vecBytes = cand;
        vecScaleAxis = false;
        break;
      }
      if (innerSize == 1) {
        bool allAxisDiv = ((totalAxis * static_cast<LongType>(elemSize)) % cand) == 0;
        if (allAxisDiv) {
          for (LongType endVal : hAxisEnds) {
            if (((endVal * static_cast<LongType>(elemSize)) % cand) != 0) {
              allAxisDiv = false;
              break;
            }
          }
        }
        if (allAxisDiv) {
          vecBytes = cand;
          vecScaleAxis = true;
          break;
        }
      }
    }

    PointersManager manager(context, "helpers::concat_dense_c");
    auto dDenseBufs = static_cast<const void* const*>(
        manager.replicatePointer(hDenseBufs.data(), hDenseBufs.size() * sizeof(const void*)));

    if (vecBytes > 0) {
      const LongType vecZLen = (zLen * static_cast<LongType>(elemSize)) / vecBytes;
      const LongType vecInner = vecScaleAxis ? 1 : (innerBytes / vecBytes);
      const LongType vecTotalAxis = vecScaleAxis ? ((totalAxis * static_cast<LongType>(elemSize)) / vecBytes) : totalAxis;
      std::vector<LongType> hVecEnds;
      const LongType* axisEndsHostPtr = hAxisEnds.data();
      if (vecScaleAxis) {
        hVecEnds.resize(hAxisEnds.size());
        for (size_t k = 0; k < hAxisEnds.size(); ++k) {
          hVecEnds[k] = (hAxisEnds[k] * static_cast<LongType>(elemSize)) / vecBytes;
        }
        axisEndsHostPtr = hVecEnds.data();
      }
      auto dAxisEnds = static_cast<const LongType*>(
          manager.replicatePointer(axisEndsHostPtr, hAxisEnds.size() * sizeof(LongType)));
      dim3 dims = getConcat(vecZLen);
      if (vecZLen > 0 && dims.y > 0) {
        const LongType needed = (vecZLen + static_cast<LongType>(dims.y) - 1) / static_cast<LongType>(dims.y);
        if (needed < static_cast<LongType>(dims.x)) {
          dims.x = static_cast<unsigned int>(needed > 0 ? needed : 1);
        }
      }
      if (vecBytes == 16) {
        concatDenseCCudaLauncher<uint4>(dims.x, dims.y, dims.z, context->getCudaStream(), dDenseBufs, dAxisEnds,
                                        numDense, output.specialBuffer(), vecZLen, vecTotalAxis, vecInner);
      } else if (vecBytes == 8) {
        concatDenseCCudaLauncher<uint2>(dims.x, dims.y, dims.z, context->getCudaStream(), dDenseBufs, dAxisEnds,
                                        numDense, output.specialBuffer(), vecZLen, vecTotalAxis, vecInner);
      } else {
        concatDenseCCudaLauncher<uint32_t>(dims.x, dims.y, dims.z, context->getCudaStream(), dDenseBufs, dAxisEnds,
                                           numDense, output.specialBuffer(), vecZLen, vecTotalAxis, vecInner);
      }
      NDArray::registerSpecialUse({&output}, inArrs);
      return;
    }

    auto dAxisEnds = static_cast<const LongType*>(
        manager.replicatePointer(hAxisEnds.data(), hAxisEnds.size() * sizeof(LongType)));

    dim3 dims = getConcat(zLen);
    if (zLen > 0 && dims.y > 0) {
      const LongType needed = (zLen + static_cast<LongType>(dims.y) - 1) / static_cast<LongType>(dims.y);
      if (needed < static_cast<LongType>(dims.x)) {
        dims.x = static_cast<unsigned int>(needed > 0 ? needed : 1);
      }
    }
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
    if (fp8Storage) {
      concatDenseCCudaLauncher<uint8_t>(dims.x, dims.y, dims.z, context->getCudaStream(), dDenseBufs, dAxisEnds,
                                        numDense, output.specialBuffer(), zLen, totalAxis, innerSize);
    } else
#endif
    {
      BUILD_SINGLE_SELECTOR(output.dataType(), concatDenseCCudaLauncher,
                            (dims.x, dims.y, dims.z, context->getCudaStream(), dDenseBufs, dAxisEnds, numDense,
                             output.specialBuffer(), zLen, totalAxis, innerSize),
                            SD_COMMON_TYPES);
    }
    NDArray::registerSpecialUse({&output}, inArrs);
    return;
  }

  // prepare arrays of pointers on buffers and shapes
  std::vector<const void*> hInBuffers(numInArrs);
  std::vector<const LongType*> hInShapeInfo(numInArrs);
  
  for (int i = 0; i < numInArrs; i++) {
    // Check for empty arrays before accessing specialBuffer to avoid null pointer exception
    // Check both isEmpty() flag AND length AND buffer pointer
    bool isEffectivelyEmpty = inArrs[i]->isEmpty() || inArrs[i]->lengthOf() == 0 || inArrs[i]->getDataBuffer() == nullptr;
    hInBuffers[i] = isEffectivelyEmpty ? nullptr : inArrs[i]->specialBuffer();
    hInShapeInfo[i] = inArrs[i]->specialShapeInfo();
  }

  PointersManager manager(context, "helpers::concat");

  void* dInBuffers = manager.replicatePointer(hInBuffers.data(), hInBuffers.size() * sizeof(void*));
  void* dInShapeInfo = manager.replicatePointer(hInShapeInfo.data(), hInShapeInfo.size() * sizeof(LongType*));

  dim3 dims = getConcat(output.lengthOf());

#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (fp8Storage) {
    concatCudaLauncher<uint8_t>(dims.x, dims.y, dims.z, context->getCudaStream(), dInBuffers, dInShapeInfo,
                                output.specialBuffer(), output.specialShapeInfo(), axis);
  } else
#endif
  {
    BUILD_SINGLE_SELECTOR(inArrs[0]->dataType(), concatCudaLauncher,
                          (dims.x, dims.y, dims.z, context->getCudaStream(), dInBuffers, dInShapeInfo,
                           output.specialBuffer(), output.specialShapeInfo(), axis),
                          SD_COMMON_TYPES);
  }

  // Pointer tables were staged by replicatePointer and are freed stream-ordered at scope
  // exit, so the host vectors may die here without a host sync.
  NDArray::registerSpecialUse({&output}, inArrs);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
