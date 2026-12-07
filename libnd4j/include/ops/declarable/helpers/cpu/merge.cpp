/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
// @author Oleh Semeniv (oleg.semeniv@gmail.com)
//
#include <helpers/Loops.h>
#include <math/WrappingArithmetic.h>
#include <math/templatemath.h>
#include <array/DataTypeUtils.h>
#include <ops/declarable/helpers/merge_exact_order.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/op_types.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_merge)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

inline bool mergeAllSameDense_(const sd::LongType* refShapeInfo, const std::vector<NDArray*>& arrs,
                               sd::LongType count) {
  if (!shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(refShapeInfo))) return false;
  for (sd::LongType i = 0; i < count; ++i) {
    if (!shape::haveSameShapeAndStrides(refShapeInfo, arrs[i]->shapeInfo())) return false;
  }
  return true;
}

template <typename Fn>
void mergeRunSpinOrParallel_(sd::LongType length, size_t totalBytes, Fn&& fn) {
  if (length <= 0) return;
  if (length <= 4096 || totalBytes <= 65536) {
    fn(0, length);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {length, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, length, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {length, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, length, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, length, 1, std::min<sd::LongType>(length, physMax));
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void mergeMaxIndex_(const std::vector<NDArray*>& inArrs, NDArray& output) {
  const sd::LongType numArgs = inArrs.size();
  const sd::LongType length = output.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  auto outputShape = output.shapeInfo();
  std::vector<const X*> vBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) vBuffers[i] = inArrs[i]->bufferAsT<X>();
  Z* outBuffer = output.bufferAsT<Z>();
  const size_t totalBytes = static_cast<size_t>(length) * (static_cast<size_t>(numArgs) * sizeof(X) + sizeof(Z));

  if (mergeAllSameDense_(outputShape, inArrs, numArgs)) {
    const X* const* bufs = vBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        X max = bufs[0][e];
        Z idx = static_cast<Z>(0);
        for (sd::LongType i = 1; i < numArgs; ++i) {
          const X v = bufs[i][e];
          if (sd::math::sd_mergeMaxWins<X>(v, max)) {
            max = v;
            idx = static_cast<Z>(i);
          }
        }
        outBuffer[e] = idx;
      }
    });
    return;
  }

  const int rank = output.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(outputShape, inArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(inArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(inArrs[i]->shapeInfo());
  }

  sd::LongType *outputShapeOf = shape::shapeOf(outputShape);
  sd::LongType *outputStride = shape::stride(outputShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, rank, outputShapeOf, coords);
      sd::LongType outOffset;
      COORDS2INDEX(rank, outputStride, coords, outOffset);

      sd::LongType firstOffset = outOffset;
      if (!vbSameShapeAndStrides[0]) {
        COORDS2INDEX(vRanks[0], vStridePtrs[0], coords, firstOffset);
      }
      X max = vBuffers[0][firstOffset];
      Z idx = static_cast<Z>(0);
      for (sd::LongType i = 1; i < numArgs; i++) {
        sd::LongType xOffset;
        if (vbSameShapeAndStrides[i]) {
          xOffset = outOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, xOffset);
        }
        const X v = vBuffers[i][xOffset];
        if (sd::math::sd_mergeMaxWins<X>(v, max)) {
          max = v;
          idx = static_cast<Z>(i);
        }
      }
      outBuffer[outOffset] = idx;
    }
  });
}

//////////////////////////////////////////////////////////////////////////
// The fold of mergeMaxIndex_ for inputs of different storage types (or one storage the typed fold has no instantiation
// for). Each input is read in its own type and compared through the exact cross-type order
// (helpers/merge_exact_order.h), so no input is reinterpreted at another input's width and no value is rounded.
template <typename Z>
static void mergeMaxIndexExact_(const std::vector<NDArray*>& inArrs, NDArray& output) {
  const sd::LongType numArgs = inArrs.size();
  const sd::LongType length = output.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  auto outputShape = output.shapeInfo();
  std::vector<const void*> vBuffers(numArgs);
  std::vector<sd::DataType> vTypes(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vBuffers[i] = inArrs[i]->buffer();
    vTypes[i] = inArrs[i]->dataType();
  }
  Z* outBuffer = output.bufferAsT<Z>();
  const size_t totalBytes = static_cast<size_t>(length) * (static_cast<size_t>(numArgs) * 4 + sizeof(Z));

  if (mergeAllSameDense_(outputShape, inArrs, numArgs)) {
    const void* const* bufs = vBuffers.data();
    const sd::DataType* types = vTypes.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        MergeExactKey max = mergeExactKeyAt(bufs[0], e, types[0]);
        Z idx = static_cast<Z>(0);
        for (sd::LongType i = 1; i < numArgs; ++i) {
          const MergeExactKey v = mergeExactKeyAt(bufs[i], e, types[i]);
          if (mergeExactWins(v, max)) {
            max = v;
            idx = static_cast<Z>(i);
          }
        }
        outBuffer[e] = idx;
      }
    });
    return;
  }

  const int rank = output.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(outputShape, inArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(inArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(inArrs[i]->shapeInfo());
  }

  sd::LongType *outputShapeOf = shape::shapeOf(outputShape);
  sd::LongType *outputStride = shape::stride(outputShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, rank, outputShapeOf, coords);
      sd::LongType outOffset;
      COORDS2INDEX(rank, outputStride, coords, outOffset);

      sd::LongType firstOffset = outOffset;
      if (!vbSameShapeAndStrides[0]) {
        COORDS2INDEX(vRanks[0], vStridePtrs[0], coords, firstOffset);
      }
      MergeExactKey max = mergeExactKeyAt(vBuffers[0], firstOffset, vTypes[0]);
      Z idx = static_cast<Z>(0);
      for (sd::LongType i = 1; i < numArgs; i++) {
        sd::LongType xOffset;
        if (vbSameShapeAndStrides[i]) {
          xOffset = outOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, xOffset);
        }
        const MergeExactKey v = mergeExactKeyAt(vBuffers[i], xOffset, vTypes[i]);
        if (mergeExactWins(v, max)) {
          max = v;
          idx = static_cast<Z>(i);
        }
      }
      outBuffer[outOffset] = idx;
    }
  });
}

// The typed fold runs when every input shares one storage its SD_NUMERIC_TYPES instantiation covers (BOOL and FP8
// are outside it). Every other call -- mixed storages, or a shared BOOL/FP8 storage (mergemax_bp's routing pass
// admits BOOL) -- takes the exact fold: reading every input as input 0's type would read a narrower input past its
// end and a wider one as garbage.
static bool mergeMaxIndexOneTypedStorage(const std::vector<NDArray*>& inArrs) {
  const sd::DataType first = inArrs[0]->dataType();
  if (first == sd::DataType::BOOL || first == sd::DataType::FLOAT8 || first == sd::DataType::FLOAT8_E5M2) return false;
  for (NDArray* array : inArrs)
    if (array->dataType() != first) return false;
  return true;
}

void mergeMaxIndex(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  if (mergeMaxIndexOneTypedStorage(inArrs)) {
    BUILD_DOUBLE_SELECTOR(inArrs[0]->dataType(), output.dataType(), mergeMaxIndex_, (inArrs, output), SD_NUMERIC_TYPES,
                          SD_INDEXING_TYPES);
    return;
  }
  for (NDArray* array : inArrs) {
    if (!isMergeExactType(array->dataType())) {
      const std::string message = "mergemaxindex: input type " + DataTypeUtils::asString(array->dataType()) +
                                  " has no exact order against the other inputs";
      THROW_EXCEPTION(message.c_str());
    }
  }
  BUILD_SINGLE_SELECTOR(output.dataType(), mergeMaxIndexExact_, (inArrs, output), SD_INDEXING_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mergeMax_(const std::vector<NDArray*>& inArrs, NDArray& output) {
  const sd::LongType numArgs = inArrs.size();
  const sd::LongType length = output.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  auto outputShape = output.shapeInfo();
  std::vector<const T*> vBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) vBuffers[i] = inArrs[i]->bufferAsT<T>();
  T* outBuffer = output.bufferAsT<T>();
  const size_t totalBytes = static_cast<size_t>(length) * static_cast<size_t>(numArgs + 1) * sizeof(T);

  if (mergeAllSameDense_(outputShape, inArrs, numArgs)) {
    const T* const* bufs = vBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        T max = bufs[0][e];
        for (sd::LongType i = 1; i < numArgs; ++i) {
          const T v = bufs[i][e];
          if (sd::math::sd_mergeMaxWins<T>(v, max)) max = v;
        }
        outBuffer[e] = max;
      }
    });
    return;
  }

  const int rank = output.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(outputShape, inArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(inArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(inArrs[i]->shapeInfo());
  }

  sd::LongType *outputShapeOf = shape::shapeOf(outputShape);
  sd::LongType *outputStride = shape::stride(outputShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, rank, outputShapeOf, coords);

      sd::LongType outOffset;
      COORDS2INDEX(rank, outputStride, coords, outOffset);

      sd::LongType firstOffset = outOffset;
      if (!vbSameShapeAndStrides[0]) {
        COORDS2INDEX(vRanks[0], vStridePtrs[0], coords, firstOffset);
      }
      T max = vBuffers[0][firstOffset];
      for (sd::LongType i = 1; i < numArgs; i++) {
        sd::LongType xOffset;
        if (vbSameShapeAndStrides[i]) {
          xOffset = outOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, xOffset);
        }
        T v = vBuffers[i][xOffset];
        if (sd::math::sd_mergeMaxWins<T>(v, max)) max = v;
      }
      outBuffer[outOffset] = max;
    }
  });
}

void mergeMax(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  BUILD_SINGLE_SELECTOR(output.dataType(), mergeMax_, (inArrs, output), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mergeMaxBp_(const std::vector<NDArray*>& inArrs, std::vector<NDArray*>& outArrs) {
  // outArrs.size() == inArrs.size() - 1
  const sd::LongType numArgs = outArrs.size();
  if (numArgs <= 0) return;
  // last array is gradient
  const auto gradient = inArrs[numArgs]->bufferAsT<T>();
  const auto length = inArrs[numArgs]->lengthOf();
  if (length <= 0) return;

  auto gradShape = inArrs[numArgs]->shapeInfo();
  std::vector<const T*> vInBuffers(numArgs);
  std::vector<T*> vOutBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) {
    vInBuffers[i] = inArrs[i]->bufferAsT<T>();
    vOutBuffers[i] = outArrs[i]->bufferAsT<T>();
  }
  const size_t totalBytes = static_cast<size_t>(length) * static_cast<size_t>(numArgs * 2 + 1) * sizeof(T);

  if (mergeAllSameDense_(gradShape, inArrs, numArgs) && mergeAllSameDense_(gradShape, outArrs, numArgs)) {
    const T* const* inBufs = vInBuffers.data();
    T* const* outBufs = vOutBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        T max = inBufs[0][e];
        sd::LongType nMaxIndex = 0;
        for (sd::LongType i = 1; i < numArgs; ++i) {
          const T v = inBufs[i][e];
          if (sd::math::sd_mergeMaxWins<T>(v, max)) {
            max = v;
            nMaxIndex = i;
          }
        }
        outBufs[nMaxIndex][e] = gradient[e];
      }
    });
    return;
  }

  std::vector<bool> vbSameShaepeAndStrides(numArgs);
  std::vector<bool> vbOutSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  std::vector<sd::LongType*> outStridePtrs(numArgs);
  std::vector<sd::LongType> outRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShaepeAndStrides[i] = shape::haveSameShapeAndStrides(gradShape, inArrs[i]->shapeInfo());
    vbOutSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(gradShape, outArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(inArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(inArrs[i]->shapeInfo());
    outStridePtrs[i] = shape::stride(outArrs[i]->shapeInfo());
    outRanks[i] = shape::rank(outArrs[i]->shapeInfo());
  }

  sd::LongType gradRank = shape::rank(gradShape);
  sd::LongType *gradShapeOf = shape::shapeOf(gradShape);
  sd::LongType *gradStride = shape::stride(gradShape);
  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, gradRank, gradShapeOf, coords);

      sd::LongType gradOffset;
      COORDS2INDEX(gradRank, gradStride, coords, gradOffset);

      sd::LongType firstOffset = gradOffset;
      if (!vbSameShaepeAndStrides[0]) {
        COORDS2INDEX(vRanks[0], vStridePtrs[0], coords, firstOffset);
      }
      T max = vInBuffers[0][firstOffset];
      sd::LongType nMaxIndex = 0;

      for (sd::LongType i = 1; i < numArgs; i++) {
        sd::LongType xOffset;
        if (vbSameShaepeAndStrides[i]) {
          xOffset = gradOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, xOffset);
        }
        const T v = vInBuffers[i][xOffset];
        if (sd::math::sd_mergeMaxWins<T>(v, max)) {
          max = v;
          nMaxIndex = i;
        }
      }

      sd::LongType zOffset;
      if (vbOutSameShapeAndStrides[nMaxIndex]) {
        zOffset = gradOffset;
      } else {
        COORDS2INDEX(outRanks[nMaxIndex], outStridePtrs[nMaxIndex], coords, zOffset);
      }

      vOutBuffers[nMaxIndex][zOffset] = gradient[gradOffset];
    }
  });
}

void mergeMaxBp(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, std::vector<NDArray*>& outArrs) {
  BUILD_SINGLE_SELECTOR(outArrs[0]->dataType(), mergeMaxBp_, (inArrs, outArrs), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mergeAvg_(const std::vector<NDArray*>& inArrs, NDArray& output) {
  // the sum and its division by the number of arrays are in the aggregation type: a reciprocal taken in float scaled a
  // DOUBLE average by a float's worth of error
  using AccT = typename simdOps::AggregateType<T>::type;
  const sd::LongType numArgs = inArrs.size();
  const sd::LongType length = output.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  auto outputShape = output.shapeInfo();
  std::vector<const T*> vBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) vBuffers[i] = inArrs[i]->bufferAsT<T>();
  T* outBuffer = output.bufferAsT<T>();
  const size_t totalBytes = static_cast<size_t>(length) * static_cast<size_t>(numArgs + 1) * sizeof(T);
  const AccT denom = static_cast<AccT>(numArgs);

  if (mergeAllSameDense_(outputShape, inArrs, numArgs)) {
    const T* const* bufs = vBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        AccT sum = static_cast<AccT>(0);
        for (sd::LongType i = 0; i < numArgs; ++i) {
          sum += static_cast<AccT>(bufs[i][e]);
        }
        outBuffer[e] = static_cast<T>(sum / denom);
      }
    });
    return;
  }

  const int rank = output.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(outputShape, inArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(inArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(inArrs[i]->shapeInfo());
  }

  sd::LongType *outputShapeOf = shape::shapeOf(outputShape);
  sd::LongType *outputStride = shape::stride(outputShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, rank, outputShapeOf, coords);
      sd::LongType outOffset;
      COORDS2INDEX(rank, outputStride, coords, outOffset);

      AccT sum = static_cast<AccT>(0);
      for (sd::LongType i = 0; i < numArgs; i++) {
        sd::LongType xOffset;
        if (vbSameShapeAndStrides[i]) {
          xOffset = outOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, xOffset);
        }
        sum += static_cast<AccT>(vBuffers[i][xOffset]);
      }
      outBuffer[outOffset] = static_cast<T>(sum / denom);
    }
  });
}

void mergeAvg(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  // mergeavg is a mean (DECLARE_TYPES(mergeavg) in generic/transforms/merge_avg.cpp
  // restricts input/output to ALL_FLOATS); match the CUDA selector below and the
  // descriptor exactly -- SD_FLOAT_TYPES, not SD_NUMERIC_TYPES.
  BUILD_SINGLE_SELECTOR(output.dataType(), mergeAvg_, (inArrs, output), SD_FLOAT_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mergeAvgBp_(NDArray& gradient, std::vector<NDArray*>& outArrs) {
  const sd::LongType numArgs = outArrs.size();
  const sd::LongType length = gradient.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  auto gradShape = gradient.shapeInfo();
  std::vector<T*> vOutBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) vOutBuffers[i] = outArrs[i]->bufferAsT<T>();
  const T* gradBuffer = gradient.bufferAsT<T>();
  const size_t totalBytes = static_cast<size_t>(length) * static_cast<size_t>(numArgs + 1) * sizeof(T);
  const T denom = static_cast<T>(numArgs);

  if (mergeAllSameDense_(gradShape, outArrs, numArgs)) {
    T* const* outBufs = vOutBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        const T v = gradBuffer[e] / denom;
        for (sd::LongType i = 0; i < numArgs; ++i) outBufs[i][e] = v;
      }
    });
    return;
  }

  const int gradRank = gradient.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(gradShape, outArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(outArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(outArrs[i]->shapeInfo());
  }

  sd::LongType *gradShapeOf = shape::shapeOf(gradShape);
  sd::LongType *gradStride = shape::stride(gradShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, gradRank, gradShapeOf, coords);
      sd::LongType gradOffset;
      COORDS2INDEX(gradRank, gradStride, coords, gradOffset);

      T v = gradBuffer[gradOffset] / denom;

      for (sd::LongType i = 0; i < numArgs; i++) {
        sd::LongType outOffset;
        if (vbSameShapeAndStrides[i]) {
          outOffset = gradOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, outOffset);
        }
        vOutBuffers[i][outOffset] = v;
      }
    }
  });
}

void mergeAvgBp(sd::LaunchContext* context, NDArray& gradient, std::vector<NDArray*>& outArrs) {
  // mergeavg_bp's gradient can only be as wide as mergeavg's own domain
  // (ALL_FLOATS): a mean's gradient is never meaningfully integer or bool.
  // Match the CUDA selector and the descriptor exactly.
  BUILD_SINGLE_SELECTOR(gradient.dataType(), mergeAvgBp_, (gradient, outArrs), SD_FLOAT_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mergeAdd_(const std::vector<NDArray*>& inArrs, NDArray& output) {
  const sd::LongType numArgs = inArrs.size();
  const sd::LongType length = output.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  using Acc = std::conditional_t<std::is_integral<T>::value && !std::is_same<T, bool>::value,
                                 sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>, T>;

  auto outputShape = output.shapeInfo();
  std::vector<const T*> vBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) vBuffers[i] = inArrs[i]->bufferAsT<T>();
  T* outBuffer = output.bufferAsT<T>();
  const size_t totalBytes = static_cast<size_t>(length) * static_cast<size_t>(numArgs + 1) * sizeof(T);

  if (mergeAllSameDense_(outputShape, inArrs, numArgs)) {
    const T* const* bufs = vBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; ++e) {
        Acc sum = static_cast<Acc>(0);
        for (sd::LongType i = 0; i < numArgs; ++i) {
          sum += static_cast<Acc>(bufs[i][e]);
        }
        outBuffer[e] = static_cast<T>(sum);
      }
    });
    return;
  }

  const int rank = output.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(outputShape, inArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(inArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(inArrs[i]->shapeInfo());
  }

  sd::LongType *outputShapeOf = shape::shapeOf(outputShape);
  sd::LongType *outputStride = shape::stride(outputShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, rank, outputShapeOf, coords);
      sd::LongType outOffset;
      COORDS2INDEX(rank, outputStride, coords, outOffset);

      Acc sum = static_cast<Acc>(0);
      for (sd::LongType i = 0; i < numArgs; i++) {
        sd::LongType xOffset;
        if (vbSameShapeAndStrides[i]) {
          xOffset = outOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, xOffset);
        }
        sum += static_cast<Acc>(vBuffers[i][xOffset]);
      }
      outBuffer[outOffset] = static_cast<T>(sum);
    }
  });
}
void mergeAdd(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output) {
  // BOOL sums are the logical OR (bool +=).
  BUILD_SINGLE_SELECTOR(output.dataType(), mergeAdd_, (inArrs, output), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void mergeAddBp_(NDArray& gradient, std::vector<NDArray*>& outArrs) {
  const sd::LongType numArgs = outArrs.size();
  const sd::LongType length = gradient.lengthOf();
  if (length <= 0 || numArgs <= 0) return;

  auto gradShape = gradient.shapeInfo();
  std::vector<T*> vOutBuffers(numArgs);
  for (sd::LongType i = 0; i < numArgs; ++i) vOutBuffers[i] = outArrs[i]->bufferAsT<T>();
  const T* gradBuffer = gradient.bufferAsT<T>();
  const size_t totalBytes = static_cast<size_t>(length) * static_cast<size_t>(numArgs + 1) * sizeof(T);

  if (mergeAllSameDense_(gradShape, outArrs, numArgs)) {
    T* const* outBufs = vOutBuffers.data();
    mergeRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      const size_t chunkBytes = static_cast<size_t>(stop - start) * sizeof(T);
      const T* src = gradBuffer + start;
      for (sd::LongType i = 0; i < numArgs; ++i) {
        if (outBufs[i] != gradBuffer) {
          std::memcpy(outBufs[i] + start, src, chunkBytes);
        }
      }
    });
    return;
  }

  const int gradRank = gradient.rankOf();
  std::vector<bool> vbSameShapeAndStrides(numArgs);
  std::vector<sd::LongType*> vStridePtrs(numArgs);
  std::vector<sd::LongType> vRanks(numArgs);
  for (int i = 0; i < numArgs; ++i) {
    vbSameShapeAndStrides[i] = shape::haveSameShapeAndStrides(gradShape, outArrs[i]->shapeInfo());
    vStridePtrs[i] = shape::stride(outArrs[i]->shapeInfo());
    vRanks[i] = shape::rank(outArrs[i]->shapeInfo());
  }

  sd::LongType *gradShapeOf = shape::shapeOf(gradShape);
  sd::LongType *gradStride = shape::stride(gradShape);

  mergeRunSpinOrParallel_(length, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = start; e < stop; e++) {
      INDEX2COORDS(e, gradRank, gradShapeOf, coords);
      sd::LongType gradOffset;
      COORDS2INDEX(gradRank, gradStride, coords, gradOffset);

      const T v = gradBuffer[gradOffset];
      for (sd::LongType i = 0; i < numArgs; i++) {
        sd::LongType outOffset;
        if (vbSameShapeAndStrides[i]) {
          outOffset = gradOffset;
        } else {
          COORDS2INDEX(vRanks[i], vStridePtrs[i], coords, outOffset);
        }
        vOutBuffers[i][outOffset] = v;
      }
    }
  });
}

void mergeAddBp(sd::LaunchContext* context, NDArray& gradient, std::vector<NDArray*>& outArrs) {
  // mergeadd's own domain, SD_COMMON_TYPES (mergeAdd_ above, and helpers/cuda/merge.cu's mergeAdd_/mergeAddBp_).
  BUILD_SINGLE_SELECTOR(gradient.dataType(), mergeAddBp_, (gradient, outArrs), SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif