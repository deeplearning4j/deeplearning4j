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
// Created by raver119 on 24/09/18.
//
#include <array/NDArrayList.h>
#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#include <array/ArrayOptions.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_where_np) || NOT_EXCLUDED(OP_select)
#include <ops/declarable/helpers/where.h>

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

inline bool whereDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

static void whereRunSpinOrParallelImpl_(LongType workItems, size_t totalBytes,
                                        void (*fn)(void*, LongType, LongType), void* ctx) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
    fn(ctx, 0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  struct SpinCtx {
    void (*fn)(void*, LongType, LongType);
    void* ctx;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->ctx, st, en);
  };
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(ctx, start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

template <typename Fn>
inline void whereRunSpinOrParallel_(LongType workItems, size_t totalBytes, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  auto thunk = [](void* raw, LongType s, LongType e) { (*static_cast<FnT*>(raw))(s, e); };
  whereRunSpinOrParallelImpl_(workItems, totalBytes, thunk, &fn);
}

template <typename C>
static void copyConditionToMask_(NDArray& condition, uint8_t* dst) {
  const auto* cond = condition.bufferAsT<C>();
  const LongType len = condition.lengthOf();
  const C zero = static_cast<C>(0);
  const LongType* shapeInfo = condition.shapeInfo();
  if (whereDenseC_(shapeInfo)) {
    whereRunSpinOrParallel_(len, static_cast<size_t>(len) * (sizeof(C) + 1), [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) dst[i] = cond[i] != zero ? uint8_t(1) : uint8_t(0);
    });
  } else {
    const LongType rank = shape::rank(shapeInfo);
    const LongType* shp = shape::shapeOf(shapeInfo);
    const LongType* str = shape::stride(shapeInfo);
    whereRunSpinOrParallel_(len, static_cast<size_t>(len) * (sizeof(C) + 1) * 4, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType i = start; i < stop; ++i) {
        LongType off;
        INDEX2COORDS(i, rank, shp, coords);
        COORDS2INDEX(rank, str, coords, off);
        dst[i] = cond[off] != zero ? uint8_t(1) : uint8_t(0);
      }
    });
  }
}

static const uint8_t* resolveConditionMask_(NDArray& condition, std::vector<uint8_t>& storage) {
  if (condition.dataType() == DataType::BOOL && whereDenseC_(condition.shapeInfo())) {
    return reinterpret_cast<const uint8_t*>(condition.bufferAsT<bool>());
  }
  storage.resize(static_cast<size_t>(condition.lengthOf()));
  BUILD_SINGLE_SELECTOR(condition.dataType(), copyConditionToMask_, (condition, storage.data()), SD_COMMON_TYPES);
  return storage.data();
}

}  // namespace

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
// A condition element is true when it is non-zero in its own dtype (NaN included), exactly like
// the CUDA kernels' `cond != (T)0`. `index` is a LOGICAL index (e() maps it through the strides).
// Dispatched over the full SD_COMMON_TYPES list rather than a hardcoded switch, so HALF, BFLOAT16,
// UINT16/32/64 and friends are read in their own type instead of silently falling through to the
// int32_t reinterpretation a partial switch's default case would apply.
template <typename C>
static bool conditionAt(NDArray& condition, LongType index) {
  return condition.e<C>(index) != static_cast<C>(0);
}

static bool evaluateConditionValue(NDArray& condition, LongType index) {
  BUILD_SINGLE_SELECTOR(condition.dataType(), return conditionAt, (condition, index), SD_COMMON_TYPES);
}

// Single input where: row r of the [numTrue, rank] output holds the coordinates of the r-th true
// element in C (row-major) logical order, numpy.nonzero's order and the CUDA prefix-sum order.
// Every operand is read and written through its own shape and strides.
template <typename Z>
static void whereCoordinatesTyped(const uint8_t* cond, NDArray& condition, NDArray& output) {
  auto z = output.bufferAsT<Z>();
  const LongType rank = condition.rankOf();
  const LongType* condShape = shape::shapeOf(condition.shapeInfo());
  const LongType* zStride = shape::stride(output.shapeInfo());
  const LongType rows = output.sizeAt(0);
  const LongType length = condition.lengthOf();
  const LongType zStr0 = zStride[0];
  const LongType zStr1 = zStride[1];
  LongType row = 0;

  LongType coords[SD_MAX_RANK];
  for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
    if (!cond[linearIndex]) continue;
    if (row >= rows) THROW_EXCEPTION("where: the condition has more true elements than the output has rows");
    INDEX2COORDS(linearIndex, rank, condShape, coords);
    Z* zRow = z + row * zStr0;
    if (zStr1 == 1) {
      for (LongType f = 0; f < rank; ++f) zRow[f] = static_cast<Z>(coords[f]);
    } else {
      for (LongType f = 0; f < rank; ++f) zRow[f * zStr1] = static_cast<Z>(coords[f]);
    }
    ++row;
  }
  if (row != rows) THROW_EXCEPTION("where: the condition has fewer true elements than the output has rows");
}

void _where(sd::LaunchContext *context, NDArray &condition, NDArray &output, memory::Workspace *workspace) {
  if (output.isEmpty() || output.lengthOf() == 0) return;
  if (condition.isEmpty() || condition.lengthOf() == 0) return;
  if (output.rankOf() != 2 || output.sizeAt(1) != condition.rankOf())
    THROW_EXCEPTION("where: the single-input output must be [numTrue, conditionRank]");

  NDArray::preparePrimaryUse({&output}, {&condition});
  std::vector<uint8_t> condStorage;
  const uint8_t* condMask = resolveConditionMask_(condition, condStorage);
  BUILD_SINGLE_SELECTOR(output.dataType(), whereCoordinatesTyped, (condMask, condition, output), SD_NUMERIC_TYPES);
  NDArray::registerPrimaryUse({&output}, {&condition});
}

//////////////////////////////////////////////////////////////////////////
// 3-input where: z = condition ? x : y with right-aligned broadcasting of every operand into z
// (the op validates that each one broadcasts into z). x, y and z share one dtype X, the CUDA
// kernel's contract. Each element is located through its own operand's shape and strides, so
// views of any layout are exact.
template <typename X>
static void whereElementWiseTyped(const uint8_t* cond, NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                                  bool selectSlices) {
  const auto xBuf = x.bufferAsT<X>();
  const auto yBuf = y.bufferAsT<X>();
  auto zBuf = output.bufferAsT<X>();

  const LongType* condShapeInfo = condition.shapeInfo();
  const LongType* xShapeInfo = x.shapeInfo();
  const LongType* yShapeInfo = y.shapeInfo();
  const LongType* zShapeInfo = output.shapeInfo();
  const LongType zLen = shape::length(zShapeInfo);
  if (zLen == 0) return;

  const size_t totalBytes = static_cast<size_t>(zLen) * (sizeof(X) * 3 + 1);
  const bool sameShapes = shape::equalsSoft(condShapeInfo, xShapeInfo) && shape::equalsSoft(xShapeInfo, yShapeInfo) &&
                          shape::equalsSoft(xShapeInfo, zShapeInfo);
  const bool xyzDenseC = whereDenseC_(xShapeInfo) && whereDenseC_(yShapeInfo) && whereDenseC_(zShapeInfo);

  // Fast path 1: same-shape dense C-order elementwise select (cond mask is already dense C-order).
  if (!selectSlices && sameShapes && xyzDenseC) {
    whereRunSpinOrParallel_(zLen, totalBytes, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        zBuf[i] = cond[i] ? xBuf[i] : yBuf[i];
      }
    });
    return;
  }

  // Fast path 2: slice-select along axis 0 on dense C-order operands.
  if (selectSlices && xyzDenseC) {
    const LongType zRank = shape::rank(zShapeInfo);
    const LongType numSlices = zRank == 0 ? 1 : shape::sizeAt(zShapeInfo, 0);
    const LongType sliceLen = numSlices > 0 ? (zLen / numSlices) : 0;
    const size_t sliceBytes = static_cast<size_t>(sliceLen) * sizeof(X);
    whereRunSpinOrParallel_(numSlices, totalBytes, [=](LongType start, LongType stop) {
      for (LongType s = start; s < stop; ++s) {
        const X* src = (cond[s] ? xBuf : yBuf) + s * sliceLen;
        std::memcpy(zBuf + s * sliceLen, src, sliceBytes);
      }
    });
    return;
  }

  const LongType condRank = shape::rank(condShapeInfo);
  const LongType xRank = shape::rank(xShapeInfo);
  const LongType yRank = shape::rank(yShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);
  const LongType* condShape = shape::shapeOf(condShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* yShape = shape::shapeOf(yShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType* yStride = shape::stride(yShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);

  // Fast path 3: general dense C-order broadcast select (e.g. Transformer attention masks
  // cond=[1,1,T,T], x=[1,H,T,T], y=[] -> z=[1,H,T,T]). Coalesces contiguous trailing dims and
  // executes pure SIMD inner loops with zero per-element INDEX2COORDS/COORDS2INDEX.
  if (!selectSlices && xyzDenseC && zRank >= 1 && zRank <= SD_MAX_RANK && condRank <= zRank && xRank <= zRank &&
      yRank <= zRank) {
    if (zLen == 1) {
      zBuf[0] = cond[0] ? xBuf[0] : yBuf[0];
      return;
    }
    LongType condDenseStr[SD_MAX_RANK];
    LongType xDenseStr[SD_MAX_RANK];
    LongType yDenseStr[SD_MAX_RANK];
    if (condRank > 0) {
      condDenseStr[condRank - 1] = 1;
      for (LongType k = condRank - 2; k >= 0; --k) condDenseStr[k] = condDenseStr[k + 1] * condShape[k + 1];
    }
    if (xRank > 0) {
      xDenseStr[xRank - 1] = 1;
      for (LongType k = xRank - 2; k >= 0; --k) xDenseStr[k] = xDenseStr[k + 1] * xShape[k + 1];
    }
    if (yRank > 0) {
      yDenseStr[yRank - 1] = 1;
      for (LongType k = yRank - 2; k >= 0; --k) yDenseStr[k] = yDenseStr[k + 1] * yShape[k + 1];
    }

    LongType cEff[SD_MAX_RANK];
    LongType xEff[SD_MAX_RANK];
    LongType yEff[SD_MAX_RANK];
    for (LongType d = 0; d < zRank; ++d) {
      const LongType ci = d - (zRank - condRank);
      const LongType xi = d - (zRank - xRank);
      const LongType yi = d - (zRank - yRank);
      cEff[d] = (ci < 0 || condShape[ci] == 1) ? 0 : condDenseStr[ci];
      xEff[d] = (xi < 0 || xShape[xi] == 1) ? 0 : xDenseStr[xi];
      yEff[d] = (yi < 0 || yShape[yi] == 1) ? 0 : yDenseStr[yi];
    }

    LongType lastDim = zRank - 1;
    while (lastDim > 0 && zShape[lastDim] == 1) --lastDim;

    LongType innerLen = zShape[lastDim];
    const LongType cS = cEff[lastDim];
    const LongType xS = xEff[lastDim];
    const LongType yS = yEff[lastDim];
    LongType splitDim = lastDim - 1;
    while (splitDim >= 0) {
      if (zShape[splitDim] == 1) {
        --splitDim;
        continue;
      }
      const bool cOk = (cS == 0) ? (cEff[splitDim] == 0) : (cEff[splitDim] == innerLen);
      const bool xOk = (xS == 0) ? (xEff[splitDim] == 0) : (xEff[splitDim] == innerLen);
      const bool yOk = (yS == 0) ? (yEff[splitDim] == 0) : (yEff[splitDim] == innerLen);
      if (cOk && xOk && yOk) {
        innerLen *= zShape[splitDim];
        --splitDim;
      } else {
        break;
      }
    }

    LongType oShape[SD_MAX_RANK];
    LongType oCStr[SD_MAX_RANK];
    LongType oXStr[SD_MAX_RANK];
    LongType oYStr[SD_MAX_RANK];
    LongType oCount = 0;
    for (LongType d = 0; d <= splitDim; ++d) {
      if (zShape[d] > 1) {
        oShape[oCount] = zShape[d];
        oCStr[oCount] = cEff[d];
        oXStr[oCount] = xEff[d];
        oYStr[oCount] = yEff[d];
        ++oCount;
      }
    }

    const LongType numRows = zLen / innerLen;
    const LongType chunkLen = (numRows < 16 && innerLen >= 4096) ? 2048 : innerLen;
    const LongType chunksPerRow = (innerLen + chunkLen - 1) / chunkLen;
    const LongType totalTasks = numRows * chunksPerRow;

    whereRunSpinOrParallel_(totalTasks, totalBytes, [=](LongType tStart, LongType tStop) {
      for (LongType t = tStart; t < tStop; ++t) {
        const LongType row = t / chunksPerRow;
        const LongType chunkIdx = t - row * chunksPerRow;
        const LongType j0 = chunkIdx * chunkLen;
        const LongType j1 = std::min<LongType>(innerLen, j0 + chunkLen);
        const LongType len = j1 - j0;

        LongType rem = row;
        LongType cBase = 0;
        LongType xBase = 0;
        LongType yBase = 0;
        for (LongType k = oCount - 1; k >= 0; --k) {
          const LongType dim = oShape[k];
          const LongType coord = rem % dim;
          rem /= dim;
          cBase += coord * oCStr[k];
          xBase += coord * oXStr[k];
          yBase += coord * oYStr[k];
        }

        X* __restrict zRow = zBuf + row * innerLen + j0;
        if (cS == 0) {
          if (cond[cBase]) {
            if (xS != 0) {
              std::memcpy(zRow, xBuf + xBase + j0, static_cast<size_t>(len) * sizeof(X));
            } else {
              std::fill_n(zRow, len, xBuf[xBase]);
            }
          } else {
            if (yS != 0) {
              std::memcpy(zRow, yBuf + yBase + j0, static_cast<size_t>(len) * sizeof(X));
            } else {
              std::fill_n(zRow, len, yBuf[yBase]);
            }
          }
        } else {
          const uint8_t* __restrict cRow = cond + cBase + j0;
          if (xS != 0 && yS == 0) {
            const X* __restrict xRow = xBuf + xBase + j0;
            const X yVal = yBuf[yBase];
            PRAGMA_OMP_SIMD
            for (LongType j = 0; j < len; ++j) zRow[j] = cRow[j] ? xRow[j] : yVal;
          } else if (xS == 0 && yS != 0) {
            const X xVal = xBuf[xBase];
            const X* __restrict yRow = yBuf + yBase + j0;
            PRAGMA_OMP_SIMD
            for (LongType j = 0; j < len; ++j) zRow[j] = cRow[j] ? xVal : yRow[j];
          } else if (xS != 0 && yS != 0) {
            const X* __restrict xRow = xBuf + xBase + j0;
            const X* __restrict yRow = yBuf + yBase + j0;
            PRAGMA_OMP_SIMD
            for (LongType j = 0; j < len; ++j) zRow[j] = cRow[j] ? xRow[j] : yRow[j];
          } else {
            const X xVal = xBuf[xBase];
            const X yVal = yBuf[yBase];
            PRAGMA_OMP_SIMD
            for (LongType j = 0; j < len; ++j) zRow[j] = cRow[j] ? xVal : yVal;
          }
        }
      }
    });
    return;
  }

  whereRunSpinOrParallel_(zLen, totalBytes, [=](LongType start, LongType stop) {
    for (LongType i = start; i < stop; ++i) {
      LongType zCoords[SD_MAX_RANK];
      LongType zOffset, condOffset, xOffset, yOffset;
      INDEX2COORDS(i, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      if (selectSlices) {
        condOffset = zRank == 0 ? 0 : zCoords[0];
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
        COORDS2INDEX(yRank, yStride, zCoords, yOffset);
      } else if (sameShapes) {
        condOffset = i;
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
        COORDS2INDEX(yRank, yStride, zCoords, yOffset);
      } else {
        // Operand dim k is output dim k + (zRank - rank); a size-1 dim always reads coordinate 0.
        condOffset = 0;
        for (LongType k = 0; k < condRank; ++k)
          condOffset = condOffset * condShape[k] + (condShape[k] == 1 ? 0 : zCoords[k + zRank - condRank]);
        LongType xCoords[SD_MAX_RANK];
        LongType yCoords[SD_MAX_RANK];
        for (LongType k = 0; k < xRank; ++k) xCoords[k] = xShape[k] == 1 ? 0 : zCoords[k + zRank - xRank];
        for (LongType k = 0; k < yRank; ++k) yCoords[k] = yShape[k] == 1 ? 0 : zCoords[k + zRank - yRank];
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
      }
      zBuf[zOffset] = cond[condOffset] ? xBuf[xOffset] : yBuf[yOffset];
    }
  });
}

void _whereElementWise(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                        NDArray& output, bool selectSlices) {
  if (output.isEmpty() || output.lengthOf() == 0) return;

  NDArray::preparePrimaryUse({&output}, {&condition, &x, &y});
  std::vector<uint8_t> condStorage;
  const uint8_t* condMask = resolveConditionMask_(condition, condStorage);
  BUILD_SINGLE_SELECTOR(x.dataType(), whereElementWiseTyped,
                        (condMask, condition, x, y, output, selectSlices), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({&output}, {&condition, &x, &y});
}

//////////////////////////////////////////////////////////////////////////
// Helper for TAD-based where - CPU implementation
void _whereTad(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
               NDArray& output, const std::vector<LongType>& axis) {
  // Early return if output is empty
  if (output.isEmpty() || output.lengthOf() == 0) {
    return;
  }

  condition.syncToHost();

  std::vector<LongType> dimsToExclude;
  for (LongType i = 0; i < x.rankOf(); i++) {
    bool found = false;
    for (auto& a : axis) {
      if (a == i) {
        found = true;
        break;
      }
    }
    if (!found) dimsToExclude.push_back(i);
  }

  auto tadsX = x.allTensorsAlongDimension(dimsToExclude);
  auto tadsY = y.allTensorsAlongDimension(dimsToExclude);
  auto tadsZ = output.allTensorsAlongDimension(dimsToExclude);

  for (LongType e = 0; e < tadsX.size(); e++) {
    bool condVal = evaluateConditionValue(condition, e);
    if (condVal) {
      tadsZ.at(e)->assign(tadsX.at(e));
    } else {
      tadsZ.at(e)->assign(tadsY.at(e));
    }
  }
}

#endif  // OP_Where

// Count and coordinate traversal use C-logical indices, not an array's storage order.
template <typename T>
static LongType countTrueTyped(NDArray& condition) {
  const LongType len = condition.lengthOf();
  if (len == 0) return 0;
  const auto buffer = condition.bufferAsT<T>();
  const T zero = static_cast<T>(0);

  if (whereDenseC_(condition.shapeInfo())) {
    if (len <= 8192) {
      LongType matches = 0;
      for (LongType e = 0; e < len; ++e) matches += buffer[e] != zero;
      return matches;
    }
    auto count = PRAGMA_REDUCE_LONG {
      LongType matches = 0;
      for (LongType e = start; e < stop; e += increment) {
        matches += buffer[e] != zero;
      }
      return matches;
    };
    return samediff::Threads::parallel_long(count, LAMBDA_SUML, 0, len);
  }

  const auto rank = condition.rankOf();
  const auto dims = condition.shapeOf();
  const auto strides = condition.stridesOf();
  auto count = PRAGMA_REDUCE_LONG {
    LongType matches = 0;
    for (LongType e = start; e < stop; e += increment) {
      LongType coords[SD_MAX_RANK], offset;
      INDEX2COORDS(e, rank, dims, coords);
      COORDS2INDEX(rank, strides, coords, offset);
      matches += buffer[offset] != zero;
    }
    return matches;
  };
  return samediff::Threads::parallel_long(count, LAMBDA_SUML, 0, len);
}
BUILD_SINGLE_TEMPLATE(LongType countTrueTyped, (NDArray& condition), SD_COMMON_TYPES);

LongType countTrue(LaunchContext* context, NDArray& condition) {
  if (condition.isEmpty()) return 0;
  NDArray::preparePrimaryUse({}, {&condition});
  LongType result = 0;
  BUILD_SINGLE_SELECTOR(condition.dataType(), result = countTrueTyped, (condition), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({}, {&condition});
  return result;
}

#if NOT_EXCLUDED(OP_where_np)
// Output storage is X by the op contract; replacement storage Y is independently dispatched.
template <typename X, typename Y>
static void whereNpSelectTyped(NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                               bool rowMask, bool scalarY) {
  const LongType length = x.lengthOf();
  if (length == 0) return;
  const auto cond = condition.bufferAsT<bool>();
  const auto xb = x.bufferAsT<X>();
  const auto yb = y.isEmpty() ? nullptr : y.bufferAsT<Y>();
  auto zb = output.bufferAsT<X>();

  const bool condDenseC = whereDenseC_(condition.shapeInfo());
  const bool xDenseC = whereDenseC_(x.shapeInfo());
  const bool zDenseC = whereDenseC_(output.shapeInfo());
  const bool yDenseC = y.isEmpty() || scalarY || whereDenseC_(y.shapeInfo());
  const size_t totalBytes = static_cast<size_t>(length) * (sizeof(X) * 2 + sizeof(bool));

  if (condDenseC && xDenseC && zDenseC && yDenseC) {
    if (!rowMask && scalarY) {
      const X yVal = static_cast<X>(yb[0]);
      whereRunSpinOrParallel_(length, totalBytes, [=](LongType start, LongType stop) {
        for (LongType e = start; e < stop; ++e) {
          zb[e] = cond[e] ? yVal : xb[e];
        }
      });
      return;
    }
    if (!rowMask && !scalarY) {
      LongType matches = 0;
      for (LongType e = 0; e < length; ++e) {
        zb[e] = cond[e] ? static_cast<X>(yb[matches++]) : xb[e];
      }
      return;
    }
    if (rowMask) {
      const LongType rows = x.rankOf() == 0 ? 1 : x.sizeAt(0);
      const LongType rowLen = rows > 0 ? (length / rows) : 0;
      whereRunSpinOrParallel_(rows, totalBytes, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
          const LongType base = r * rowLen;
          if (!cond[r]) {
            for (LongType c = 0; c < rowLen; ++c) zb[base + c] = static_cast<X>(yb[base + c]);
          } else {
            std::memcpy(zb + base, xb + base, static_cast<size_t>(rowLen) * sizeof(X));
          }
        }
      });
      return;
    }
  }

  const auto rank = x.rankOf();
  const auto dims = x.shapeOf();
  const auto cs = condition.stridesOf();
  const auto xs = x.stridesOf();
  const auto ys = y.stridesOf();
  const auto zs = output.stridesOf();
  const auto cr = condition.rankOf();
  const auto cd = condition.shapeOf();
  const auto yr = y.rankOf();
  const auto yd = y.shapeOf();
  LongType matches = 0;
  for (LongType e = 0; e < length; ++e) {
    LongType coords[SD_MAX_RANK], co, xo, zo;
    INDEX2COORDS(e, rank, dims, coords);
    COORDS2INDEX(rank, xs, coords, xo);
    COORDS2INDEX(rank, zs, coords, zo);
    if (rowMask) {
      LongType cc[SD_MAX_RANK];
      const LongType row = coords[0];
      INDEX2COORDS(row, cr, cd, cc);
      COORDS2INDEX(cr, cs, cc, co);
    } else {
      COORDS2INDEX(rank, cs, coords, co);
    }
    const bool useY = rowMask ? !cond[co] : cond[co];
    if (useY) {
      LongType yo = 0;
      if (rowMask) {
        COORDS2INDEX(rank, ys, coords, yo);
      } else if (!scalarY) {
        LongType yc[SD_MAX_RANK];
        const LongType replacement = matches++;
        INDEX2COORDS(replacement, yr, yd, yc);
        COORDS2INDEX(yr, ys, yc, yo);
      }
      zb[zo] = static_cast<X>(yb[yo]);
    } else {
      zb[zo] = xb[xo];
    }
  }
}
template <typename X, typename Y>
static void whereCastYStatic_(NDArray& src, void* dstRaw) {
  const auto* yb = src.bufferAsT<Y>();
  auto* dst = static_cast<X*>(dstRaw);
  const LongType len = src.lengthOf();
  if (whereDenseC_(src.shapeInfo())) {
    for (LongType i = 0; i < len; ++i) dst[i] = static_cast<X>(yb[i]);
  } else {
    const LongType rank = src.rankOf();
    const LongType* shp = src.shapeOf();
    const LongType* str = src.stridesOf();
    LongType coords[SD_MAX_RANK];
    for (LongType i = 0; i < len; ++i) {
      LongType off;
      INDEX2COORDS(i, rank, shp, coords);
      COORDS2INDEX(rank, str, coords, off);
      dst[i] = static_cast<X>(yb[off]);
    }
  }
}

template <typename X>
static void whereNpSelectSameType_(NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                                   bool rowMask, bool scalarY) {
  whereNpSelectTyped<X, X>(condition, x, y, output, rowMask, scalarY);
}

static void whereNpSelect(NDArray& condition, NDArray& x, NDArray& y, NDArray& output, bool rowMask) {
  if (output.isEmpty()) return;
  NDArray::preparePrimaryUse({&output}, {&condition, &x, &y});
  const bool scalarY = y.isScalar();
  if (y.isEmpty() || y.dataType() == x.dataType()) {
    BUILD_SINGLE_SELECTOR(x.dataType(), whereNpSelectSameType_,
                          (condition, x, y, output, rowMask, scalarY), SD_COMMON_TYPES);
  } else {
    std::vector<LongType> yShape(y.shapeOf(), y.shapeOf() + y.rankOf());
    NDArray typedY('c', yShape, x.dataType(), x.getContext());
    BUILD_DOUBLE_SELECTOR(x.dataType(), y.dataType(), whereCastYStatic_, (y, typedY.buffer()),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);
    BUILD_SINGLE_SELECTOR(x.dataType(), whereNpSelectSameType_,
                          (condition, x, typedY, output, rowMask, scalarY), SD_COMMON_TYPES);
  }
  NDArray::registerPrimaryUse({&output}, {&condition, &x, &y});
}

void _whereNpScalarBroadcast(LaunchContext* context, NDArray& condition, NDArray& x,
                              NDArray& scalarY, NDArray& output) {
  whereNpSelect(condition, x, scalarY, output, false);
}

void _whereNpGather(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
  whereNpSelect(condition, x, y, output, false);
}

void _whereNpRows(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
  whereNpSelect(condition, x, y, output, true);
}

void _whereNpCoordinates(LaunchContext* context, NDArray& condition, const std::vector<NDArray*>& outputs) {
  if (outputs.empty() || outputs[0]->isEmpty()) return;
  NDArray::preparePrimaryUse(outputs, {&condition});
  const auto cond = condition.bufferAsT<bool>();
  std::vector<LongType*> buffers;
  for (auto output : outputs) buffers.push_back(output->bufferAsT<LongType>());
  const auto rank = condition.rankOf();
  const auto dims = condition.shapeOf();
  const auto strides = condition.stridesOf();
  std::vector<LongType> outputStrides;
  for (auto output : outputs) outputStrides.push_back(output->stridesOf()[0]);
  const LongType condLen = condition.lengthOf();
  LongType match = 0;
  if (whereDenseC_(condition.shapeInfo())) {
    LongType coords[SD_MAX_RANK];
    for (LongType e = 0; e < condLen; ++e) {
      if (!cond[e]) continue;
      INDEX2COORDS(e, rank, dims, coords);
      for (LongType axis = 0; axis < rank; ++axis)
        buffers[axis][match * outputStrides[axis]] = coords[axis];
      ++match;
    }
  } else {
    for (LongType e = 0; e < condLen; ++e) {
      LongType coords[SD_MAX_RANK], offset;
      INDEX2COORDS(e, rank, dims, coords);
      COORDS2INDEX(rank, strides, coords, offset);
      if (!cond[offset]) continue;
      for (LongType axis = 0; axis < rank; ++axis)
        buffers[axis][match * outputStrides[axis]] = coords[axis];
      ++match;
    }
  }
  NDArray::registerPrimaryUse(outputs, {&condition});
}
#endif  // OP_where_np

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
