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
#include <helpers/Loops.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_scatter_update)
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

inline bool scatterUpdDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void scatterUpdRunSpinOrParallel_(LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

}  // namespace

template <typename T>
static void scatterSimpleCopy(NDArray& input, NDArray& updates, NDArray& indices,
                              const std::vector<LongType>& tadDimensions) {
  if (tadDimensions.empty()) {
    THROW_EXCEPTION("helpers::scatterSimple: TAD dimensions must not be empty for copy operation");
  }

  auto tadPack =
      ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), const_cast<LongType*>(tadDimensions.data()),
                                                        tadDimensions.size());
  auto* tadShapeInfo = tadPack->primaryShapeInfo();
  auto* tadOffsets = tadPack->primaryOffsets();
  const auto numTads = tadPack->numberOfTads();
  const auto tadLen = shape::length(tadShapeInfo);
  const auto tadRank = shape::rank(tadShapeInfo);
  const auto* tadShape = shape::shapeOf(tadShapeInfo);
  const auto* tadStride = shape::stride(tadShapeInfo);

  if (indices.lengthOf() != updates.lengthOf()) {
    THROW_EXCEPTION("helpers::scatterSimple: indices and updates must have the same length");
  }
  if (indices.lengthOf() != numTads) {
    THROW_EXCEPTION("helpers::scatterSimple: number of indices/updates must match number of TADs");
  }
  if (numTads == 0) return;

  // Validate indices upfront outside any parallel region (exceptions from worker threads terminate).
  std::vector<sd::LongType> localIndices(static_cast<size_t>(numTads));
  const bool idxDense = scatterUpdDenseC_(indices.shapeInfo());
  if (idxDense && indices.dataType() == DataType::INT64) {
    const auto* ib = indices.bufferAsT<sd::LongType>();
    for (sd::LongType t = 0; t < numTads; ++t) localIndices[t] = ib[t];
  } else if (idxDense && indices.dataType() == DataType::INT32) {
    const auto* ib = indices.bufferAsT<int>();
    for (sd::LongType t = 0; t < numTads; ++t) localIndices[t] = static_cast<sd::LongType>(ib[t]);
  } else {
    for (sd::LongType t = 0; t < numTads; ++t) localIndices[t] = indices.t<sd::LongType>(t);
  }
  for (sd::LongType t = 0; t < numTads; ++t) {
    if (localIndices[t] < 0 || localIndices[t] >= tadLen) {
      THROW_EXCEPTION("helpers::scatterSimple: local index is out of bounds for TAD length");
    }
  }

  auto* inputBuffer = input.bufferAsT<T>();
  const bool updDenseSameType = scatterUpdDenseC_(updates.shapeInfo()) && updates.dataType() == input.dataType();
  const T* updBuf = updDenseSameType ? updates.bufferAsT<T>() : nullptr;
  const bool tadDenseC = scatterUpdDenseC_(tadShapeInfo);
  const sd::LongType* idxPtr = localIndices.data();
  const size_t totalBytes = static_cast<size_t>(numTads) * (sizeof(T) * 2 + sizeof(sd::LongType));

  if (tadDenseC && updDenseSameType) {
    scatterUpdRunSpinOrParallel_(numTads, totalBytes, [=](LongType start, LongType stop) {
      for (LongType t = start; t < stop; ++t) {
        inputBuffer[tadOffsets[t] + idxPtr[t]] = updBuf[t];
      }
    });
    return;
  }

  scatterUpdRunSpinOrParallel_(numTads, totalBytes, [&](LongType start, LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (LongType t = start; t < stop; ++t) {
      const sd::LongType localIndex = idxPtr[t];
      sd::LongType localOffset = localIndex;
      if (!tadDenseC) {
        INDEX2COORDS(localIndex, tadRank, tadShape, coords);
        COORDS2INDEX(tadRank, tadStride, coords, localOffset);
      }
      inputBuffer[tadOffsets[t] + localOffset] = updDenseSameType ? updBuf[t] : updates.e<T>(t);
    }
  });
}

//////////////////////////////////////////////////////////////////////////
// Applies the grouped entries: item (g, k) owns element k (C order over the
// TAD's own shape) of group g's target TAD and applies the group's rows to it
// in ascending entry order with the CUDA kernel's per-element expressions, so
// every z element has one writer and the result is deterministic.
template <typename T>
static void scatterUpdateTads(NDArray& input, NDArray& updates, const LongType opCode, TadPack& packX,
                              TadPack& packY, const LongType* indices, const std::vector<LongType>& order,
                              const std::vector<LongType>& groupStarts) {
  auto* x = input.bufferAsT<T>();
  const auto* y = updates.bufferAsT<T>();
  const LongType* xTadShapeInfo = packX.primaryShapeInfo();
  const LongType* yTadShapeInfo = packY.primaryShapeInfo();
  const LongType* xTadOffsets = packX.primaryOffsets();
  const LongType* yTadOffsets = packY.primaryOffsets();
  const LongType tadLength = shape::length(xTadShapeInfo);
  const LongType numGroups = static_cast<LongType>(groupStarts.size()) - 1;
  if (numGroups <= 0 || tadLength <= 0) return;

  const LongType* orderPtr = order.data();
  const LongType* grpPtr = groupStarts.data();
  const size_t totalBytes = static_cast<size_t>(order.size()) * static_cast<size_t>(tadLength) * sizeof(T) * 2;

  // Dense C-order TAD fast path: contiguous SIMD-friendly vector loops over each target TAD with
  // hoisted opCode switch (and direct memcpy of the final row for opCode == 6 Copy).
  if (scatterUpdDenseC_(xTadShapeInfo) && scatterUpdDenseC_(yTadShapeInfo)) {
    scatterUpdRunSpinOrParallel_(numGroups, totalBytes, [=](LongType start, LongType stop) {
      for (LongType g = start; g < stop; ++g) {
        const LongType pBegin = grpPtr[g];
        const LongType pEnd = grpPtr[g + 1];
        T* dst = x + xTadOffsets[indices[orderPtr[pBegin]]];
        if (opCode == 6) {
          const T* src = y + yTadOffsets[orderPtr[pEnd - 1]];
          std::memcpy(dst, src, static_cast<size_t>(tadLength) * sizeof(T));
          continue;
        }
        for (LongType p = pBegin; p < pEnd; ++p) {
          const T* src = y + yTadOffsets[orderPtr[p]];
          switch (opCode) {
            case 0:
              for (LongType k = 0; k < tadLength; ++k) dst[k] += src[k];
              break;
            case 1:
              for (LongType k = 0; k < tadLength; ++k) dst[k] -= src[k];
              break;
            case 2:
              for (LongType k = 0; k < tadLength; ++k) dst[k] *= src[k];
              break;
            case 3:
              for (LongType k = 0; k < tadLength; ++k) dst[k] = sd::math::sd_quotient<T>(dst[k], src[k]);
              break;
            case 4:
              for (LongType k = 0; k < tadLength; ++k) dst[k] = src[k] - dst[k];
              break;
            case 5:
              for (LongType k = 0; k < tadLength; ++k) dst[k] = sd::math::sd_quotient<T>(src[k], dst[k]);
              break;
            default:
              break;
          }
        }
      }
    });
    return;
  }

  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType yRank = shape::rank(yTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* yShape = shape::shapeOf(yTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType* yStride = shape::stride(yTadShapeInfo);

  scatterUpdRunSpinOrParallel_(numGroups * tadLength, totalBytes, [=](LongType start, LongType stop) {
    LongType xCoords[SD_MAX_RANK];
    LongType yCoords[SD_MAX_RANK];
    for (LongType item = start; item < stop; ++item) {
      const LongType g = item / tadLength;
      const LongType linearIndex = item % tadLength;
      LongType xOffset;
      LongType yOffset;
      INDEX2COORDS(linearIndex, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(linearIndex, yRank, yShape, yCoords);
      COORDS2INDEX(yRank, yStride, yCoords, yOffset);
      T* target = x + xTadOffsets[indices[orderPtr[grpPtr[g]]]] + xOffset;
      for (LongType p = grpPtr[g]; p < grpPtr[g + 1]; ++p) {
        const T value = y[yTadOffsets[orderPtr[p]] + yOffset];
        switch (opCode) {
          case 0: *target += value; break;
          case 1: *target -= value; break;
          case 2: *target *= value; break;
          // sd_quotient: integer x / 0 = 0 and MIN / -1 = MIN, where C's / traps (SIGFPE).
          case 3: *target = sd::math::sd_quotient<T>(*target, value); break;
          case 4: *target = value - *target; break;
          case 5: *target = sd::math::sd_quotient<T>(value, *target); break;
          case 6: *target = value; break;
          default: break;
        }
      }
    }
  });
}

//////////////////////////////////////////////////////////////////////////
// IArgs: opCode, numOfDims, dims..., numOfInd, indices... -- the CUDA helper's
// contract (helpers/cuda/scatter_update.cu): the sub-arrays are each operand's
// ConstantTadHelper TADs over `dims` (no dims or the lone -1 / SD_MAX_INT
// sentinel = the whole array, negative dims counted from the end of THAT
// operand's rank, repeats collapsed, a rank-0 operand = one scalar TAD), TADs
// numbered in C order over the outer dims; entry e pairs operand TAD
// indices[e] with updates TAD e element by element in C order over each TAD's
// own shape. The DECLARED index count is used and validated; an unknown
// opCode or a TAD-length mismatch leaves the seed. Duplicate indices apply
// in ascending index-position order: entries are stably grouped by target,
// (group, element) items run in parallel (disjoint z elements) and each item
// applies its group's rows serially -- CUDA's per-block owner loop.
void scatterUpdate(sd::LaunchContext* context, NDArray& input, NDArray& updates, const std::vector<LongType>* intArgs) {
  const auto numArgs = static_cast<sd::LongType>(intArgs->size());
  if (numArgs < 2) THROW_EXCEPTION("scatterUpdate: IArgs need an op code and a TAD dimension count");
  const sd::LongType opCode = (*intArgs)[0];
  const sd::LongType numOfDims = (*intArgs)[1];
  if (numOfDims < 0 || numOfDims > numArgs - 3) {
    THROW_EXCEPTION("scatterUpdate: IArgs do not hold the declared TAD dimensions and the index count");
  }
  std::vector<sd::LongType> tadDimensions(intArgs->begin() + 2, intArgs->begin() + 2 + numOfDims);
  const sd::LongType numOfInd = (*intArgs)[2 + numOfDims];

  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), &tadDimensions);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(updates.shapeInfo(), &tadDimensions);

  if (numOfInd <= 0) return;
  if (numOfInd > numArgs - 3 - numOfDims) THROW_EXCEPTION("scatterUpdate: IArgs hold fewer indices than declared");
  const sd::LongType* indices = intArgs->data() + 3 + numOfDims;

  // Same host validation as the CUDA helper: every index must name an operand
  // TAD and every index position an updates TAD.
  const sd::LongType inputTads = packX->numberOfTads();
  if (packY->numberOfTads() < numOfInd) THROW_EXCEPTION("scatterUpdate: updates have fewer sub-arrays than indices");
  for (sd::LongType e = 0; e < numOfInd; e++) {
    if (indices[e] < 0 || indices[e] >= inputTads) {
      THROW_EXCEPTION("scatterUpdate: index is outside the operand's sub-array range");
    }
  }

  // CUDA: an unknown opCode skips every entry, and so does a TAD length
  // mismatch (the kernel's arrLenX != arrLenY return).
  if (opCode < 0 || opCode > 6) return;
  if (shape::length(packX->primaryShapeInfo()) != shape::length(packY->primaryShapeInfo())) return;

  // Stable grouping by target: ascending index position within each group.
  std::vector<sd::LongType> order(static_cast<size_t>(numOfInd));
  std::iota(order.begin(), order.end(), static_cast<sd::LongType>(0));
  std::stable_sort(order.begin(), order.end(),
                   [indices](sd::LongType a, sd::LongType b) { return indices[a] < indices[b]; });
  std::vector<sd::LongType> groupStarts;
  for (sd::LongType p = 0; p < numOfInd; p++) {
    if (p == 0 || indices[order[p]] != indices[order[p - 1]]) groupStarts.push_back(p);
  }
  groupStarts.push_back(numOfInd);

  BUILD_SINGLE_SELECTOR(input.dataType(), scatterUpdateTads,
                        (input, updates, opCode, *packX, *packY, indices, order, groupStarts), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
void scatterSimple(sd::LaunchContext* context, const int opId, NDArray& input, NDArray& updates,
                   NDArray& indices, const std::vector<LongType>& dimensions) {
  switch (opId) {
    case 6: {  // copy
      BUILD_SINGLE_SELECTOR(input.dataType(), scatterSimpleCopy, (input, updates, indices, dimensions), SD_COMMON_TYPES);
    } break;

    default:
      THROW_EXCEPTION("helpers::scatterSimple: operation is not implemented for given id !");
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
