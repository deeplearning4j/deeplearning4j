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
// CPU gather_bp helper.
//
// gradOut is laid out [outer..., indices..., inner...] and dInput [outer..., dimSize, inner...].
// Index positions are grouped by the dInput slice they gathered (stable counting sort), then
// every dInput element is owned by one thread, which sums its contributions in increasing
// index position. That is the order a sequential scatter-add uses, so the result is
// deterministic and identical to it, with no atomics and no separate zero-fill pass.
//

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/gather_bp.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

#include <algorithm>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_gather_bp)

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

inline bool gatherBpDenseC_(NDArray* arr) {
  return shape::strideDescendingCAscendingF(arr->shapeInfo()) &&
         (arr->rankOf() <= 1 || arr->ordering() == 'c');
}

template <typename Fn>
void gatherBpRunSpinOrParallel_(LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 32768) {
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
  if (totalBytes <= 524288) {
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

////////////////////////////////////////////////////////////////////////
// Reads every declared integer index dtype (ALL_INTS) once, in logical C order, from the
// (possibly offset/stepped/F-order) indices view: value = static_cast<LongType>(stored value). An
// index outside [0, dimSize) is recorded as -1 (ADR 0128 adjoint: the forward gather zero-fills
// that slice instead of reading dInput, so its gradient contribution is skipped below, never
// clamped onto another slice's gradient). Same semantics as the CUDA INT64 widening
// (helpers/cuda/gather_index_cast.cuh).
template <typename Y>
static void gatherBpReadIndices_(NDArray* indices, const LongType dimSize, std::vector<LongType>& out) {
  const LongType n = static_cast<LongType>(out.size());
  if (n == 0) return;
  const Y* y = indices->bufferAsT<Y>();
  LongType* dst = out.data();
  const size_t totalBytes = static_cast<size_t>(n) * (sizeof(Y) + sizeof(LongType));

  if (gatherBpDenseC_(indices)) {
    gatherBpRunSpinOrParallel_(n, totalBytes, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        const LongType v = static_cast<LongType>(y[i]);
        dst[i] = (v < 0 || v >= dimSize) ? -1 : v;
      }
    });
    return;
  }

  const LongType rank = indices->rankOf();
  const LongType* yShape = shape::shapeOf(indices->shapeInfo());
  const LongType* yStride = shape::stride(indices->shapeInfo());
  gatherBpRunSpinOrParallel_(n, totalBytes, [=](LongType start, LongType stop) {
    LongType yCoords[SD_MAX_RANK];
    for (LongType i = start; i < stop; ++i) {
      LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      const LongType v = static_cast<LongType>(y[yOffset]);
      dst[i] = (v < 0 || v >= dimSize) ? -1 : v;
    }
  });
}

////////////////////////////////////////////////////////////////////////
// gatherIndices: the logical C order of the indices shape; -1 marks a forward index that was out
// of range, whose gradient contribution is skipped (ADR 0128).
template <typename X>
static void gatherBpImpl(NDArray* indices, const std::vector<LongType>& gatherIndices, NDArray* gradOut,
                         NDArray* dInput, LongType axis) {
  const LongType dinLen = dInput->lengthOf();
  if (dinLen == 0) return;
  const LongType inputRank = dInput->rankOf();
  const LongType indicesRank = indices->rankOf();
  const LongType zRank = gradOut->rankOf();  // = inputRank + indicesRank - 1
  const LongType dimSize = dInput->sizeAt(axis);
  const LongType numIndices = static_cast<LongType>(gatherIndices.size());

  // positions[sliceStart[d] .. sliceStart[d + 1]) are the index positions that gathered slice d,
  // in increasing order; out-of-range positions (-1) belong to no slice.
  std::vector<LongType> sliceStart(static_cast<size_t>(dimSize) + 1, 0);
  for (LongType k = 0; k < numIndices; ++k)
    if (gatherIndices[k] >= 0) ++sliceStart[gatherIndices[k] + 1];
  for (LongType d = 0; d < dimSize; ++d) sliceStart[d + 1] += sliceStart[d];
  std::vector<LongType> positions(static_cast<size_t>(sliceStart[dimSize]));
  std::vector<LongType> next(sliceStart.begin(), sliceStart.end() - 1);
  for (LongType k = 0; k < numIndices; ++k)
    if (gatherIndices[k] >= 0) positions[next[gatherIndices[k]]++] = k;

  const X* gradBuf = gradOut->bufferAsT<X>();
  X* dinBuf = dInput->bufferAsT<X>();
  const LongType* xShape = dInput->shapeOf();
  const LongType* starts = sliceStart.data();
  const LongType* order = positions.data();
  const size_t totalBytes = static_cast<size_t>(dinLen + gradOut->lengthOf()) * sizeof(X);

  // Dense C-order fast path: dInput is [outer, dimSize, inner] and gradOut is [outer, numIndices, inner].
  // Each (o, d) output slice sums the contiguous [inner] slices of gradOut in exact increasing index order.
  if (gatherBpDenseC_(dInput) && gatherBpDenseC_(gradOut)) {
    LongType outer = 1;
    for (LongType r = 0; r < axis; ++r) outer *= xShape[r];
    LongType inner = 1;
    for (LongType r = axis + 1; r < inputRank; ++r) inner *= xShape[r];

    const LongType totalSlices = outer * dimSize;
    if (inner == 1) {
      gatherBpRunSpinOrParallel_(totalSlices, totalBytes, [=](LongType start, LongType stop) {
        for (LongType od = start; od < stop; ++od) {
          const LongType o = od / dimSize;
          const LongType d = od % dimSize;
          const X* gradOuter = gradBuf + o * numIndices;
          X sum = static_cast<X>(0);
          const LongType pBegin = starts[d];
          const LongType pEnd = starts[d + 1];
          for (LongType p = pBegin; p < pEnd; ++p) {
            sum += gradOuter[order[p]];
          }
          dinBuf[od] = sum;
        }
      });
    } else {
      gatherBpRunSpinOrParallel_(totalSlices, totalBytes, [=](LongType start, LongType stop) {
        const X zero = static_cast<X>(0);
        for (LongType od = start; od < stop; ++od) {
          const LongType o = od / dimSize;
          const LongType d = od % dimSize;
          X* dst = dinBuf + od * inner;
          std::fill_n(dst, inner, zero);
          const LongType pBegin = starts[d];
          const LongType pEnd = starts[d + 1];
          if (pBegin < pEnd) {
            const X* gradOuter = gradBuf + o * numIndices * inner;
            for (LongType p = pBegin; p < pEnd; ++p) {
              const X* src = gradOuter + order[p] * inner;
              for (LongType k = 0; k < inner; ++k) {
                dst[k] += src[k];
              }
            }
          }
        }
      });
    }
    return;
  }

  const LongType* xStride = dInput->stridesOf();
  const LongType* zStride = gradOut->stridesOf();
  const LongType* yShape = indices->shapeOf();

  gatherBpRunSpinOrParallel_(dinLen, totalBytes, [=](LongType start, LongType stop) {
    LongType xCoords[SD_MAX_RANK] = {};
    LongType yCoords[SD_MAX_RANK] = {};
    LongType zCoords[SD_MAX_RANK] = {};
    for (LongType e = start; e < stop; ++e) {
      LongType xOffset;
      INDEX2COORDS(e, inputRank, xShape, xCoords);
      COORDS2INDEX(inputRank, xStride, xCoords, xOffset);
      // gradOut coordinates outside the indices block are dInput's, minus the gathered axis
      for (LongType r = 0; r < axis; ++r) zCoords[r] = xCoords[r];
      for (LongType r = axis + 1; r < inputRank; ++r) zCoords[r + indicesRank - 1] = xCoords[r];
      const LongType slice = xCoords[axis];
      X sum = static_cast<X>(0);
      for (LongType p = starts[slice]; p < starts[slice + 1]; ++p) {
        LongType zOffset;
        INDEX2COORDS(order[p], indicesRank, yShape, yCoords);
        for (LongType r = 0; r < indicesRank; ++r) zCoords[axis + r] = yCoords[r];
        COORDS2INDEX(zRank, zStride, zCoords, zOffset);
        sum += gradBuf[zOffset];
      }
      dinBuf[xOffset] = sum;
    }
  });
}

////////////////////////////////////////////////////////////////////////
void gatherBp(LaunchContext* context, NDArray* indices,
              NDArray* gradOut, NDArray* dInput, LongType axis) {
  // gatherBpImpl writes every dInput element (zero where no index gathered it), so dInput needs
  // no zero-fill; indices and gradOut must be host-current.
  NDArray::preparePrimaryUse({dInput}, {indices, gradOut});

  std::vector<LongType> gatherIndices(static_cast<size_t>(indices->lengthOf()));
  BUILD_SINGLE_SELECTOR(indices->dataType(), gatherBpReadIndices_, (indices, dInput->sizeAt(axis), gatherIndices),
                        SD_INTEGER_TYPES);
  BUILD_SINGLE_SELECTOR(gradOut->dataType(), gatherBpImpl, (indices, gatherIndices, gradOut, dInput, axis),
                        SD_COMMON_TYPES);

  NDArray::registerPrimaryUse({dInput}, {indices, gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_gather_bp)
