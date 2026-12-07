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

#include <execution/Threads.h>
#include <helpers/Loops.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/op_types.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_tile)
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

inline bool tileDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void tileRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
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
  if (totalBytes <= 524288) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
// The gradient of an entry of the tiled array's input is the sum of the entries of gradO it was tiled into: the entries
// at its own coordinates plus a whole number of shapes of gradI in each dimension. Each entry of gradI is summed alone,
// in AggregateType<T>, through the strides of both arrays, so any layout of either is read and written as it is.
template <typename T>
static void tileBP_(NDArray& gradO /*input*/, NDArray& gradI /*output*/, const std::vector<sd::LongType> reps) {
  (void)reps;
  using AccT = typename simdOps::AggregateType<T>::type;

  const sd::LongType gradILen = gradI.lengthOf();
  if (gradILen == 0) return;

  const T* gradOBuff = gradO.bufferAsT<T>();
  T* gradIBuff = gradI.bufferAsT<T>();

  const sd::LongType rank = gradI.rankOf();  // gradO has the same rank
  const sd::LongType* gradIShape = shape::shapeOf(gradI.shapeInfo());
  const sd::LongType* gradIStride = shape::stride(gradI.shapeInfo());
  const sd::LongType* gradOShape = shape::shapeOf(gradO.shapeInfo());
  const sd::LongType* gradOStride = shape::stride(gradO.shapeInfo());

  // how many times gradI's shape is repeated along each dimension of gradO
  sd::LongType repeats[SD_MAX_RANK];
  sd::LongType stepO[SD_MAX_RANK];
  sd::LongType resetO[SD_MAX_RANK];
  sd::LongType numRepeats = 1;
  for (sd::LongType d = 0; d < rank; ++d) {
    repeats[d] = gradOShape[d] / gradIShape[d];
    stepO[d] = gradIShape[d] * gradOStride[d];
    resetO[d] = (repeats[d] - 1) * stepO[d];
    numRepeats *= repeats[d];
  }

  const size_t totalBytes = static_cast<size_t>(gradO.lengthOf() + gradILen) * sizeof(T);
  const bool gradIDenseC = tileDenseC_(gradI.shapeInfo());
  const bool gradODenseC = tileDenseC_(gradO.shapeInfo());

  // Dense C-order fast path when the trailing dimension is not repeated (repeats[rank - 1] == 1):
  // tile columns in L1-resident strips of 128 so each inner strip auto-vectorizes while preserving
  // the exact per-element repeat summation order.
  if (gradIDenseC && gradODenseC && rank >= 1 && repeats[rank - 1] == 1) {
    constexpr sd::LongType kBlk = 128;
    const sd::LongType innerLen = gradIShape[rank - 1];
    const sd::LongType numRows = gradILen / innerLen;
    const sd::LongType blocksPerRow = (innerLen + kBlk - 1) / kBlk;
    const sd::LongType totalTiles = numRows * blocksPerRow;

    tileRunSpinOrParallel_(totalTiles, totalBytes, [&](sd::LongType start, sd::LongType stop) {
      sd::LongType rowCoords[SD_MAX_RANK];
      sd::LongType repeat[SD_MAX_RANK];
      AccT acc[kBlk];
      for (sd::LongType tile = start; tile < stop; ++tile) {
        const sd::LongType row = tile / blocksPerRow;
        const sd::LongType colStart = (tile % blocksPerRow) * kBlk;
        const sd::LongType colLen = std::min<sd::LongType>(kBlk, innerLen - colStart);

        sd::LongType gradOOffset = colStart;
        if (rank > 1) {
          INDEX2COORDS(row, rank - 1, gradIShape, rowCoords);
          sd::LongType rowO = 0;
          COORDS2INDEX(rank - 1, gradOStride, rowCoords, rowO);
          gradOOffset += rowO;
        }

        for (sd::LongType k = 0; k < colLen; ++k) acc[k] = static_cast<AccT>(0);
        for (sd::LongType d = 0; d < rank - 1; ++d) repeat[d] = 0;

        for (sd::LongType n = 0; n < numRepeats; ++n) {
          const T* src = gradOBuff + gradOOffset;
          for (sd::LongType k = 0; k < colLen; ++k) {
            acc[k] += static_cast<AccT>(src[k]);
          }
          for (sd::LongType d = rank - 2; d >= 0; --d) {
            if (++repeat[d] < repeats[d]) {
              gradOOffset += stepO[d];
              break;
            }
            gradOOffset -= resetO[d];
            repeat[d] = 0;
          }
        }

        T* dst = gradIBuff + row * innerLen + colStart;
        for (sd::LongType k = 0; k < colLen; ++k) {
          dst[k] = static_cast<T>(acc[k]);
        }
      }
    });
    return;
  }

  tileRunSpinOrParallel_(gradILen, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    sd::LongType repeat[SD_MAX_RANK];

    for (sd::LongType i = start; i < stop; ++i) {
      INDEX2COORDS(i, rank, gradIShape, coords);

      sd::LongType gradIOffset = i;
      if (!gradIDenseC) {
        COORDS2INDEX(rank, gradIStride, coords, gradIOffset);
      }
      sd::LongType gradOOffset;
      // the first of the entries of gradO: the same coordinates
      COORDS2INDEX(rank, gradOStride, coords, gradOOffset);

      for (sd::LongType d = 0; d < rank; ++d) repeat[d] = 0;

      AccT sum = static_cast<AccT>(0);
      for (sd::LongType n = 0; n < numRepeats; ++n) {
        sum += static_cast<AccT>(gradOBuff[gradOOffset]);

        // on to the next repeat: the last dimension first
        for (sd::LongType d = rank - 1; d >= 0; --d) {
          if (++repeat[d] < repeats[d]) {
            gradOOffset += stepO[d];
            break;
          }
          gradOOffset -= resetO[d];
          repeat[d] = 0;
        }
      }

      gradIBuff[gradIOffset] = static_cast<T>(sum);
    }
  });
}

void tileBP(LaunchContext* context, NDArray gradO /*input*/, NDArray& gradI /*output*/,
            const std::vector<LongType> reps) {
  BUILD_SINGLE_SELECTOR(gradI.dataType(), tileBP_, (gradO, gradI, reps), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void tileBP_,
                      (NDArray& gradO /*input*/, NDArray& gradI /*output*/, const std::vector<sd::LongType> reps),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
