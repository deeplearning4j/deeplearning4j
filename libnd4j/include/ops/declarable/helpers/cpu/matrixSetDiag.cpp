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
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/matrixSetDiag.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_matrix_set_diag)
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

inline bool matrixSetDiagDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void matrixSetDiagRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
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
template <typename T>
void matrixSetDiag_(NDArray& input, NDArray& diagonal, NDArray& output, const bool zeroPad) {
  // input and output are the same array (x == z) when zeroPad = true
  // xRank = zRank, xRank = yRank + 1
  // xLen = zLen

  const auto xLen = input.lengthOf();
  if (xLen == 0) return;

  const T* x = input.bufferAsT<T>();
  const T* y = diagonal.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  // Cache all shape information upfront
  const sd::LongType* xShapeInfo = input.shapeInfo();
  const sd::LongType* yShapeInfo = diagonal.shapeInfo();
  const sd::LongType* zShapeInfo = output.shapeInfo();

  // Cache shape-related values
  const int xRank = input.rankOf();
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const size_t totalBytes = static_cast<size_t>(xLen) * sizeof(T) * 2;

  // Dense C-order fast path: bulk zero-fill or memcpy followed by O(numMats * diagLen) diagonal scatter.
  if (xRank >= 2 && matrixSetDiagDenseC_(xShapeInfo) && matrixSetDiagDenseC_(yShapeInfo) &&
      matrixSetDiagDenseC_(zShapeInfo)) {
    const sd::LongType rows = xShape[xRank - 2];
    const sd::LongType cols = xShape[xRank - 1];
    const sd::LongType diagLen = std::min(rows, cols);
    const sd::LongType matSize = rows * cols;
    const sd::LongType numMats = matSize > 0 ? (xLen / matSize) : 0;
    if (diagonal.lengthOf() == numMats * diagLen) {
      if (zeroPad) {
        const T zero = static_cast<T>(0);
        matrixSetDiagRunSpinOrParallel_(xLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          std::fill_n(z + start, stop - start, zero);
        });
      } else if (x != z) {
        matrixSetDiagRunSpinOrParallel_(xLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          std::memcpy(z + start, x + start, static_cast<size_t>(stop - start) * sizeof(T));
        });
      }
      const size_t diagBytes = static_cast<size_t>(numMats * diagLen) * sizeof(T) * 2;
      const sd::LongType diagStride = cols + 1;
      matrixSetDiagRunSpinOrParallel_(numMats, diagBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType m = start; m < stop; ++m) {
          T* zMat = z + m * matSize;
          const T* yMat = y + m * diagLen;
          for (sd::LongType d = 0; d < diagLen; ++d) {
            zMat[d * diagStride] = yMat[d];
          }
        }
      });
      return;
    }
  }

  // Cache stride pointers
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* yStride = shape::stride(yShapeInfo);
  const sd::LongType* zStride = shape::stride(zShapeInfo);

  // Check if input and output have same offsets
  const bool areSameOffsets = shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo);

  matrixSetDiagRunSpinOrParallel_(xLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    // Pre-allocate coords array outside the loop
    sd::LongType coords[SD_MAX_RANK];

    for (sd::LongType i = start; i < stop; ++i) {
      // Use cached shape data for coordinate transforms
      INDEX2COORDS(i, xRank, xShape, coords);

      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, coords, xOffset);

      sd::LongType zOffset;
      if (areSameOffsets) {
        zOffset = xOffset;
      } else {
        COORDS2INDEX(xRank, zStride, coords, zOffset);
      }

      // Check diagonal condition using cached rank
      if (coords[xRank - 2] == coords[xRank - 1]) {
        sd::LongType yOffset;
        COORDS2INDEX(xRank - 1, yStride, coords, yOffset);
        z[zOffset] = y[yOffset];
      } else {
        z[zOffset] = zeroPad ? static_cast<T>(0) : x[xOffset];
      }
    }
  });
}
//////////////////////////////////////////////////////////////////////////
void matrixSetDiag(sd::LaunchContext* context, NDArray& input, NDArray& diagonal, NDArray& output,
                   const bool zeroPad) {
  BUILD_SINGLE_SELECTOR(input.dataType(), matrixSetDiag_, (input, diagonal, output, zeroPad), SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif