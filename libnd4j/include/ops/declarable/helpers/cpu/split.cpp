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
//  @author Oleh Semeniv (oleg.semeniv@gmail.com)
//
#include <helpers/Loops.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_split)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

template <typename Fn>
static void splitRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 1 || totalBytes <= 65536) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
  const sd::LongType envMax =
      std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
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
    const int workers = static_cast<int>(
        std::min<sd::LongType>({workItems, physMax, 8, std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int workers = static_cast<int>(
        std::min<sd::LongType>({workItems, physMax, std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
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
static void split_(NDArray& input, const std::vector<NDArray*>& outArrs, const LongType axis) {
  const sd::LongType numSplits = outArrs.size();
  const auto sizeofT = input.sizeOfT();
  auto xBuff = input.bufferAsT<T>();

  // Cache input shape information
  const sd::LongType* xShapeInfo = input.shapeInfo();
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const int xRank = input.rankOf();

  // Fast path 1: Continuous memory case - check strides for contiguity
  const bool inputContiguous = shape::strideDescendingCAscendingF(input.shapeInfo());
  bool luckCase1 = ((axis == 0 && input.ordering() == 'c') ||
                    (axis == xRank - 1 && input.ordering() == 'f')) &&
                   inputContiguous;

  if (luckCase1) {
    for (sd::LongType i = 0; i < numSplits; ++i) {
      const bool outContiguous = shape::strideDescendingCAscendingF(outArrs[i]->shapeInfo());
      luckCase1 &= outArrs[i]->ordering() == input.ordering() && outContiguous;
      if (!luckCase1) break;
    }
  }

  // Fast paths copy runs: the dense input is rows of rowLength elements, each row the
  // concatenation of one dense run per output, and output j's run for row r starts at
  // r * (its run length). Threads split the input element range like an element-wise op and
  // copy the runs, or pieces of runs, their range covers, so one long row and many short ones
  // both use the whole pool.
  auto copyRuns = [&](const sd::LongType rowLength, const bool wholeOutputs, const sd::LongType innerFactor) {
    const sd::LongType totalLen = input.lengthOf();
    if (totalLen == 0) return;
    const size_t totalBytes = static_cast<size_t>(totalLen) * sizeofT;
    if (totalBytes <= 65536) {
      const sd::LongType numRows = (rowLength > 0) ? (totalLen / rowLength) : 0;
      if (wholeOutputs) {
        sd::LongType offset = 0;
        for (sd::LongType j = 0; j < numSplits; ++j) {
          const sd::LongType runLength = outArrs[j]->lengthOf();
          ops::safe_copy(outArrs[j]->bufferAsT<T>(), xBuff + offset, static_cast<size_t>(runLength));
          offset += runLength;
        }
      } else {
        T* outPtrStack[32];
        sd::LongType runLenStack[32];
        std::vector<T*> outPtrHeap;
        std::vector<sd::LongType> runLenHeap;
        T** outPtrs = outPtrStack;
        sd::LongType* runLens = runLenStack;
        if (numSplits > 32) {
          outPtrHeap.resize(static_cast<size_t>(numSplits));
          runLenHeap.resize(static_cast<size_t>(numSplits));
          outPtrs = outPtrHeap.data();
          runLens = runLenHeap.data();
        }
        for (sd::LongType j = 0; j < numSplits; ++j) {
          outPtrs[j] = outArrs[j]->bufferAsT<T>();
          runLens[j] = outArrs[j]->sizeAt(axis) * innerFactor;
        }
        for (sd::LongType r = 0; r < numRows; ++r) {
          const T* rowSrc = xBuff + r * rowLength;
          sd::LongType col = 0;
          for (sd::LongType j = 0; j < numSplits; ++j) {
            const sd::LongType runLength = runLens[j];
            ops::safe_copy(outPtrs[j] + r * runLength, rowSrc + col, static_cast<size_t>(runLength));
            col += runLength;
          }
        }
      }
      return;
    }
    std::vector<sd::LongType> runStart(numSplits + 1, 0);
    for (sd::LongType j = 0; j < numSplits; ++j)
      runStart[j + 1] = runStart[j] + (wholeOutputs ? outArrs[j]->lengthOf() : outArrs[j]->sizeAt(axis) * innerFactor);
    splitRunSpinOrParallel_(totalLen, totalBytes, [&](sd::LongType start, sd::LongType stop) {
      sd::LongType linear = start;
      while (linear < stop) {
        const sd::LongType row = linear / rowLength;
        const sd::LongType column = linear % rowLength;
        const sd::LongType j = std::upper_bound(runStart.begin(), runStart.end(), column) - runStart.begin() - 1;
        const sd::LongType runLength = runStart[j + 1] - runStart[j];
        const sd::LongType within = column - runStart[j];
        const sd::LongType count = sd::math::sd_min<sd::LongType>(runLength - within, stop - linear);
        ops::safe_copy(outArrs[j]->bufferAsT<T>() + row * runLength + within, xBuff + linear,
                       static_cast<size_t>(count));
        linear += count;
      }
    });
  };

  if (luckCase1) {
    copyRuns(input.lengthOf(), true, 1);
    return;
  }

  // Fast path 2: Any axis on fully contiguous C-order input and outputs.
  // Each outer row has length xShape[axis] * inner, split into contiguous runs of outArrs[j]->sizeAt(axis) * inner.
  const bool isXDenseC = inputContiguous && (xRank <= 1 || input.ordering() == 'c');
  bool allOutsDenseC = isXDenseC;
  if (allOutsDenseC) {
    for (sd::LongType i = 0; i < numSplits; ++i) {
      if (!shape::strideDescendingCAscendingF(outArrs[i]->shapeInfo()) ||
          (outArrs[i]->rankOf() > 1 && outArrs[i]->ordering() != 'c')) {
        allOutsDenseC = false;
        break;
      }
    }
  }

  if (allOutsDenseC) {
    sd::LongType inner = 1;
    for (int d = static_cast<int>(axis) + 1; d < xRank; ++d) inner *= xShape[d];
    copyRuns(xShape[axis] * inner, false, inner);
    return;
  }

  // General case: Cache output shape data for the first array
  const sd::LongType zDim = outArrs[0]->sizeAt(axis);
  const sd::LongType totalLen = input.lengthOf();
  splitRunSpinOrParallel_(totalLen, static_cast<size_t>(totalLen) * sizeofT, [&](sd::LongType start, sd::LongType stop) {
    // Pre-allocate coordinate arrays
    sd::LongType coords[SD_MAX_RANK], temp;

    for (auto i = start; i < stop; ++i) {
      // Use cached shape data for input coordinates
      INDEX2COORDS(i, xRank, xShape, coords);
      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, coords, xOffset);

      // Find target output array
      sd::LongType outArrIdx = 0;
      temp = coords[axis];

      while (coords[axis] >= zDim) {
        coords[axis] -= zDim;
        ++outArrIdx;
      }

      // Get output array and its shape data
      auto outArr = outArrs[outArrIdx];
      const sd::LongType* outShape = shape::shapeOf(outArr->shapeInfo());
      const sd::LongType* outStride = shape::stride(outArr->shapeInfo());
      T* z = outArr->bufferAsT<T>();

      // Calculate output offset using cached shape data
      sd::LongType zOffset;
      COORDS2INDEX(outArr->rankOf(), outStride, coords, zOffset);
      z[zOffset] = xBuff[xOffset];

      coords[axis] = temp;
    }
  });
}

void split(sd::LaunchContext* context, NDArray& input, std::vector<NDArray*>& outArrs, const sd::LongType axis) {
  BUILD_SINGLE_SELECTOR(input.dataType(), split_, (input, outArrs, axis), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif