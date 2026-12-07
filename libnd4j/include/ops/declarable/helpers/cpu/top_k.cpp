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
//  @author raver119@gmail.com
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/top_k.h>
#include <system/Environment.h>

#include <algorithm>
#include <numeric>
#include <type_traits>
#include <vector>

#include "ops/specials.h"
#if NOT_EXCLUDED(OP_top_k)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void tkRunSpinOrParallel_(LongType numRows, LongType totalElems, Fn&& fn) {
  if (numRows <= 1 || totalElems <= 4096) {
    if (numRows > 0) fn(0, numRows);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType numRows;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->numRows / c->numTasks;
    const LongType rem = c->numRows % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({numRows, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numRows, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(numRows, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numRows, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, numRows, 1, std::min<LongType>(numRows, physMax));
}
}  // namespace

// Deterministic top_k (contract: helpers/top_k.h). Rows are independent and processed in parallel;
// each row ranks its column positions with the strict total order topKRanksBefore (ties -> lower
// index, NaN above everything), keeps the k best (std::partial_sort over a strict total order is
// fully determined), and for sorted == false re-emits that same set in ascending index order.
// All reads/writes are stride-derived, so offset/stepped/F-order views are handled directly.
template <typename X, typename Y>
static sd::Status topKFunctor_(NDArray* input, NDArray* values, NDArray* indices, const sd::LongType k,
                               bool needSort) {
  const sd::LongType rank = input->rankOf();
  if (rank < 1) THROW_EXCEPTION("top_k: input must have rank >= 1");
  const sd::LongType width = input->sizeAt(-1);
  if (input->isEmpty() || width == 0) return sd::Status::OK;
  if (k <= 0 || k > width) THROW_EXCEPTION("top_k: k must be in [1, input.sizeAt(-1)]");
  const sd::LongType numRows = input->lengthOf() / width;
  const sd::LongType outerRank = rank - 1;

  const X* x = input->bufferAsT<X>();
  const sd::LongType* xShape = shape::shapeOf(input->shapeInfo());
  const sd::LongType* xStride = shape::stride(input->shapeInfo());
  const sd::LongType xLast = xStride[rank - 1];

  X* zv = values != nullptr ? values->bufferAsT<X>() : nullptr;
  const sd::LongType* vStride = values != nullptr ? shape::stride(values->shapeInfo()) : nullptr;
  Y* zi = indices != nullptr ? indices->bufferAsT<Y>() : nullptr;
  const sd::LongType* iStride = indices != nullptr ? shape::stride(indices->shapeInfo()) : nullptr;

  const bool useSmallKHeap = (k > 1 && k <= 64 && width >= 4 * k);

  tkRunSpinOrParallel_(numRows, numRows * width, [&](sd::LongType start, sd::LongType stop) {
    std::vector<sd::LongType> order;
    if (k == 1) {
      // O(1) scratch: linear scan with exact topKRanksBefore<X>
    } else if (useSmallKHeap) {
      order.resize(static_cast<size_t>(k));
    } else {
      order.resize(static_cast<size_t>(width));
    }
    sd::LongType coords[SD_MAX_RANK];
    for (auto r = start; r < stop; r++) {
      INDEX2COORDS(r, outerRank, xShape, coords);
      sd::LongType xBase;
      COORDS2INDEX(outerRank, xStride, coords, xBase);

      if (k == 1) {
        sd::LongType bestIdx = 0;
        X bestVal = x[xBase];
        for (sd::LongType j = 1; j < width; ++j) {
          const X v = x[xBase + j * xLast];
          if (topKRanksBefore<X>(v, j, bestVal, bestIdx)) {
            bestVal = v;
            bestIdx = j;
          }
        }
        if (zv != nullptr) {
          sd::LongType vBase;
          COORDS2INDEX(outerRank, vStride, coords, vBase);
          zv[vBase] = bestVal;
        }
        if (zi != nullptr) {
          sd::LongType iBase;
          COORDS2INDEX(outerRank, iStride, coords, iBase);
          zi[iBase] = static_cast<Y>(bestIdx);
        }
        continue;
      }

      auto ranksBefore = [&](const sd::LongType a, const sd::LongType b) {
        return topKRanksBefore<X>(x[xBase + a * xLast], a, x[xBase + b * xLast], b);
      };

      if (useSmallKHeap) {
        for (sd::LongType j = 0; j < k; ++j) order[static_cast<size_t>(j)] = j;
        // Max-heap under ranksBefore puts the worst of the current top-k at order[0].
        std::make_heap(order.begin(), order.end(), ranksBefore);
        for (sd::LongType j = k; j < width; ++j) {
          if (ranksBefore(j, order[0])) {
            std::pop_heap(order.begin(), order.end(), ranksBefore);
            order[static_cast<size_t>(k - 1)] = j;
            std::push_heap(order.begin(), order.end(), ranksBefore);
          }
        }
        if (needSort) {
          std::sort_heap(order.begin(), order.end(), ranksBefore);
        } else {
          std::sort(order.begin(), order.end());
        }
      } else {
        std::iota(order.begin(), order.end(), static_cast<sd::LongType>(0));
        std::partial_sort(order.begin(), order.begin() + k, order.end(), ranksBefore);
        if (!needSort) std::sort(order.begin(), order.begin() + k);
      }

      if (zv != nullptr) {
        sd::LongType vBase;
        COORDS2INDEX(outerRank, vStride, coords, vBase);
        for (sd::LongType j = 0; j < k; ++j) zv[vBase + j * vStride[rank - 1]] = x[xBase + order[j] * xLast];
      }
      if (zi != nullptr) {
        sd::LongType iBase;
        COORDS2INDEX(outerRank, iStride, coords, iBase);
        for (sd::LongType j = 0; j < k; ++j) zi[iBase + j * iStride[rank - 1]] = static_cast<Y>(order[j]);
      }
    }
  });

  return sd::Status::OK;
}
// ----------------------------------------------------------------------------------------------- //

// in_top_k (contract: helpers/top_k.h): out[r] = rank of (pred[r, t], t) under topKRanksBefore < k,
// i.e. the target is in the set top_k would select (ties -> lower index, NaN above everything). A
// target outside [0, width) is false. Rows are independent; all access is stride-derived (views).
template <typename T>
static sd::Status inTopKFunctor_(sd::LaunchContext* context, NDArray* input, NDArray* target,
                                 NDArray* result, const sd::LongType k) {
  if (input->rankOf() != 2) THROW_EXCEPTION("in_top_k: predictions must have rank 2");
  const sd::LongType numRows = input->sizeAt(0);
  const sd::LongType width = input->sizeAt(1);
  if (numRows == 0 || result->lengthOf() == 0) return sd::Status::OK;

  const T* x = input->bufferAsT<T>();
  const sd::LongType xRowStride = input->strideAt(0);
  const sd::LongType xColStride = input->strideAt(1);

  tkRunSpinOrParallel_(numRows, numRows * width, [&](sd::LongType start, sd::LongType stop) {
    for (auto r = start; r < stop; r++) {
      const sd::LongType targetIdx = target->e<sd::LongType>(r);
      bool inTop = false;
      if (targetIdx >= 0 && targetIdx < width && k > 0) {
        const T* row = x + r * xRowStride;
        const T targetVal = row[targetIdx * xColStride];
        sd::LongType before = 0;
        for (sd::LongType j = 0; j < width && before < k; j++) {
          if (topKRanksBefore<T>(row[j * xColStride], j, targetVal, targetIdx)) before++;
        }
        inTop = before < k;
      }
      result->p<bool>(r, inTop);
    }
  });
  return sd::Status::OK;
}

sd::Status topKFunctor(sd::LaunchContext* context, NDArray* input, NDArray* values, NDArray* indices,
                       const sd::LongType k, bool needSort) {
  if (values != nullptr && values->dataType() != input->dataType())
    THROW_EXCEPTION("top_k: values output must have the input data type");
  // The indices output is declared ALL_INDICES (INT32 / INT64). Without an indices output the
  // index type only selects an instantiation.
  const DataType indexType = indices != nullptr ? indices->dataType() : DataType::INT64;
  BUILD_DOUBLE_SELECTOR(input->dataType(), indexType, return topKFunctor_, (input, values, indices, k, needSort),
                        SD_COMMON_TYPES, SD_INDEXING_TYPES);
}

sd::Status inTopKFunctor(sd::LaunchContext* context, NDArray* input, NDArray* target, NDArray* result,
                         const sd::LongType k) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return inTopKFunctor_, (context, input, target, result, k),
                        SD_NUMERIC_TYPES);
}

BUILD_SINGLE_TEMPLATE( sd::Status inTopKFunctor_,
                       (sd::LaunchContext * context, NDArray* input, NDArray* target, NDArray* result,
                           const sd::LongType k),
                       SD_NUMERIC_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif