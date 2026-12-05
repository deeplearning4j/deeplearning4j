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

#pragma once

//
// @author raver119@gmail.com, created on 07.10.2017.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <array/NDArray.h>
#include <helpers/Loops.h>

#include <helpers/shape.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/top_k.h>
#include <ops/specials.h>
#include <types/types.h>
#include <loops/pairwise_instantiations.h>
#include <system/env_functions.h>
#include <types/saturating_cast.h>

#include <algorithm>
#include <numeric>
#include <vector>

namespace sd {

template <typename S, typename T>
void SpecialTypeConverter::convertGeneric(sd::Pointer *extras, void *dx, sd::LongType N, void *dz) {
  auto x = reinterpret_cast<S *>(dx);
  auto z = reinterpret_cast<T *>(dz);

  auto func = PRAGMA_THREADS_FOR {
    // Locals, not the by-reference captures: a store through z[i] could alias the closure's
    // copy of x/z, which forces a reload per element and blocks vectorization.
    const S *in = x;
    T *out = z;
    for (auto i = start; i < stop; i++) {
      out[i] = sd::sd_cast<S, T>(in[i]);
    }
  };

  samediff::Threads::parallel_for(func, 0, N);
};

// Map logical positions through each array's own rank and strides, including
// row/column vectors and TAD views (stride[0] alone is not the logical stride).
static SD_INLINE LongType pairSortOffset(LongType linearIndex, const LongType* shapeInfo) {
  LongType coords[SD_MAX_RANK];
  LongType offset;
  const auto rank = shape::rank(shapeInfo);
  INDEX2COORDS(linearIndex, rank, shape::shapeOf(shapeInfo), coords);
  COORDS2INDEX(rank, shape::stride(shapeInfo), coords, offset);
  return offset;
}

// ADR-0141 ORDER stability fix (replaces the former quickSort_parallel_internal_key/
// _value hand-rolled recursive quicksort below this comment in history). That quicksort
// partitioned on the raw key/value and swapped the paired array in lockstep with NO
// original-index tracking: ties are OBSERVABLE here (the companion payload travels with
// a duplicate key), so two equal keys could land in a backend/run-dependent relative
// order -- confirmed by construction (a chain of transitive swaps through unequal
// neighbors reorders a pair of equal keys even though they are never swapped against
// EACH OTHER directly). This sorts an explicit index permutation on the composite
// (key, originalIndex) order ops/declarable/helpers/top_k.h's legacySortComesBefore defines
// (the single native comparator CPU and CUDA both call -- see that header's doc comment for
// the NaN/tie-break policy and why CUDA's bitonic/odd-even kernels need a differently-shaped
// sibling, legacySortExchangeGreater, for the same policy). Because the comparator is a strict
// total order (no two distinct original indices ever compare equal), a single deterministic
// sort is enough -- no stability property needs to be requested from std::sort itself.
template <typename X, typename Y>
static void quickSort_parallel_key(NDArray *x, NDArray *y, sd::LongType lenArray, int numThreads, bool descending) {
  if (lenArray < 2) return;
  (void)numThreads;
  auto key = x->bufferAsT<X>();
  auto values = y->bufferAsT<Y>();
  const auto xShapeInfo = x->shapeInfo();
  const auto yShapeInfo = y->shapeInfo();
  const auto n = static_cast<size_t>(lenArray);

  std::vector<sd::LongType> order(n);
  std::iota(order.begin(), order.end(), static_cast<sd::LongType>(0));
  std::sort(order.begin(), order.end(), [&](sd::LongType a, sd::LongType b) {
    const X ka = key[pairSortOffset(a, xShapeInfo)];
    const X kb = key[pairSortOffset(b, xShapeInfo)];
    return sd::ops::helpers::legacySortComesBefore(ka, a, kb, b, descending);
  });

  std::vector<X> sortedKey(n);
  std::vector<Y> sortedValues(n);
  for (size_t p = 0; p < n; p++) {
    sortedKey[p] = key[pairSortOffset(order[p], xShapeInfo)];
    sortedValues[p] = values[pairSortOffset(order[p], yShapeInfo)];
  }
  for (size_t p = 0; p < n; p++) {
    key[pairSortOffset(static_cast<sd::LongType>(p), xShapeInfo)] = sortedKey[p];
    values[pairSortOffset(static_cast<sd::LongType>(p), yShapeInfo)] = sortedValues[p];
  }
}

template <typename X, typename Y>
static void quickSort_parallel_value(NDArray *x, NDArray *y, sd::LongType lenArray, int numThreads, bool descending) {
  if (lenArray < 2) return;
  (void)numThreads;
  auto key = x->bufferAsT<X>();
  auto values = y->bufferAsT<Y>();
  const auto xShapeInfo = x->shapeInfo();
  const auto yShapeInfo = y->shapeInfo();
  const auto n = static_cast<size_t>(lenArray);

  // Same composite-order permutation sort as quickSort_parallel_key above, except the
  // VALUE array (`values`) is the sort key here (legacy_sort_by_value's contract) and the
  // KEY array is the one carried along for the ride.
  std::vector<sd::LongType> order(n);
  std::iota(order.begin(), order.end(), static_cast<sd::LongType>(0));
  std::sort(order.begin(), order.end(), [&](sd::LongType a, sd::LongType b) {
    const Y va = values[pairSortOffset(a, yShapeInfo)];
    const Y vb = values[pairSortOffset(b, yShapeInfo)];
    return sd::ops::helpers::legacySortComesBefore(va, a, vb, b, descending);
  });

  std::vector<X> sortedKey(n);
  std::vector<Y> sortedValues(n);
  for (size_t p = 0; p < n; p++) {
    sortedKey[p] = key[pairSortOffset(order[p], xShapeInfo)];
    sortedValues[p] = values[pairSortOffset(order[p], yShapeInfo)];
  }
  for (size_t p = 0; p < n; p++) {
    key[pairSortOffset(static_cast<sd::LongType>(p), xShapeInfo)] = sortedKey[p];
    values[pairSortOffset(static_cast<sd::LongType>(p), yShapeInfo)] = sortedValues[p];
  }
}

template <typename X, typename Y>
void DoubleMethods<X, Y>::sortByKey(NDArray *x,NDArray *y,
                                    bool descending) {
  quickSort_parallel_key<X, Y>(x,y, x->lengthOf(),sd::env_maxMasterThreads(),
                               descending);
}

template <typename X, typename Y>
void DoubleMethods<X, Y>::sortByValue(NDArray *x,NDArray *y,
                                      bool descending) {
  quickSort_parallel_value<X, Y>(x,y,x->lengthOf(),sd::env_maxMasterThreads(),
                                 descending);
}

template <typename X, typename Y>
void DoubleMethods<X, Y>::sortTadByKey(NDArray *xArr,NDArray *yArr,
                                       NDArray *dimension, bool descending) {
  auto x = xArr->bufferAsT<X>();
  auto y = yArr->bufferAsT<Y>();
  auto dimensionData = dimension->bufferAsT<sd::LongType>();
  auto dimensionLength = dimension->lengthOf();
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(xArr->shapeInfo(), dimensionData, dimensionLength);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(yArr->shapeInfo(), dimensionData, dimensionLength);

  auto xLength = xArr->lengthOf();
  auto xTadLength = shape::length(packX->primaryShapeInfo());
  auto numTads = packX->numberOfTads();

  auto func = PRAGMA_THREADS_FOR {
    for (auto r = start; r < stop; r++) {
      NDArray *xView = packX->extractTadView(xArr,r);
      NDArray *yView = packY->extractTadView(yArr,r);
      quickSort_parallel_key<X, Y>(xView,
                                   yView, xTadLength, 1,
                                   descending);
      delete xView;
      delete yView;
    }
  };

  samediff::Threads::parallel_tad(func, 0, numTads);
}

template <typename X, typename Y>
void DoubleMethods<X, Y>::sortTadByValue(NDArray *xArr, NDArray *yArr,
                                         NDArray *dimension, bool descending) {
  auto x = reinterpret_cast<X *>(xArr->bufferAsT<X>());
  auto y = reinterpret_cast<Y *>(yArr->bufferAsT<Y>());
  auto dimensionData = dimension->bufferAsT<sd::LongType>();
  auto len = dimension->lengthOf();
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(xArr->shapeInfo(), dimensionData, len);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(yArr->shapeInfo(), dimensionData, len);

  auto xLength = xArr->lengthOf();
  auto xTadLength = shape::length(packX->primaryShapeInfo());
  auto numTads = packX->numberOfTads();

  auto func = PRAGMA_THREADS_FOR {
    for (auto r = start; r < stop; r++) {
      NDArray *xView = packX->extractTadView(xArr,r);
      NDArray *yView = packY->extractTadView(yArr,r);
      quickSort_parallel_value<X, Y>(xView,
                                   yView, xTadLength, 1,
                                   descending);
      delete xView;
      delete yView;
    }
  };

  samediff::Threads::parallel_tad(func, 0, numTads);
}
}  // namespace sd


