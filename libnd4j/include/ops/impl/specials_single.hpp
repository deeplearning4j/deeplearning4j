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
// @author raver119@gmail.com, created on 07.10.2017.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#pragma once

#include <array/NDArray.h>
#include <helpers/Loops.h>
#include <cstring>
#include <algorithm>
#include <functional>
#include <type_traits>
#include <vector>

#include <helpers/shape.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/top_k.h>
#include <ops/specials.h>
#include <types/types.h>
#include <system/env_functions.h>

namespace sd {

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#endif

namespace {

template <typename Fn>
static void concatRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 1 || totalBytes <= 65536) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = tid * base + (tid < rem ? tid : rem);
    const sd::LongType en = st + base + (tid < rem ? 1 : 0);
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
  samediff::Threads::parallel_tad(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
#else
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, workItems, 1);
#endif
}

}  // namespace

/**
 * @brief Checks if the shape of NDArray contains 1 before(order c) or after(order f) the specified axis
 *
 * @param input
 * @param axis
 * @return int
 */
SD_INLINE int isShapeExtendedWithOnes(NDArray&input, LongType axis) {
  bool isAllOne = true;
  auto shapes = shape::shapeOf(input.shapeInfo());
  auto rank = input.rankOf();
  if (rank > axis) {
    if (input.ordering() == 'c') {
      // check before the axis
      for (sd::LongType i = 0; i < axis; i++) {
        isAllOne = isAllOne && (shapes[i] == 1);
      }
    } else {
      // check after the axis
      for (int i = axis + 1; i < rank; i++) {
        isAllOne = isAllOne && (shapes[i] == 1);
      }
    }
    return isAllOne;
  }

  return true;
}

/**
 * Whether the array's elements fill its buffer densely in its own order: each axis longer than one
 * steps by the product of the extents inside it. The view flag does not tell: an in-place permute
 * keeps a non-view array's buffer under reordered strides.
 */
SD_INLINE bool isDenseInItsOrder(NDArray &input) {
  const auto rank = input.rankOf();
  const sd::LongType *shapes = shape::shapeOf(input.shapeInfo());
  const sd::LongType *strides = shape::stride(input.shapeInfo());
  sd::LongType expected = 1;
  if (input.ordering() == 'c') {
    for (int i = rank - 1; i >= 0; i--) {
      if (shapes[i] != 1 && strides[i] != expected) return false;
      expected *= shapes[i];
    }
  } else {
    for (int i = 0; i < rank; i++) {
      if (shapes[i] != 1 && strides[i] != expected) return false;
      expected *= shapes[i];
    }
  }
  return true;
}

template <typename T>
struct InputArgsCase2 {
  const T *ptr;
  int size;
};

template <typename T>
void SpecialMethods<T>::concatCpuGeneric(const std::vector<NDArray *> &inArrs, NDArray &output,
                                         const LongType axis) {
  // This entry point is reached by callers that do NOT pre-filter inputs the way
  // the declarable concat op does. A zero-length or buffer-less input (empty KV
  // shape vectors, control-flow frame artifacts) walks into the memcpy lambdas and
  // reads past its allocation (SIGSEGV in lambda#4 on whisper's composed decoder).
  // Apply the op-level doctrine here: drop empties, assign on a single survivor.
  {
    bool anyEmpty = false;
    for (auto *a : inArrs) {
      if (a == nullptr || a->isEmpty() || a->lengthOf() <= 0 || a->buffer() == nullptr) {
        anyEmpty = true;
        break;
      }
    }
    if (anyEmpty) {
      std::vector<NDArray *> filtered;
      filtered.reserve(inArrs.size());
      for (auto *a : inArrs) {
        if (a != nullptr && !a->isEmpty() && a->lengthOf() > 0 && a->buffer() != nullptr)
          filtered.push_back(a);
      }
      if (filtered.empty()) return;
      if (filtered.size() == 1) {
        output.assign(filtered[0]);
        return;
      }
      concatCpuGeneric(filtered, output, axis);
      return;
    }
  }
  const sd::LongType numOfInArrs = inArrs.size();
  const auto sizeofT = output.sizeOfT();

  T *zBuff = output.bufferAsT<T>();

  bool shapeExtendedWithOnes = isShapeExtendedWithOnes(output, axis);
  bool matchesOutputOrdering = true;
  bool allInputsContiguous = isDenseInItsOrder(output);
  const char outputOrdering = output.ordering();
  for (int i = 0; i < numOfInArrs; ++i) {
    // Early exit if conditions already failed
    if (shapeExtendedWithOnes) {
      shapeExtendedWithOnes = isShapeExtendedWithOnes(*inArrs[i], axis);
    }
    if (matchesOutputOrdering) {
      matchesOutputOrdering = inArrs[i]->ordering() == outputOrdering;
    }
    if (allInputsContiguous) {
      allInputsContiguous = isDenseInItsOrder(*inArrs[i]);
    }
    // If all are false, no need to continue checking
    if (!shapeExtendedWithOnes && !matchesOutputOrdering && !allInputsContiguous) break;
  }

  // OPTIMIZATION: Removed ews (element-wise stride) checks as they're no longer used
  // Fast paths require all inputs to be contiguous (not views) since they use memcpy
  bool copyCase1 = matchesOutputOrdering && shapeExtendedWithOnes && allInputsContiguous;

  if (copyCase1 && numOfInArrs > 1) {
    // copyCase1:
    // When NdArrays follow the same order and
    // the concatenation axis is 0th or has only 1 before it {1, 1, ..., axis} for "c"
    // or axis is (rank-1)th or has only 1 after it {axis, 1, 1, ..., 1} for "f"
    // we will concatenate them by sequential copying of the whole buffers

    std::vector<T *> zPtrList(numOfInArrs);
    T *z = output.bufferAsT<T>();
    for (sd::LongType i = 0; i < numOfInArrs; i++) {
      zPtrList[i] = z;
      z += inArrs[i]->lengthOf();
    }
    const size_t totalBytes = static_cast<size_t>(output.lengthOf()) * sizeof(T);
    concatRunSpinOrParallel_(numOfInArrs, totalBytes, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const auto memAmountToCopy = inArrs[i]->lengthOf();
        const auto inputPtr = inArrs[i]->bufferAsT<T>();

        auto zPtr = zPtrList[i];
        // Use memcpy for contiguous data - much faster than element-by-element
        std::memcpy(zPtr, inputPtr, memAmountToCopy * sizeof(T));
      }
    });
    return;
  }

  // for one Array
  if (numOfInArrs < 2) {
    output.assign(inArrs[0]);
    return;
  }
  
  // OPTIMIZATION: Simplified copyCase2 without ews checks
  // Views with non-contiguous strides cannot use memcpy
  bool copyCase2 = matchesOutputOrdering && outputOrdering == 'c' && allInputsContiguous;
  if (copyCase2) {
    sd::LongType times = 1;
    auto shapes = shape::shapeOf(output.shapeInfo());

    T *z = output.bufferAsT<T>();
    for (int i = 0; i < axis; i++) {
      times = times * shapes[i];
    }

    sd::LongType totalCopySize = output.lengthOf() / times;

    std::vector<InputArgsCase2<T>> inputArgs(numOfInArrs);
    for (sd::LongType i = 0; i < numOfInArrs; i++) {
      inputArgs[i] = {inArrs[i]->bufferAsT<T>(),
                      static_cast<int>(inArrs[i]->lengthOf()) / static_cast<int>(times)};
    }

    const size_t totalBytes = static_cast<size_t>(output.lengthOf()) * sizeof(T);
    concatRunSpinOrParallel_(times, totalBytes, [&](sd::LongType start, sd::LongType stop) {
      auto outPtr = &(z[start * totalCopySize]);
      for (sd::LongType i = start; i < stop; i++) {
        for (sd::LongType j = 0; j < numOfInArrs; j++) {
          auto inputCopySize = inputArgs[j].size;
          const T *inputBasePtr = inputArgs[j].ptr;
          auto inputPtr = &(inputBasePtr[i * inputCopySize]);
          // Use memcpy for faster copy - data is contiguous and non-overlapping
          std::memcpy(outPtr, inputPtr, inputCopySize * sizeof(T));
          outPtr += inputCopySize;
        }
      }
    });
    return;
  }

  // OPTIMIZATION: copyCase3 for F-order (mirrors copyCase2)
  // Views with non-contiguous strides cannot use memcpy
  bool copyCase3 = matchesOutputOrdering && outputOrdering == 'f' && allInputsContiguous;
  if (copyCase3) {
    sd::LongType times = 1;
    auto shapes = shape::shapeOf(output.shapeInfo());
    auto rank = output.rankOf();

    T *z = output.bufferAsT<T>();
    // For F-order, count dimensions after the axis
    for (int i = axis + 1; i < rank; i++) {
      times = times * shapes[i];
    }

    sd::LongType totalCopySize = output.lengthOf() / times;

    std::vector<InputArgsCase2<T>> inputArgs(numOfInArrs);
    for (sd::LongType i = 0; i < numOfInArrs; i++) {
      inputArgs[i] = {inArrs[i]->bufferAsT<T>(),
                      static_cast<int>(inArrs[i]->lengthOf()) / static_cast<int>(times)};
    }

    const size_t totalBytes = static_cast<size_t>(output.lengthOf()) * sizeof(T);
    concatRunSpinOrParallel_(times, totalBytes, [&](sd::LongType start, sd::LongType stop) {
      auto outPtr = &(z[start * totalCopySize]);
      for (sd::LongType i = start; i < stop; i++) {
        for (sd::LongType j = 0; j < numOfInArrs; j++) {
          auto inputCopySize = inputArgs[j].size;
          const T *inputBasePtr = inputArgs[j].ptr;
          auto inputPtr = &(inputBasePtr[i * inputCopySize]);
          std::memcpy(outPtr, inputPtr, inputCopySize * sizeof(T));
          outPtr += inputCopySize;
        }
      }
    });
    return;
  }

  // Cache shape and stride information for output
  const sd::LongType zRank = shape::rank(output.shapeInfo());
  const sd::LongType* zShape = shape::shapeOf(output.shapeInfo());
  const sd::LongType* zStride = shape::stride(output.shapeInfo());

  // Pre-cache input arrays' shape information, axis dimensions, and buffer pointers
  std::vector<const sd::LongType*> inStrides(numOfInArrs);
  std::vector<sd::LongType> inRanks(numOfInArrs);
  std::vector<sd::LongType> inAxisDims(numOfInArrs);  // Cache sizeAt(axis) for each input
  std::vector<const T*> inBuffers(numOfInArrs);       // Cache buffer pointers

  sd::LongType axisDimSum = 0;
  for (sd::LongType i = 0; i < numOfInArrs; i++) {
    inRanks[i] = shape::rank(inArrs[i]->shapeInfo());
    inStrides[i] = shape::stride(inArrs[i]->shapeInfo());
    inAxisDims[i] = inArrs[i]->sizeAt(axis);
    inBuffers[i] = inArrs[i]->bufferAsT<T>();
    axisDimSum += inAxisDims[i];
  }

  // Bounds precondition: the general path walks output coordinates and maps them to
  // an input by cumulative axis dim — inputs whose axis dims do not sum to the
  // output's axis dim silently read/write out of bounds (SIGSEGV in the copy lambda,
  // observed with control-flow frame graphs feeding mismatched runtime shapes).
  // Fail with shapes instead of corrupting memory.
  if (axis < zRank && axisDimSum != zShape[axis]) {
    std::string msg = "concatCpuGeneric: input axis dims sum (" + std::to_string(axisDimSum) +
        ") != output axis dim (" + std::to_string(zShape[axis]) + ") at axis " + std::to_string(axis) +
        "; output rank " + std::to_string(zRank) + ", inputs:";
    for (sd::LongType i = 0; i < numOfInArrs; i++) {
      msg += " [" + std::to_string(i) + "]=" + ShapeUtils::shapeAsString(inArrs[i]->shapeInfo());
    }
    THROW_EXCEPTION(msg.c_str());
  }

  // general case
  const sd::LongType outLen = output.lengthOf();
  concatRunSpinOrParallel_(outLen, static_cast<size_t>(outLen) * sizeof(T), [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK], temp;

    for (sd::LongType i = start; i < stop; ++i) {
      INDEX2COORDS(i, zRank, zShape, coords);

      sd::LongType zOffset;
      COORDS2INDEX(zRank, zStride, coords, zOffset);

      sd::LongType inArrIdx = 0;
      sd::LongType xDim = inAxisDims[0];

      temp = coords[axis];
      while (coords[axis] >= xDim) {
        coords[axis] -= xDim;
        xDim = inAxisDims[++inArrIdx];
      }

      sd::LongType xOffset;
      COORDS2INDEX(inRanks[inArrIdx], inStrides[inArrIdx], coords, xOffset);

      zBuff[zOffset] = inBuffers[inArrIdx][xOffset];

      coords[axis] = temp;
    }
  });
}
/**
 * Concatenate multi array of the same shape together
 * along a particular dimension
 */
template <typename T>
void SpecialMethods<T>::concatCpuGeneric(LongType dimension, int numArrays,NDArray **data,
                                         NDArray *vresult) {
  auto result = reinterpret_cast<T *>(vresult);
  std::vector<NDArray *> inputs(numArrays);


  for (sd::LongType i = 0; i < numArrays; ++i)
    inputs[i] =
        new NDArray(static_cast<void *>(data[i]), data[i]->shapeInfo(), nullptr, false, 0);

  sd::SpecialMethods<T>::concatCpuGeneric(inputs, *vresult, dimension);

  for (sd::LongType i = 0; i < numArrays; ++i) {
    delete inputs[i];
  }
}

template <typename T>
void SpecialMethods<T>::splitCpuGeneric(NDArray& input, const std::vector<NDArray*>& outArrs, const LongType axis) {
  int numSplits = outArrs.size();
  const auto sizeofT = input.sizeOfT();
  auto xBuff = input.bufferAsT<T>();

  bool luckCase1 = ((axis == 0 && input.ordering() == 'c') || (axis == input.rankOf() - 1 && input.ordering() == 'f'));

  if (luckCase1) {
    T* x = const_cast<T*>(xBuff);
    for (sd::LongType i = 0; i < numSplits; ++i) {
      const auto memAmountToCopy = outArrs[i]->lengthOf();
      ops::safe_copy(x, static_cast<const T*>(outArrs[i]->buffer()), static_cast<size_t>(memAmountToCopy));
      x += memAmountToCopy;
    }
    return;
  }

  // Cache shape and stride information
  const sd::LongType xRank = shape::rank(input.shapeInfo());
  const sd::LongType* xShape = shape::shapeOf(input.shapeInfo());
  const sd::LongType* xStride = shape::stride(input.shapeInfo());

  // Pre-cache output array ranks, shapes, and strides
  std::vector<const sd::LongType*> outShapes(numSplits);
  std::vector<const sd::LongType*> outStrides(numSplits);
  std::vector<sd::LongType> outRanks(numSplits);

  for (int i = 0; i < numSplits; i++) {
    outRanks[i] = shape::rank(outArrs[i]->shapeInfo());
    outShapes[i] = shape::shapeOf(outArrs[i]->shapeInfo());
    outStrides[i] = shape::stride(outArrs[i]->shapeInfo());
  }

  sd::LongType zDim = outArrs[0]->sizeAt(axis);

  auto func = PRAGMA_THREADS_FOR {
    sd::LongType coords[SD_MAX_RANK], temp;

    for (sd::LongType i = start; i < stop; i += increment) {
      INDEX2COORDS(i, xRank, xShape, coords);
      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, coords, xOffset);

      sd::LongType outArrIdx = 0;
      temp = coords[axis];

      while (coords[axis] >= zDim) {
        coords[axis] -= zDim;
        ++outArrIdx;
      }

      T* z = outArrs[outArrIdx]->bufferAsT<T>();
      sd::LongType zOffset;
      COORDS2INDEX(outRanks[outArrIdx], outStrides[outArrIdx], coords, zOffset);
      z[zOffset] = xBuff[xOffset];

      coords[axis] = temp;
    }
  };

  samediff::Threads::parallel_for(func, 0, input.lengthOf());
}

// The legacy_sort order for one operand (ops/declarable/helpers/top_k.h legacySortComesBefore):
// NaN ranks like +infinity in either direction, and equal keys keep their input order, which is
// observable for floating keys (+0 / -0, distinct NaN payloads). Integral keys have no NaN and
// indistinguishable ties, so the plain comparison sort is the same order.
// Takes iterators so the staging buffer of a strided view may be any std::vector<T>, including
// the std::vector<bool> specialization, which has no data() pointer.
template <typename T, typename Iterator>
SD_INLINE void sortInLegacyOrder(Iterator first, Iterator last, bool descending) {
  if constexpr (std::is_integral<T>::value) {
    if (descending) {
      std::sort(first, last, std::greater<T>());
    } else {
      std::sort(first, last);
    }
  } else {
    std::stable_sort(first, last, [descending](const T a, const T b) {
      return sd::ops::helpers::legacySortComesBefore<T>(a, 0, b, 0, descending);
    });
  }
}

template <typename T>
void SpecialMethods<T>::sortGeneric(NDArray *input, bool descending) {
  auto length = input->lengthOf();
  if (length <= 1) return;

  // The buffer can be sorted in place only when its memory order is the logical (C) order:
  // a dense F-order array of rank 2 or more sorted in memory order is not sorted logically.
  bool contiguous = shape::strideDescendingCAscendingF(input->shapeInfo()) &&
                    (input->ordering() == 'c' || input->rankOf() == 1);

  if (contiguous) {
    auto x = input->bufferAsT<T>();
    sortInLegacyOrder<T>(x, x + length, descending);
  } else {
    // Non-contiguous (view): extract values via INDEX2COORDS/COORDS2INDEX, sort, write back
    auto xBuf = input->bufferAsT<T>();
    auto xShapeInfo = input->shapeInfo();
    int rank = shape::rank(xShapeInfo);
    auto xShape = shape::shapeOf(xShapeInfo);
    auto xStride = shape::stride(xShapeInfo);

    // Extract values into contiguous temp buffer
    std::vector<T> temp(length);
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType i = 0; i < length; i++) {
      INDEX2COORDS(i, rank, xShape, coords);
      sd::LongType offset;
      COORDS2INDEX(rank, xStride, coords, offset);
      temp[i] = xBuf[offset];
    }

    sortInLegacyOrder<T>(temp.begin(), temp.end(), descending);

    // Write sorted values back using the same coord mapping
    for (sd::LongType i = 0; i < length; i++) {
      INDEX2COORDS(i, rank, xShape, coords);
      sd::LongType offset;
      COORDS2INDEX(rank, xStride, coords, offset);
      xBuf[offset] = temp[i];
    }
  }
}

template <typename T>
void SpecialMethods<T>::quickSort_parallel_internal(NDArray *x, int left, int right, int cutoff, bool descending) {
  if (right - left <= cutoff) {
    // Use insertion sort for small arrays
    auto xBuff = x->bufferAsT<T>();
    for (int i = left + 1; i <= right; i++) {
      T key = xBuff[i];
      int j = i - 1;
      if (descending) {
        while (j >= left && xBuff[j] < key) {
          xBuff[j + 1] = xBuff[j];
          j--;
        }
      } else {
        while (j >= left && xBuff[j] > key) {
          xBuff[j + 1] = xBuff[j];
          j--;
        }
      }
      xBuff[j + 1] = key;
    }
    return;
  }

  // Choose pivot as median of three
  auto xBuff = x->bufferAsT<T>();
  int mid = (left + right) / 2;
  if (descending) {
    if (xBuff[right] > xBuff[left]) std::swap(xBuff[right], xBuff[left]);
    if (xBuff[mid] > xBuff[left]) std::swap(xBuff[mid], xBuff[left]);
    if (xBuff[right] > xBuff[mid]) std::swap(xBuff[right], xBuff[mid]);
  } else {
    if (xBuff[right] < xBuff[left]) std::swap(xBuff[right], xBuff[left]);
    if (xBuff[mid] < xBuff[left]) std::swap(xBuff[mid], xBuff[left]);
    if (xBuff[right] < xBuff[mid]) std::swap(xBuff[right], xBuff[mid]);
  }

  // Partition
  T pivot = xBuff[mid];
  int i = left;
  int j = right;

  while (i <= j) {
    if (descending) {
      while (xBuff[i] > pivot) i++;
      while (xBuff[j] < pivot) j--;
    } else {
      while (xBuff[i] < pivot) i++;
      while (xBuff[j] > pivot) j--;
    }

    if (i <= j) {
      std::swap(xBuff[i], xBuff[j]);
      i++;
      j--;
    }
  }

  // Recursively sort sub-arrays
  if (left < j) quickSort_parallel_internal(x, left, j, cutoff, descending);
  if (i < right) quickSort_parallel_internal(x, i, right, cutoff, descending);
}

template <typename T>
void SpecialMethods<T>::quickSort_parallel(NDArray *x, int numThreads, bool descending) {
  const int CUTOFF = 32;  // Threshold for switching to insertion sort
  auto length = x->lengthOf();

  if (length <= 1) return;

  // For very small arrays, just use the internal sort
  if (length <= CUTOFF || numThreads <= 1) {
    quickSort_parallel_internal(x, 0, length - 1, CUTOFF, descending);
    return;
  }

  // For larger arrays, partition into segments and sort in parallel
  int segmentSize = length / numThreads;
  auto func = PRAGMA_THREADS_FOR {
    int threadLeft = start * segmentSize;
    int threadRight = (start == numThreads - 1) ? length - 1 : (start + 1) * segmentSize - 1;
    quickSort_parallel_internal(x, threadLeft, threadRight, CUTOFF, descending);
  };

  samediff::Threads::parallel_for(func, 0, numThreads);

  // Merge sorted segments if we used multiple threads
  if (numThreads > 1) {
    auto xBuff = x->bufferAsT<T>();
    std::vector<T> temp(length);
    for (int size = segmentSize; size < length; size *= 2) {
      for (int left = 0; left < length; left += 2 * size) {
        int mid = std::min(left + size, (int)length);
        int right = std::min(left + 2 * size, (int)length);
        int i = left, j = mid, k = left;

        // Merge two segments
        while (i < mid && j < right) {
          if (descending) {
            temp[k++] = (xBuff[i] >= xBuff[j]) ? xBuff[i++] : xBuff[j++];
          } else {
            temp[k++] = (xBuff[i] <= xBuff[j]) ? xBuff[i++] : xBuff[j++];
          }
        }
        while (i < mid) temp[k++] = xBuff[i++];
        while (j < right) temp[k++] = xBuff[j++];

        // Copy back
        for (i = left; i < right; i++) {
          xBuff[i] = temp[i];
        }
      }
    }
  }
}

template <typename T>
void SpecialMethods<T>::sortTadGeneric(NDArray *input, sd::LongType *dimension, int dimensionLength, bool descending) {
  sd::LongType xLength = input->lengthOf();
  sd::LongType xTadLength = shape::tadLength(input->shapeInfo(), dimension, dimensionLength);
  int numTads = xLength / xTadLength;

  const std::vector<sd::LongType> dimVector(dimension, dimension + dimensionLength);
  auto pack = sd::ConstantTadHelper::getInstance().tadForDimensions(
      const_cast<sd::LongType *>(input->shapeInfo()), const_cast<sd::LongType *>(dimVector.data()), dimensionLength);

  auto func = PRAGMA_THREADS_FOR {
    for (auto r = start; r < stop; r++) {
      NDArray *dx = pack->extractTadView(input, r);
      // Use sortGeneric which handles both contiguous and non-contiguous views
      sortGeneric(dx, descending);
      delete dx;
    }
  };
  samediff::Threads::parallel_tad(func, 0, numTads);
}

}  // namespace sd
