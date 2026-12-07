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
//  @author sgazeos@gmail.com
//
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/nth_element.h>
#include <ops/declarable/helpers/top_k.h>
#include <system/Environment.h>
#include <system/selective_rendering.h>
#include "ops/specials.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

#if NOT_EXCLUDED(OP_nth_element)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool nthIsDenseC_(const LongType* shapeInfo) {
  const int rank = shape::rank(shapeInfo);
  if (rank == 0) return true;
  if (shape::order(shapeInfo) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) {
    return false;
  }
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}
}  // namespace

template <typename T>
void nthElementFunctor_(NDArray* input, sd::LongType n, NDArray* output, bool reverse) {
  const LongType numRows = output->lengthOf();
  if (numRows <= 0) return;

  const LongType* inShapeInfo = input->shapeInfo();
  const LongType* outShapeInfo = output->shapeInfo();
  const int inRank = shape::rank(inShapeInfo);
  const int outRank = shape::rank(outShapeInfo);
  const LongType* inShape = shape::shapeOf(inShapeInfo);
  const LongType* inStrides = shape::stride(inShapeInfo);
  const LongType* outShape = shape::shapeOf(outShapeInfo);
  const LongType* outStrides = shape::stride(outShapeInfo);
  const LongType rowLen = (inRank > 0) ? inShape[inRank - 1] : 1;
  if (rowLen <= 0) return;

  // Match original vector semantics (e.g., [1, N] or [N]): single row of length input->lengthOf().
  const bool singleVector = input->isVector() && numRows == 1;
  const LongType effRowLen = singleVector ? input->lengthOf() : rowLen;
  const bool inDenseC = nthIsDenseC_(inShapeInfo);
  const bool outDenseC = nthIsDenseC_(outShapeInfo);
  const T* inPtr = input->bufferAsT<T>();
  T* outPtr = output->bufferAsT<T>();
  const LongType lastStride = (inRank > 0) ? inStrides[inRank - 1] : 1;

  auto runRange = [&](LongType rStart, LongType rStop) {
    std::vector<T> intBuf;
    std::vector<std::pair<T, LongType>> floatBuf;
    if constexpr (std::is_integral<T>::value) {
      intBuf.resize(static_cast<size_t>(effRowLen));
    } else {
      floatBuf.resize(static_cast<size_t>(effRowLen));
    }
    LongType coords[SD_MAX_RANK];

    for (LongType r = rStart; r < rStop; ++r) {
      LongType inBase = 0;
      if (singleVector) {
        if constexpr (std::is_integral<T>::value) {
          if (inDenseC) {
            std::memcpy(intBuf.data(), inPtr, static_cast<size_t>(effRowLen) * sizeof(T));
          } else {
            for (LongType c = 0; c < effRowLen; ++c) {
              INDEX2COORDS(c, inRank, inShape, coords);
              LongType off;
              COORDS2INDEX(inRank, inStrides, coords, off);
              intBuf[static_cast<size_t>(c)] = inPtr[off];
            }
          }
        } else {
          if (inDenseC) {
            for (LongType c = 0; c < effRowLen; ++c) {
              floatBuf[static_cast<size_t>(c)] = {inPtr[c], c};
            }
          } else {
            for (LongType c = 0; c < effRowLen; ++c) {
              INDEX2COORDS(c, inRank, inShape, coords);
              LongType off;
              COORDS2INDEX(inRank, inStrides, coords, off);
              floatBuf[static_cast<size_t>(c)] = {inPtr[off], c};
            }
          }
        }
      } else {
        if (inDenseC) {
          inBase = r * effRowLen;
        } else {
          INDEX2COORDS(r, inRank - 1, inShape, coords);
          inBase = 0;
          for (int d = 0; d < inRank - 1; ++d) inBase += coords[d] * inStrides[d];
        }
        const T* srcRow = inPtr + inBase;
        if constexpr (std::is_integral<T>::value) {
          if (inDenseC || lastStride == 1) {
            std::memcpy(intBuf.data(), srcRow, static_cast<size_t>(effRowLen) * sizeof(T));
          } else {
            for (LongType c = 0; c < effRowLen; ++c) {
              intBuf[static_cast<size_t>(c)] = srcRow[c * lastStride];
            }
          }
        } else {
          if (inDenseC || lastStride == 1) {
            for (LongType c = 0; c < effRowLen; ++c) {
              floatBuf[static_cast<size_t>(c)] = {srcRow[c], c};
            }
          } else {
            for (LongType c = 0; c < effRowLen; ++c) {
              floatBuf[static_cast<size_t>(c)] = {srcRow[c * lastStride], c};
            }
          }
        }
      }

      T selected;
      if constexpr (std::is_integral<T>::value) {
        if (reverse) {
          std::nth_element(intBuf.begin(), intBuf.begin() + static_cast<size_t>(n), intBuf.end(), std::greater<T>());
        } else {
          std::nth_element(intBuf.begin(), intBuf.begin() + static_cast<size_t>(n), intBuf.end());
        }
        selected = intBuf[static_cast<size_t>(n)];
      } else {
        auto cmp = [reverse](const std::pair<T, LongType>& a, const std::pair<T, LongType>& b) {
          return legacySortComesBefore<T>(a.first, a.second, b.first, b.second, reverse);
        };
        std::nth_element(floatBuf.begin(), floatBuf.begin() + static_cast<size_t>(n), floatBuf.end(), cmp);
        selected = floatBuf[static_cast<size_t>(n)].first;
      }

      if (outDenseC || outRank == 0) {
        outPtr[r] = selected;
      } else {
        INDEX2COORDS(r, outRank, outShape, coords);
        LongType outOff;
        COORDS2INDEX(outRank, outStrides, coords, outOff);
        outPtr[outOff] = selected;
      }
    }
  };

  const LongType totalWork = numRows * effRowLen;
  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  if (numRows <= 1 || totalWork < 4096 || maxMaster <= 1) {
    runRange(0, numRows);
    return;
  }
  const bool useWide = totalWork >= 65536;
  const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
  const int nW = static_cast<int>(std::min<LongType>(
      numRows, std::min<LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
  if (nW >= 2) {
    struct SpinCtx {
      decltype(runRange)* fn;
      LongType total;
      int workers;
    } ctx{&runRange, numRows, nW};
    auto spinFn = +[](int tid, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType s0 = (static_cast<LongType>(tid) * c->total) / c->workers;
      const LongType s1 = (static_cast<LongType>(tid + 1) * c->total) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
  samediff::Threads::parallel_tad(func, 0, numRows, 1, std::min<LongType>(numRows, maxMaster));
}

void nthElementFunctor(sd::LaunchContext* launchContext, NDArray* input, sd::LongType n, NDArray* output,
                       bool reverse) {

  auto inputDType = input->dataType();
  BUILD_SINGLE_SELECTOR(input->dataType(), nthElementFunctor_, (input, n, output, reverse), SD_NUMERIC_TYPES);
}
BUILD_SINGLE_TEMPLATE( void nthElementFunctor_,
                      (NDArray * input, sd::LongType n, NDArray* output, bool reverse), SD_NUMERIC_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif