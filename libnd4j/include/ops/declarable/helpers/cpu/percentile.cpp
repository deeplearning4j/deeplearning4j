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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 17.05.2018
//
#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/percentile.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_percentile)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool pctIsDenseC_(const LongType* shapeInfo) {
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

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void _percentile(NDArray& input, NDArray& output, std::vector<LongType>& axises, const float q,
                        const int interpolation) {
  const int inputRank = input.rankOf();

  if (axises.empty())
    for (int i = 0; i < inputRank; ++i) axises.push_back(i);
  else
    shape::checkDimensions(inputRank, &axises);  // check, sort dimensions and remove duplicates if they are present

  auto listOfSubArrs = input.allTensorsAlongDimension(axises);
  const LongType numSub = static_cast<LongType>(listOfSubArrs.size());
  if (numSub <= 0) return;

  const LongType len = listOfSubArrs.at(0)->lengthOf();
  if (len <= 0) return;

  const float fraction = 1.f - q / 100.;
  sd::LongType position = 0;

  switch (interpolation) {
    case 0:  // lower
      position = sd::sd_cast<T, sd::LongType>(math::sd_ceil<float, T>((len - 1) * fraction));
      break;
    case 1:  // higher
      position = sd::sd_cast<T, sd::LongType>(math::sd_floor<float, T>((len - 1) * fraction));
      break;
    case 2:  // nearest
      position = sd::sd_cast<T, sd::LongType>(math::sd_round<float, T>((len - 1) * fraction));
      break;
  }
  position = len - position - 1;

  const bool outDenseC = pctIsDenseC_(output.shapeInfo());
  T* outPtr = output.bufferAsT<T>();
  const LongType* outShapeInfo = output.shapeInfo();
  const int outRank = shape::rank(outShapeInfo);
  const LongType* outShape = shape::shapeOf(outShapeInfo);
  const LongType* outStrides = shape::stride(outShapeInfo);

  auto runRange = [&](LongType s0, LongType s1) {
    using BufElem = typename std::conditional<std::is_same<T, bool>::value, uint8_t, T>::type;
    std::vector<BufElem> buf;
    if constexpr (!std::is_same<T, bool>::value) {
      buf.resize(static_cast<size_t>(len));
    }
    LongType coords[SD_MAX_RANK];

    for (LongType i = s0; i < s1; ++i) {
      NDArray* sub = listOfSubArrs.at(i);
      const LongType* subSi = sub->shapeInfo();
      const T* subPtr = sub->bufferAsT<T>();
      const bool subDenseC = pctIsDenseC_(subSi);

      T result;
      if constexpr (std::is_same<T, bool>::value) {
        LongType falseCount = 0;
        if (subDenseC) {
          for (LongType j = 0; j < len; ++j) falseCount += (!subPtr[j] ? 1 : 0);
        } else {
          const int subRank = shape::rank(subSi);
          const LongType* subShp = shape::shapeOf(subSi);
          const LongType* subStr = shape::stride(subSi);
          for (LongType j = 0; j < len; ++j) {
            INDEX2COORDS(j, subRank, subShp, coords);
            LongType off;
            COORDS2INDEX(subRank, subStr, coords, off);
            falseCount += (!subPtr[off] ? 1 : 0);
          }
        }
        result = (position >= falseCount);
      } else {
        if (subDenseC) {
          std::memcpy(buf.data(), subPtr, static_cast<size_t>(len) * sizeof(T));
        } else {
          const int subRank = shape::rank(subSi);
          const LongType* subShp = shape::shapeOf(subSi);
          const LongType* subStr = shape::stride(subSi);
          for (LongType j = 0; j < len; ++j) {
            INDEX2COORDS(j, subRank, subShp, coords);
            LongType off;
            COORDS2INDEX(subRank, subStr, coords, off);
            buf[static_cast<size_t>(j)] = subPtr[off];
          }
        }
        std::nth_element(buf.begin(), buf.begin() + static_cast<size_t>(position), buf.end());
        result = buf[static_cast<size_t>(position)];
      }

      if (outDenseC || outRank == 0) {
        outPtr[i] = result;
      } else {
        INDEX2COORDS(i, outRank, outShape, coords);
        LongType outOff;
        COORDS2INDEX(outRank, outStrides, coords, outOff);
        outPtr[outOff] = result;
      }
    }
  };

  const LongType totalWork = numSub * len;
  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  if (numSub <= 1 || totalWork < 4096 || maxMaster <= 1) {
    runRange(0, numSub);
    return;
  }
  const bool useWide = (totalWork >= 65536);
  const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
  const int nW = static_cast<int>(std::min<LongType>(
      numSub, std::min<LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
  if (nW >= 2) {
    struct SpinCtx {
      decltype(runRange)* fn;
      LongType total;
      int workers;
    } ctx{&runRange, numSub, nW};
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
  samediff::Threads::parallel_tad(func, 0, numSub);
}

void percentile(sd::LaunchContext* context, NDArray& input, NDArray& output, std::vector<LongType>& axises,
                const float q, const int interpolation) {
  BUILD_SINGLE_SELECTOR(input.dataType(), _percentile, (input, output, axises, q, interpolation), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void _percentile,
                      (NDArray& input, NDArray& output, std::vector<LongType>& axises, const float q,
                       const int interpolation),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif