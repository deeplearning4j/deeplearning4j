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
// @author Yurii Shyrma, created on 21.09.2018
// @author raver119@gmail.com
//
// CPU implementation of ismax helper
//

#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/ismax.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <algorithm>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool ismaxIsDenseC_(const LongType* shapeInfo) {
  if (shape::order(shapeInfo) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) return false;
  const int rank = shape::rank(shapeInfo);
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
inline void ismaxRunSpinOrParallel_(LongType numTads, Fn&& fn) {
  if (numTads <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (numTads < 4096 || physMax <= 1) {
    fn(0, numTads);
    return;
  }
  struct SpinCtx {
    Fn* fn;
    LongType total;
    int workers;
  };
  auto spinFn = [](int tid, void* raw) {
    auto* c = static_cast<SpinCtx*>(raw);
    const LongType s = (c->total * tid) / c->workers;
    const LongType e = (c->total * (tid + 1)) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  if (numTads < 65536) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {numTads, static_cast<LongType>(cap), std::max<LongType>(2, numTads / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numTads, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {numTads, static_cast<LongType>(cap), std::max<LongType>(2, numTads / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numTads, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, numTads, 1, std::min<LongType>(numTads, physMax));
}
}  // namespace

template <typename T>
static void ismax_(LaunchContext* context, NDArray* input, NDArray* output,
                   const std::vector<LongType>& dimensions) {
    if (dimensions.size() == 0 || (dimensions.size() == 1 && dimensions[0] == sd::DataTypeUtils::max<int>())) {
        std::vector<LongType> emptyDims;
        auto indexMax = input->applyIndexReduce(indexreduce::IndexMax, &emptyDims);
        auto targetIdx = indexMax->e<LongType>(0);
        delete indexMax;

        output->nullify();
        output->p(targetIdx, static_cast<T>(1));
    } else {
        std::vector<LongType> axes(dimensions);
        shape::checkDimensions(input->rankOf(), &axes);

        auto indexMaxArr = input->applyIndexReduce(indexreduce::IndexMax, &axes);
        output->nullify();

        auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), axes.data(), axes.size());
        auto zTadShapeInfo = packZ->primaryShapeInfo();
        auto zTadOffsets = packZ->primaryOffsets();

        const LongType numTads = packZ->numberOfTads();
        const LongType tadLen = shape::length(zTadShapeInfo);
        const int tadRank = shape::rank(zTadShapeInfo);
        const LongType* tadShape = shape::shapeOf(zTadShapeInfo);
        const LongType* tadStride = shape::stride(zTadShapeInfo);
        const bool denseIdx = indexMaxArr->dataType() == DataType::INT64 && ismaxIsDenseC_(indexMaxArr->shapeInfo());
        const LongType* idxPtr = denseIdx ? indexMaxArr->bufferAsT<LongType>() : nullptr;
        const bool denseTad = ismaxIsDenseC_(zTadShapeInfo);
        const bool rank1Tad = (tadRank == 1);
        const LongType rank1Stride = rank1Tad ? tadStride[0] : 1;

        T* zBuffer = output->bufferAsT<T>();
        const T oneVal = static_cast<T>(1);

        if (denseIdx && denseTad) {
            ismaxRunSpinOrParallel_(numTads, [=](LongType start, LongType stop) {
                for (LongType t = start; t < stop; ++t) {
                    const LongType maxIdx = idxPtr[t];
                    if (maxIdx >= 0 && maxIdx < tadLen) zBuffer[zTadOffsets[t] + maxIdx] = oneVal;
                }
            });
        } else if (denseIdx && rank1Tad) {
            ismaxRunSpinOrParallel_(numTads, [=](LongType start, LongType stop) {
                for (LongType t = start; t < stop; ++t) {
                    const LongType maxIdx = idxPtr[t];
                    if (maxIdx >= 0 && maxIdx < tadLen) zBuffer[zTadOffsets[t] + maxIdx * rank1Stride] = oneVal;
                }
            });
        } else {
            ismaxRunSpinOrParallel_(numTads, [=](LongType start, LongType stop) {
                sd::LongType coords[SD_MAX_RANK];
                for (LongType t = start; t < stop; ++t) {
                    const LongType maxIdx = denseIdx ? idxPtr[t] : indexMaxArr->e<LongType>(t);
                    if (maxIdx >= 0 && maxIdx < tadLen) {
                        sd::LongType zOffset;
                        INDEX2COORDS(maxIdx, tadRank, tadShape, coords);
                        COORDS2INDEX(tadRank, tadStride, coords, zOffset);
                        zBuffer[zTadOffsets[t] + zOffset] = oneVal;
                    }
                }
            });
        }

        delete indexMaxArr;
    }
}

void ismax(LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>& dimensions) {
    NDArray::prepareSpecialUse({output}, {input});

    // Dispatch on output datatype so that the template T matches the output element type.
    // The output is whatever the caller supplies from {ALL_FLOATS, ALL_INTS, BOOL} (the descriptor of
    // ismax); the shape function's BOOL is only the framework-allocated default. T therefore is the
    // output element type and the one-hot is written as T(1). Using input->dataType() here caused
    // ismax_<double> to be selected when the input was DOUBLE and the output BOOL, which then did
    // output->bufferAsT<double>() on a BOOL buffer and wrote 8-byte double values into 1-byte bool slots.
    BUILD_SINGLE_SELECTOR(output->dataType(), ismax_, (context, input, output, dimensions), SD_COMMON_TYPES);

    NDArray::registerSpecialUse({output}, {input});
}

BUILD_SINGLE_TEMPLATE(void ismax_,
                      (sd::LaunchContext* context, NDArray* input, NDArray* output,
                       const std::vector<sd::LongType>& dimensions),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
