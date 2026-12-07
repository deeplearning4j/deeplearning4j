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
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_bincount)
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/weights.h>
#include <ops/op_types.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#include <vector>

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
static inline bool bcIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(const_cast<LongType*>(arr->shapeInfo()));
}
}  // namespace

template <typename T>
static void adjustWeights_(NDArray* input, NDArray* weights, NDArray* output) {
  using AccT = typename std::conditional<std::is_integral<T>::value, sd::WrappingArithmeticOf<LongType>,
                                         typename simdOps::AggregateType<T>::type>::type;
  const LongType bins = output->lengthOf();
  const LongType length = input->lengthOf();
  if (bins == 0) return;

  NDArray::preparePrimaryUse({output}, {input, weights});
  const auto values = input->bufferAsT<LongType>();
  const T* w = weights != nullptr ? weights->bufferAsT<T>() : nullptr;
  auto out = output->bufferAsT<T>();
  const bool denseIn = bcIsDenseC_(input);
  const bool denseW = (weights == nullptr) || bcIsDenseC_(weights);

  std::vector<AccT> sums(static_cast<size_t>(bins), static_cast<AccT>(0));
  AccT* sumsPtr = sums.data();

  if (denseIn && denseW) {
    if (w == nullptr && std::is_integral<T>::value && length >= 16384 && bins <= 65536) {
      const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
      const int physMax = std::min(16, envMax);
      const int cap = length <= 131072
                          ? std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()))
                          : std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
      const int workers = static_cast<int>(
          std::min<LongType>({static_cast<LongType>(cap), std::max<LongType>(2, length / 16384)}));
      if (workers > 1) {
        std::vector<AccT> partial(static_cast<size_t>(workers) * static_cast<size_t>(bins), static_cast<AccT>(0));
        struct BcCtx {
          const LongType* vals;
          AccT* partial;
          LongType len;
          LongType bins;
          int workers;
        } ctx{values, partial.data(), length, bins, workers};
        auto spinFn = +[](int taskId, void* raw) {
          const auto* c = static_cast<const BcCtx*>(raw);
          const LongType base = c->len / c->workers;
          const LongType rem = c->len % c->workers;
          const LongType st = taskId * base + (taskId < rem ? taskId : rem);
          const LongType en = st + base + (taskId < rem ? 1 : 0);
          AccT* local = c->partial + static_cast<size_t>(taskId) * static_cast<size_t>(c->bins);
          for (LongType i = st; i < en; ++i) {
            const LongType v = c->vals[i];
            if (v >= 0 && v < c->bins) local[v] += static_cast<AccT>(1);
          }
        };
        const bool ran = length <= 131072 ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                          : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
        if (ran) {
          for (int t = 0; t < workers; ++t) {
            const AccT* local = partial.data() + static_cast<size_t>(t) * static_cast<size_t>(bins);
            for (LongType b = 0; b < bins; ++b) sumsPtr[b] += local[b];
          }
        } else {
          for (LongType i = 0; i < length; ++i) {
            const LongType v = values[i];
            if (v >= 0 && v < bins) sumsPtr[v] += static_cast<AccT>(1);
          }
        }
      } else {
        for (LongType i = 0; i < length; ++i) {
          const LongType v = values[i];
          if (v >= 0 && v < bins) sumsPtr[v] += static_cast<AccT>(1);
        }
      }
    } else if (w != nullptr) {
      for (LongType i = 0; i < length; ++i) {
        const LongType v = values[i];
        if (v >= 0 && v < bins) sumsPtr[v] += static_cast<AccT>(w[i]);
      }
    } else {
      for (LongType i = 0; i < length; ++i) {
        const LongType v = values[i];
        if (v >= 0 && v < bins) sumsPtr[v] += static_cast<AccT>(1);
      }
    }
  } else {
    const LongType rank = input->rankOf();
    const LongType* shape = input->shapeOf();
    const LongType* valueStrides = input->stridesOf();
    const LongType* weightStrides = weights != nullptr ? weights->stridesOf() : nullptr;
    LongType coords[SD_MAX_RANK];
    for (LongType i = 0; i < length; ++i) {
      INDEX2COORDS(i, rank, shape, coords);
      LongType valueOffset;
      COORDS2INDEX(rank, valueStrides, coords, valueOffset);
      const LongType v = values[valueOffset];
      if (v < 0 || v >= bins) continue;
      if (w != nullptr) {
        LongType weightOffset;
        COORDS2INDEX(rank, weightStrides, coords, weightOffset);
        sumsPtr[v] += static_cast<AccT>(w[weightOffset]);
      } else {
        sumsPtr[v] += static_cast<AccT>(1);
      }
    }
  }

  const LongType outStride = output->strideAt(0);
  if (outStride == 1) {
    for (LongType b = 0; b < bins; ++b) out[b] = static_cast<T>(sumsPtr[b]);
  } else {
    for (LongType b = 0; b < bins; ++b) out[b * outStride] = static_cast<T>(sumsPtr[b]);
  }
  NDArray::registerPrimaryUse({output}, {input, weights});
}

void adjustWeights(sd::LaunchContext* context, NDArray* input, NDArray* weights, NDArray* output, int minLength,
                   int maxLength) {
  BUILD_SINGLE_SELECTOR(output->dataType(), adjustWeights_, (input, weights, output), SD_NUMERIC_TYPES);
}

BUILD_SINGLE_TEMPLATE(void adjustWeights_, (NDArray * input, NDArray* weights, NDArray* output), SD_NUMERIC_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
