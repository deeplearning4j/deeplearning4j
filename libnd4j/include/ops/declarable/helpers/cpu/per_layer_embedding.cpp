/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/helpers/per_layer_embedding.h>
#include <execution/Threads.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstring>
#include <type_traits>

#if NOT_EXCLUDED(OP_per_layer_embedding)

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
template <typename Fn>
static void pleRunSpinOrParallel_(LongType workItems, LongType totalElems, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalElems <= 8192) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

static SD_INLINE bool tokenRowInRange(const LongType v, const LongType vocabSize) {
  return v >= 0 && v < vocabSize;
}

template <typename T, typename I>
static void perLayerEmbedding_(NDArray* hiddenStates,
                                NDArray* pleWeight,
                                NDArray* tokenIds,
                                NDArray* output,
                                double scale) {
  const LongType batch = hiddenStates->sizeAt(0);
  const LongType seqLen = hiddenStates->sizeAt(1);
  const LongType hiddenDim = hiddenStates->sizeAt(2);
  const LongType vocabSize = pleWeight->sizeAt(0);

  const LongType totalPositions = batch * seqLen;
  if (totalPositions == 0 || hiddenDim == 0) return;

  const T* hiddenBuf = hiddenStates->bufferAsT<T>();
  const T* pleBuf = pleWeight->bufferAsT<T>();
  const I* tokenBuf = tokenIds->bufferAsT<I>();
  T* outBuf = output->bufferAsT<T>();

  const LongType hiddenStride0 = hiddenStates->strideAt(0);
  const LongType hiddenStride1 = hiddenStates->strideAt(1);
  const LongType hiddenStride2 = hiddenStates->strideAt(2);

  const LongType pleStride0 = pleWeight->strideAt(0);
  const LongType pleStride1 = pleWeight->strideAt(1);

  const LongType tokenStride0 = tokenIds->strideAt(0);
  const LongType tokenStride1 = tokenIds->strideAt(1);

  const LongType outStride0 = output->strideAt(0);
  const LongType outStride1 = output->strideAt(1);
  const LongType outStride2 = output->strideAt(2);

  const T scaleT = static_cast<T>(scale);
  const bool unitInner = (hiddenStride2 == 1 && pleStride1 == 1 && outStride2 == 1);

  if (totalPositions == 1 && unitInner) {
    const LongType rawTokenId = static_cast<LongType>(tokenBuf[0]);
    if (tokenRowInRange(rawTokenId, vocabSize)) {
      const T* pleRow = pleBuf + rawTokenId * pleStride0;
      pleRunSpinOrParallel_(hiddenDim, hiddenDim, [=](LongType start, LongType stop) {
        PRAGMA_OMP_SIMD
        for (LongType d = start; d < stop; ++d) {
          outBuf[d] = hiddenBuf[d] + pleRow[d] * scaleT;
        }
      });
    } else if (outBuf != hiddenBuf) {
      std::memcpy(outBuf, hiddenBuf, static_cast<size_t>(hiddenDim) * sizeof(T));
    }
    return;
  }

  pleRunSpinOrParallel_(totalPositions, totalPositions * hiddenDim, [=](LongType start, LongType stop) {
    for (LongType pos = start; pos < stop; ++pos) {
      const LongType b = pos / seqLen;
      const LongType s = pos % seqLen;

      const LongType rawTokenId = static_cast<LongType>(tokenBuf[b * tokenStride0 + s * tokenStride1]);
      const T* hRow = hiddenBuf + b * hiddenStride0 + s * hiddenStride1;
      T* oRow = outBuf + b * outStride0 + s * outStride1;

      if (tokenRowInRange(rawTokenId, vocabSize)) {
        const T* pRow = pleBuf + rawTokenId * pleStride0;
        if (unitInner) {
          PRAGMA_OMP_SIMD
          for (LongType d = 0; d < hiddenDim; ++d) oRow[d] = hRow[d] + pRow[d] * scaleT;
        } else {
          for (LongType d = 0; d < hiddenDim; ++d) {
            oRow[d * outStride2] = hRow[d * hiddenStride2] + pRow[d * pleStride1] * scaleT;
          }
        }
      } else {
        if (unitInner) {
          if (oRow != hRow) std::memcpy(oRow, hRow, static_cast<size_t>(hiddenDim) * sizeof(T));
        } else {
          for (LongType d = 0; d < hiddenDim; ++d) oRow[d * outStride2] = hRow[d * hiddenStride2];
        }
      }
    }
  });
}

void perLayerEmbedding(LaunchContext* context,
                        NDArray* hiddenStates,
                        NDArray* pleWeight,
                        NDArray* tokenIds,
                        NDArray* output,
                        double scale) {
  NDArray::preparePrimaryUse({output}, {hiddenStates, pleWeight, tokenIds});
  BUILD_DOUBLE_SELECTOR(hiddenStates->dataType(), tokenIds->dataType(), perLayerEmbedding_,
                        (hiddenStates, pleWeight, tokenIds, output, scale),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);
  NDArray::registerPrimaryUse({output}, {hiddenStates, pleWeight, tokenIds});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
