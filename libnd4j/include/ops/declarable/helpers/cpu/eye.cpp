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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <helpers/Loops.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_eye)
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
void eyeRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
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
static void eye_(NDArray& output) {
  const int rank = output.rankOf();
  const int batchRank = rank - 2;
  const sd::LongType rows = output.sizeAt(rank - 2);
  const sd::LongType cols = output.sizeAt(rank - 1);
  const auto diagLen = sd::math::sd_min(rows, cols);
  const auto* strides = shape::stride(output.shapeInfo());
  const sd::LongType outLen = output.lengthOf();

  const bool denseC = shape::strideDescendingCAscendingF(output.shapeInfo()) &&
                      (rank <= 1 || output.ordering() == 'c');
  T* buffer = output.bufferAsT<T>();
  const T zero = static_cast<T>(0);
  const T one = static_cast<T>(1);

  if (denseC) {
    eyeRunSpinOrParallel_(outLen, static_cast<size_t>(outLen) * sizeof(T), [=](sd::LongType start, sd::LongType stop) {
      std::fill_n(buffer + start, stop - start, zero);
    });
  } else {
    output.nullify();
  }
  if (diagLen <= 0) {
    output.tickWriteHost();
    output.syncToDevice();
    return;
  }

  const sd::LongType diagStep = strides[rank - 2] + strides[rank - 1];
  if (batchRank <= 0) {
    for (sd::LongType i = 0; i < diagLen; ++i) {
      buffer[i * diagStep] = one;
    }
    output.tickWriteHost();
    output.syncToDevice();
    return;
  }

  sd::LongType batchShape[SD_MAX_RANK];
  sd::LongType batchCount = 1;
  for (int d = 0; d < batchRank; ++d) {
    batchShape[d] = output.sizeAt(d);
    batchCount *= batchShape[d];
  }
  const size_t diagBytes = static_cast<size_t>(batchCount * diagLen) * sizeof(T);

  if (denseC) {
    const sd::LongType matSize = rows * cols;
    eyeRunSpinOrParallel_(batchCount, diagBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType b = start; b < stop; ++b) {
        T* mat = buffer + b * matSize;
        for (sd::LongType i = 0; i < diagLen; ++i) {
          mat[i * diagStep] = one;
        }
      }
    });
  } else {
    eyeRunSpinOrParallel_(batchCount, diagBytes, [=](sd::LongType start, sd::LongType stop) {
      sd::LongType batchCoords[SD_MAX_RANK];
      for (sd::LongType batch = start; batch < stop; ++batch) {
        INDEX2COORDS(batch, batchRank, batchShape, batchCoords);
        sd::LongType batchOffset = 0;
        for (int d = 0; d < batchRank; ++d) {
          batchOffset += batchCoords[d] * strides[d];
        }
        for (sd::LongType i = 0; i < diagLen; ++i) {
          buffer[batchOffset + i * diagStep] = one;
        }
      }
    });
  }
  output.tickWriteHost();
  output.syncToDevice();
}

void eye(sd::LaunchContext* context, NDArray& output) {
  BUILD_SINGLE_SELECTOR(output.dataType(), eye_, (output), SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
