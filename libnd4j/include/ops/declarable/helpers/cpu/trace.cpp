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

#include <algorithm>
#include <helpers/Loops.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>
#if NOT_EXCLUDED(OP_trace)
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
void runTraceBatches_(sd::LongType batch, sd::LongType diagLen, Fn&& fn) {
  if (batch <= 0) return;
  if (batch == 1 || batch * diagLen <= 4096) {
    fn(0, batch);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType minChunk = std::max<sd::LongType>(1, 4096 / std::max<sd::LongType>(1, diagLen));
  const sd::LongType byChunk = std::max<sd::LongType>(1, (batch + minChunk - 1) / minChunk);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, batch);
    return;
  }
  struct Ctx {
    sd::LongType batch;
    int workers;
    Fn* fn;
  };
  Ctx ctx{batch, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->batch) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->batch) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void trace_(NDArray& input, NDArray& output) {
  const int inRank = input.rankOf();

  // For rank-2 input, there is exactly one matrix: the input itself.
  // allTensorsAlongDimension({0,1}) on a 2D array incorrectly returns N
  // scalar TADs (one per element) because evalDimsToExclude returns an empty
  // set when all dimensions are specified.  Handle rank-2 directly.
  if (inRank == 2) {
    if (input.dataType() == output.dataType() &&
        shape::isDenseRowMajor(input.shapeInfo()) && shape::isDenseRowMajor(output.shapeInfo())) {
      const sd::LongType rows = input.sizeAt(0);
      const sd::LongType cols = input.sizeAt(1);
      const sd::LongType diagLen = std::min(rows, cols);
      const sd::LongType diagStride = cols + 1;
      const T* x = input.bufferAsT<T>();
      double sum = 0.0;
      for (sd::LongType j = 0; j < diagLen; ++j) {
        sum += static_cast<double>(x[j * diagStride]);
      }
      output.bufferAsT<T>()[0] = static_cast<T>(sum);
      return;
    }
    output.p(0, input.getTrace());
    return;
  }

  if (inRank > 2 && input.dataType() == output.dataType() &&
      shape::isDenseRowMajor(input.shapeInfo()) && shape::isDenseRowMajor(output.shapeInfo())) {
    const sd::LongType rows = input.sizeAt(inRank - 2);
    const sd::LongType cols = input.sizeAt(inRank - 1);
    const sd::LongType diagLen = std::min(rows, cols);
    const sd::LongType matStride = rows * cols;
    const sd::LongType diagStride = cols + 1;
    const sd::LongType batchCount = output.lengthOf();
    if (matStride * batchCount == input.lengthOf()) {
      const T* x = input.bufferAsT<T>();
      T* z = output.bufferAsT<T>();
      runTraceBatches_(batchCount, diagLen, [&](sd::LongType b0, sd::LongType b1) {
        for (sd::LongType b = b0; b < b1; ++b) {
          const T* mat = x + b * matStride;
          double sum = 0.0;
          for (sd::LongType j = 0; j < diagLen; ++j) {
            sum += static_cast<double>(mat[j * diagStride]);
          }
          z[b] = static_cast<T>(sum);
        }
      });
      return;
    }
  }

  // For rank > 2, allTensorsAlongDimension({inRank-2, inRank-1}) returns one
  // [M x N] sub-array per batch index — each sub-array is a 2D matrix slice.
  auto setOfSubArrs = input.allTensorsAlongDimension({inRank - 2, inRank - 1});
  const sd::LongType diagLen = std::min(input.sizeAt(inRank - 2), input.sizeAt(inRank - 1));
  runTraceBatches_(setOfSubArrs.size(), diagLen, [&](sd::LongType b0, sd::LongType b1) {
    for (sd::LongType i = b0; i < b1; ++i) output.p(i, setOfSubArrs.at(i)->getTrace());
  });
}

void trace(sd::LaunchContext* context, NDArray& input, NDArray& output) {
  BUILD_SINGLE_SELECTOR(input.dataType(), trace_, (input, output), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif