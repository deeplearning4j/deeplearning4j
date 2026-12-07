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
// Created by GS <sgazeos@gmail.com> on 3/21/2018.
//
#include <algorithm>
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <ops/declarable/helpers/matrix_diag_part.h>
#include <system/Environment.h>
#if NOT_EXCLUDED(OP_matrix_diag_part)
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
void runMatDiagPart_(sd::LongType batch, sd::LongType diagLen, Fn&& fn) {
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
// Returns a batched matrix tensor with new batched diagonal values.
// for detailed explanations please take a look on web page:
// https://www.tensorflow.org/api_docs/python/tf/matrix_set_diag
template <typename T>
static sd::Status _matrixDiagPart(NDArray* input, NDArray* output) {
  const int inRank = input->rankOf();
  const int outRank = output->rankOf();
  const sd::LongType rows = input->sizeAt(-2);
  const sd::LongType cols = input->sizeAt(-1);
  const sd::LongType lastDimension = sd::math::sd_min(rows, cols);

  if (inRank >= 2 && outRank == inRank - 1 && input->dataType() == output->dataType() &&
      output->sizeAt(-1) == lastDimension &&
      shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo())) {
    bool batchMatch = true;
    sd::LongType batchCount = 1;
    for (int d = 0; d < outRank - 1; ++d) {
      if (input->sizeAt(d) != output->sizeAt(d)) {
        batchMatch = false;
        break;
      }
      batchCount *= input->sizeAt(d);
    }
    if (batchMatch) {
      const T* x = input->bufferAsT<T>();
      T* z = output->bufferAsT<T>();
      const sd::LongType matStride = rows * cols;
      const sd::LongType diagStride = cols + 1;
      runMatDiagPart_(batchCount, lastDimension, [&](sd::LongType b0, sd::LongType b1) {
        for (sd::LongType b = b0; b < b1; ++b) {
          const T* mat = x + b * matStride;
          T* dst = z + b * lastDimension;
          for (sd::LongType j = 0; j < lastDimension; ++j) {
            dst[j] = mat[j * diagStride];
          }
        }
      });
      return sd::Status::OK;
    }
  }

  auto listOut = output->allTensorsAlongDimension({outRank - 1});
  auto listDiag = input->allTensorsAlongDimension({inRank - 2, inRank - 1});

  if (listOut.size() != listDiag.size()) {
    sd_printf("matrix_diag_part: Input matrix has wrong shape.", "");
    return sd::Status::VALIDATION;
  }
  sd::LongType lO = listOut.size();

  runMatDiagPart_(lO, lastDimension, [&](sd::LongType b0, sd::LongType b1) {
    for (sd::LongType i = b0; i < b1; ++i)
      for (sd::LongType j = 0; j < lastDimension; ++j) listOut.at(i)->p(j, listDiag.at(i)->e<T>(j, j));
  });

  return sd::Status::OK;
}

sd::Status matrixDiagPart(sd::LaunchContext* context, NDArray* input, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return _matrixDiagPart, (input, output), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( sd::Status _matrixDiagPart, (NDArray* input, NDArray* output), SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif