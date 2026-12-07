/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
//  @author George A. Shulinok <sgazeos@gmail.com>
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/qr.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_qr)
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
static void qrRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 8192) {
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
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}
}  // namespace

// Modified Gram-Schmidt QR decomposition
template <typename T>
void qrSingle(NDArray* matrix, NDArray* Q, NDArray* R, bool const fullMatricies) {
  const sd::LongType M = matrix->sizeAt(-2);
  const sd::LongType N = matrix->sizeAt(-1);
  const sd::LongType K = std::min(M, N);

  const T* mBuf = matrix->bufferAsT<T>();
  const sd::LongType mS0 = matrix->strideAt(0);
  const sd::LongType mS1 = matrix->strideAt(1);
  T* qBuf = Q->bufferAsT<T>();
  const sd::LongType qS0 = Q->strideAt(0);
  const sd::LongType qS1 = Q->strideAt(1);
  T* rBuf = R->bufferAsT<T>();
  const sd::LongType rS0 = R->strideAt(0);
  const sd::LongType rS1 = R->strideAt(1);

  // Column-major local work copy [N x M] makes every column contiguous in L1 cache!
  std::vector<T> workCols(static_cast<size_t>(N * M));
  for (sd::LongType j = 0; j < N; ++j) {
    T* colJ = workCols.data() + j * M;
    const sd::LongType jOff = j * mS1;
    for (sd::LongType i = 0; i < M; ++i) colJ[i] = mBuf[i * mS0 + jOff];
  }
  std::vector<T> qCol(static_cast<size_t>(M));

  // Modified Gram-Schmidt (exact ascending i summation order)
  for (sd::LongType j = 0; j < K; ++j) {
    const T* wColJ = workCols.data() + j * M;
    T norm = T(0);
    for (sd::LongType i = 0; i < M; ++i) norm += wColJ[i] * wColJ[i];
    norm = math::sd_sqrt<T, T>(norm);

    if (norm < T(1e-10)) {
      const sd::LongType qJOff = j * qS1;
      for (sd::LongType i = 0; i < M; ++i) qBuf[i * qS0 + qJOff] = T(0);
      T* rRowJ = rBuf + j * rS0;
      for (sd::LongType k = j; k < N; ++k) rRowJ[k * rS1] = T(0);
      continue;
    }

    const sd::LongType qJOff = j * qS1;
    for (sd::LongType i = 0; i < M; ++i) {
      const T qv = wColJ[i] / norm;
      qCol[static_cast<size_t>(i)] = qv;
      qBuf[i * qS0 + qJOff] = qv;
    }

    T* rRowJ = rBuf + j * rS0;
    rRowJ[j * rS1] = norm;
    const T* qColPtr = qCol.data();

    for (sd::LongType k = j + 1; k < N; ++k) {
      T* wColK = workCols.data() + k * M;
      T dot = T(0);
      for (sd::LongType i = 0; i < M; ++i) dot += qColPtr[i] * wColK[i];
      rRowJ[k * rS1] = dot;

      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < M; ++i) wColK[i] -= dot * qColPtr[i];
    }
  }

  if (fullMatricies && M > N) {
    for (sd::LongType j = K; j < M; ++j) {
      const sd::LongType qJOff = j * qS1;
      for (sd::LongType i = 0; i < M; ++i) {
        qBuf[i * qS0 + qJOff] = (i == j) ? T(1) : T(0);
      }
    }
  }
}

template <typename T>
void qr_(NDArray * input, NDArray* outputQ, NDArray* outputR, bool const fullMatricies) {
  if (input->rankOf() == 2) {
    qrSingle<T>(input, outputQ, outputR, fullMatricies);
    return;
  }

  const sd::LongType lastDim = input->rankOf() - 1;
  const sd::LongType preLastDim = input->rankOf() - 2;
  ResultSet listOutQ(outputQ->allTensorsAlongDimension({(int)preLastDim, (int)lastDim}));
  ResultSet listOutR(outputR->allTensorsAlongDimension({(int)preLastDim, (int)lastDim}));
  ResultSet listInput(input->allTensorsAlongDimension({(int)preLastDim, (int)lastDim}));
  const sd::LongType batchCount = static_cast<sd::LongType>(listOutQ.size());
  const sd::LongType M = input->sizeAt(-2);
  const sd::LongType N = input->sizeAt(-1);
  const sd::LongType opsPerMat = std::max<sd::LongType>(1, M * N * std::min(M, N));
  qrRunSpinOrParallel_(batchCount, batchCount * opsPerMat, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType batch = start; batch < stop; ++batch) {
      qrSingle<T>(listInput.at(batch), listOutQ.at(batch), listOutR.at(batch), fullMatricies);
    }
  });
}

void qr(sd::LaunchContext* context, NDArray * input, NDArray* outputQ, NDArray* outputR,
        bool const fullMatricies) {
  BUILD_SINGLE_SELECTOR(input->dataType(), qr_, (input, outputQ, outputR, fullMatricies), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
