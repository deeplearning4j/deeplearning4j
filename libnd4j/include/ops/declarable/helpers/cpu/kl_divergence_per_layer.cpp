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

//
// CPU implementation of per-layer KL divergence for adaptive quantization.
//
// For each row r of the (batch x dim) logit matrices:
//   P_r = softmax(ref_r  / temperature)
//   Q_r = softmax(quant_r / temperature)
//   kl_r = sum_c P_r[c] * log(P_r[c] / Q_r[c])
// output = mean(kl_r)
//

#include <ops/declarable/helpers/kl_divergence_per_layer.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>
#include <cmath>
#include <cstring>
#include <algorithm>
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
template <typename Fn>
void runKlDivRows_(LongType numRows, LongType dim, Fn&& fn) {
  if (numRows <= 0) return;
  if (numRows == 1 || numRows * dim <= 4096) {
    fn(0, numRows);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const LongType minRowChunk = std::max<LongType>(1, 4096 / std::max<LongType>(1, dim));
  const LongType byChunk = std::max<LongType>(1, (numRows + minRowChunk - 1) / minRowChunk);
  const int workers = static_cast<int>(std::min<LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, numRows);
    return;
  }
  struct Ctx {
    LongType numRows;
    int workers;
    Fn* fn;
  };
  Ctx ctx{numRows, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const LongType s = (static_cast<LongType>(tid) * c->numRows) / c->workers;
    const LongType e = (static_cast<LongType>(tid + 1) * c->numRows) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}

void loadRowAsDouble_(NDArray* arr, bool isDenseRowMajor, LongType offset, LongType dim, double* dst) {
  if (isDenseRowMajor) {
    switch (arr->dataType()) {
      case DataType::DOUBLE: {
        std::memcpy(dst, arr->bufferAsT<double>() + offset, static_cast<size_t>(dim) * sizeof(double));
        return;
      }
      case DataType::FLOAT32: {
        const float* p = arr->bufferAsT<float>() + offset;
        for (LongType c = 0; c < dim; ++c) dst[c] = static_cast<double>(p[c]);
        return;
      }
      case DataType::HALF: {
        const float16* p = arr->bufferAsT<float16>() + offset;
        for (LongType c = 0; c < dim; ++c) dst[c] = static_cast<double>(p[c]);
        return;
      }
      case DataType::BFLOAT16: {
        const bfloat16* p = arr->bufferAsT<bfloat16>() + offset;
        for (LongType c = 0; c < dim; ++c) dst[c] = static_cast<double>(p[c]);
        return;
      }
      default:
        break;
    }
  }
  for (LongType c = 0; c < dim; ++c) {
    dst[c] = arr->e<double>(offset + c);
  }
}

// Numerically-stable in-place log-softmax for a single row.
// Divides by temperature before computing softmax.
void logSoftmaxRowInPlace_(double* data, LongType dim, double temperature) {
  double maxVal = data[0] / temperature;
  for (LongType c = 1; c < dim; ++c) {
    const double v = data[c] / temperature;
    if (v > maxVal) maxVal = v;
  }
  double logSum = 0.0;
  for (LongType c = 0; c < dim; ++c) {
    data[c] = data[c] / temperature - maxVal;
    logSum += sd::math::sd_exp<double, double>(data[c]);
  }
  logSum = sd::math::sd_log<double, double>(logSum);
  for (LongType c = 0; c < dim; ++c) {
    data[c] -= logSum;
  }
}
}  // namespace

void klDivergencePerLayer(NDArray* referenceLogits,
                           NDArray* quantizedLogits,
                           NDArray* output,
                           double temperature,
                           LaunchContext* context) {

    // Flatten to 2D: [numRows, dim] — collapse all leading dimensions
    LongType dim = referenceLogits->sizeAt(referenceLogits->rankOf() - 1);
    LongType numRows = referenceLogits->lengthOf() / dim;

    if (temperature <= 0.0) temperature = 1.0;

    const bool refDenseC = shape::isDenseRowMajor(referenceLogits->shapeInfo());
    const bool quantDenseC = shape::isDenseRowMajor(quantizedLogits->shapeInfo());

    // One KL per row, each written by whichever thread computes that row; the rows are added up serially in row order
    // below, so the additions and their order -- and the mean -- are the same for every thread count.
    std::vector<double> rowKL(static_cast<size_t>(numRows), 0.0);
    if (numRows > 0 && dim > 0) {
      runKlDivRows_(numRows, dim, [&](LongType r0, LongType r1) {
        std::vector<double> logP(static_cast<size_t>(dim));
        std::vector<double> logQ(static_cast<size_t>(dim));
        double* pBuf = logP.data();
        double* qBuf = logQ.data();
        for (LongType r = r0; r < r1; ++r) {
          const LongType offset = r * dim;
          loadRowAsDouble_(referenceLogits, refDenseC, offset, dim, pBuf);
          loadRowAsDouble_(quantizedLogits, quantDenseC, offset, dim, qBuf);

          logSoftmaxRowInPlace_(pBuf, dim, temperature);
          logSoftmaxRowInPlace_(qBuf, dim, temperature);

          // KL(P||Q) = sum_c P_c * (log P_c - log Q_c)
          double kl = 0.0;
          for (LongType c = 0; c < dim; ++c) {
            const double p = sd::math::sd_exp<double, double>(pBuf[c]);
            if (p > 1e-12) {
              kl += p * (pBuf[c] - qBuf[c]);
            }
          }
          rowKL[static_cast<size_t>(r)] = kl;
        }
      });
    }

    double totalKL = 0.0;
    for (LongType r = 0; r < numRows; r++) totalKL += rowKL[static_cast<size_t>(r)];

    double meanKL = numRows > 0 ? totalKL / static_cast<double>(numRows) : 0.0;
    output->p(0, meanKL);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
