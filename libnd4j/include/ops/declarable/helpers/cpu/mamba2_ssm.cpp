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
// Mamba-2 SSD recurrence — CPU implementation
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/mamba2_ssm.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <type_traits>
#include <vector>

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

// The recurrence runs in the DOUBLE_OR_FLOAT32 accumulator over the storage T
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/mamba2_ssm.cu takes: the working state is
// carried across the timesteps in the accumulator (float for HALF and BFLOAT16) and every output element is
// rounded to T once, the state when it is written to stateOut.
template <typename T>
static void mamba2Ssm_(LaunchContext* context,
                       NDArray* x, NDArray* A, NDArray* B, NDArray* C,
                       NDArray* dt, NDArray* D, NDArray* stateIn,
                       NDArray* y, NDArray* stateOut,
                       int H, int P, int N) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const LongType Batch = x->sizeAt(0);
  const LongType L     = x->sizeAt(1);

  const T* xBuf  = x->bufferAsT<T>();
  const T* aBuf  = A->bufferAsT<T>();
  const T* bBuf  = B->bufferAsT<T>();
  const T* cBuf  = C->bufferAsT<T>();
  const T* dtBuf = dt->bufferAsT<T>();
  T* yBuf        = y->bufferAsT<T>();
  T* soBuf       = stateOut->bufferAsT<T>();

  // x strides: [B, L, D]
  const auto xS0 = x->strideAt(0), xS1 = x->strideAt(1), xS2 = x->strideAt(2);
  // A strides: [H]
  const auto aS0 = A->strideAt(0);
  // B strides: [B, L, N]
  const auto bS0 = B->strideAt(0), bS1 = B->strideAt(1), bS2 = B->strideAt(2);
  // C strides: [B, L, N]
  const auto cS0 = C->strideAt(0), cS1 = C->strideAt(1), cS2 = C->strideAt(2);
  // dt strides: [B, L, H]
  const auto dtS0 = dt->strideAt(0), dtS1 = dt->strideAt(1), dtS2 = dt->strideAt(2);
  // y strides: [B, L, D]
  const auto yS0 = y->strideAt(0), yS1 = y->strideAt(1), yS2 = y->strideAt(2);
  // stateOut strides: [B, H, N, P]
  const auto soS0 = stateOut->strideAt(0), soS1 = stateOut->strideAt(1);
  const auto soS2 = stateOut->strideAt(2), soS3 = stateOut->strideAt(3);

  // D (skip connection) — optional
  const T* dBuf = nullptr;
  LongType dS0 = 0;
  if (D != nullptr) {
    dBuf = D->bufferAsT<T>();
    dS0 = D->strideAt(0);
  }

  // stateIn — optional
  const T* siBuf = nullptr;
  LongType siS0 = 0, siS1 = 0, siS2 = 0, siS3 = 0;
  if (stateIn != nullptr) {
    siBuf = stateIn->bufferAsT<T>();
    siS0 = stateIn->strideAt(0);
    siS1 = stateIn->strideAt(1);
    siS2 = stateIn->strideAt(2);
    siS3 = stateIn->strideAt(3);
  }

  const LongType totalHeads = Batch * H;
  if (totalHeads <= 0) return;

  // Each (b, h) head is completely independent across all timesteps t = 0..L-1.
  // Parallelizing over (b, h) outside the timestep loop eliminates L thread barriers and
  // keeps each head's [N, P] state L1/L2-resident with bit-identical arithmetic.
  auto runRange = [&](LongType bh0, LongType bh1) {
    std::vector<AccT> headState(static_cast<size_t>(N) * static_cast<size_t>(P));
    AccT* sPtr = headState.data();
    for (LongType bh = bh0; bh < bh1; ++bh) {
      const LongType b = bh / H;
      const LongType h = bh % H;
      const AccT logA = static_cast<AccT>(aBuf[h * aS0]);
      const AccT dVal = (dBuf != nullptr) ? static_cast<AccT>(dBuf[h * dS0]) : static_cast<AccT>(0);

      if (siBuf != nullptr) {
        const LongType siBase = b * siS0 + h * siS1;
        for (LongType n = 0; n < N; ++n) {
          for (LongType p = 0; p < P; ++p) {
            sPtr[n * P + p] = static_cast<AccT>(siBuf[siBase + n * siS2 + p * siS3]);
          }
        }
      } else {
        std::fill(headState.begin(), headState.end(), static_cast<AccT>(0));
      }

      for (LongType t = 0; t < L; ++t) {
        const AccT dtVal = static_cast<AccT>(dtBuf[b * dtS0 + t * dtS1 + h * dtS2]);
        const AccT aBar = sd::math::sd_exp<AccT, AccT>(logA * dtVal);

        // State update: for each (n, p)
        //   state[n,p] = aBar * state[n,p] + B[b,t,n] * dt * x[b,t,h*P+p]
        for (LongType n = 0; n < N; ++n) {
          const AccT bVal = static_cast<AccT>(bBuf[b * bS0 + t * bS1 + n * bS2]);
          const AccT bDt = bVal * dtVal;
          for (LongType p = 0; p < P; ++p) {
            const AccT xVal = static_cast<AccT>(xBuf[b * xS0 + t * xS1 + (h * P + p) * xS2]);
            sPtr[n * P + p] = aBar * sPtr[n * P + p] + bDt * xVal;
          }
        }

        // Output: y[b,t,h*P+p] = sum_n(C[b,t,n] * state[n,p])
        for (LongType p = 0; p < P; ++p) {
          AccT yVal = static_cast<AccT>(0);
          for (LongType n = 0; n < N; ++n) {
            const AccT cVal = static_cast<AccT>(cBuf[b * cS0 + t * cS1 + n * cS2]);
            yVal += cVal * sPtr[n * P + p];
          }
          if (dBuf != nullptr) {
            const AccT xVal = static_cast<AccT>(xBuf[b * xS0 + t * xS1 + (h * P + p) * xS2]);
            yVal += dVal * xVal;
          }
          yBuf[b * yS0 + t * yS1 + (h * P + p) * yS2] = static_cast<T>(yVal);
        }
      }

      const LongType soBase = b * soS0 + h * soS1;
      for (LongType n = 0; n < N; ++n) {
        for (LongType p = 0; p < P; ++p) {
          soBuf[soBase + n * soS2 + p * soS3] = static_cast<T>(sPtr[n * P + p]);
        }
      }
    }
  };

  const LongType workOps = totalHeads * std::max<LongType>(1, L) * N * P;
  if (totalHeads == 1 || workOps < 4096) {
    runRange(0, totalHeads);
    return;
  }
  const LongType physMax = std::min<LongType>(
      16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const bool useWide = (L >= 8 && workOps > 65536);
  const int nW = static_cast<int>(std::min<LongType>(
      totalHeads, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                          : std::min<LongType>(8, physMax)));
  if (nW >= 2) {
    struct SpinCtx {
      decltype(runRange)* fn;
      LongType total;
      int workers;
    } ctx{&runRange, totalHeads, nW};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
      const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
  samediff::Threads::parallel_tad(func, 0, totalHeads, 1, std::min<LongType>(totalHeads, physMax));
}

void mamba2Ssm(LaunchContext* context,
               NDArray* x, NDArray* A, NDArray* B, NDArray* C,
               NDArray* dt, NDArray* D, NDArray* stateIn,
               NDArray* y, NDArray* stateOut,
               int numHeads, int headDim, int stateDim) {
  NDArray::preparePrimaryUse({y, stateOut}, {x, A, B, C, dt});
  if (D != nullptr) NDArray::preparePrimaryUse({}, {D});
  if (stateIn != nullptr) NDArray::preparePrimaryUse({}, {stateIn});

  BUILD_SINGLE_SELECTOR(x->dataType(), mamba2Ssm_,
      (context, x, A, B, C, dt, D, stateIn, y, stateOut, numHeads, headDim, stateDim),
      SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({y, stateOut}, {x, A, B, C, dt});
  if (D != nullptr) NDArray::registerPrimaryUse({}, {D});
  if (stateIn != nullptr) NDArray::registerPrimaryUse({}, {stateIn});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
