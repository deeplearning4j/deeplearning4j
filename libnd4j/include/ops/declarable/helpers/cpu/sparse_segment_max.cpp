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
// csr_segment_max / csr_segment_max_bp — CPU implementation.
//
// Forward — outer loop over rows i, inner loop over features f:
//   For each (i, f): iterate neighbors k in [rowPtr[i], rowPtr[i+1]);
//     take max of X[colIdx[k], f].
//   Empty row → 0 in out[i, f].
//   X and out are accessed stride-aware (arbitrary layout from SameDiff).
//
// Backward — outer loop over (i, f):
//   Recompute argmax k*; accumulate gradOut[i, f] into dX[colIdx[k*], f].
//   CPU is sequential so no atomics needed here; dX is zeroed via
//   std::memset before the loop.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/sparse_segment_max.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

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
static void segMaxRunSpinOrParallel_(LongType items, LongType totalWork, Fn&& fn) {
  if (items <= 0) return;
  if (items <= 1 || totalWork < 8192) {
    fn(0, items);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  if (physMax <= 1) {
    fn(0, items);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType s = tid * base + (tid < rem ? tid : rem);
    const LongType e = s + base + (tid < rem ? 1 : 0);
    if (s < e) (*c->fn)(s, e);
  };
  if (totalWork < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {items, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, items, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {items, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, items, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, items, 1, std::min<LongType>(items, physMax));
}
}  // namespace

// ────────────────────────────────────────────────────────────────────────────
// Forward
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static void csrSegmentMax_(NDArray& colIdx, NDArray& rowPtr, NDArray& xArr,
                            NDArray& out, sd::LongType rows) {
  const I* ciBuf  = colIdx.bufferAsT<I>();
  const I* rpBuf  = rowPtr.bufferAsT<I>();
  const X* xBuf   = xArr.bufferAsT<X>();
  X*       outBuf = out.bufferAsT<X>();

  const sd::LongType f    = xArr.sizeAt(1);
  if (rows <= 0 || f <= 0) return;
  const sd::LongType xs0  = xArr.strideAt(0);
  const sd::LongType xs1  = xArr.strideAt(1);
  const sd::LongType os0  = out.strideAt(0);
  const sd::LongType os1  = out.strideAt(1);
  const sd::LongType totalWork = std::max<sd::LongType>(rows, colIdx.lengthOf()) * f;
  const bool unitFeat = (xs1 == 1 && os1 == 1);

  segMaxRunSpinOrParallel_(rows, totalWork, [=](LongType start, LongType stop) {
    if (unitFeat) {
      constexpr sd::LongType F_TILE = 256;
      X mTile[F_TILE];
      for (sd::LongType i = start; i < stop; ++i) {
        const I eStart = rpBuf[i];
        const I eEnd   = rpBuf[i + 1];
        X* oRow = outBuf + i * os0;
        if (eStart == eEnd) {
          std::fill_n(oRow, f, static_cast<X>(0));
          continue;
        }
        const sd::LongType firstNode = static_cast<sd::LongType>(ciBuf[eStart]);
        for (sd::LongType f0 = 0; f0 < f; f0 += F_TILE) {
          const sd::LongType tileLen = std::min(F_TILE, f - f0);
          std::copy_n(xBuf + firstNode * xs0 + f0, tileLen, mTile);
          for (I e = eStart + 1; e < eEnd; ++e) {
            const X* xRow = xBuf + static_cast<sd::LongType>(ciBuf[e]) * xs0 + f0;
            for (sd::LongType t = 0; t < tileLen; ++t) {
              if (xRow[t] > mTile[t]) mTile[t] = xRow[t];
            }
          }
          std::copy_n(mTile, tileLen, oRow + f0);
        }
      }
      return;
    }

    for (sd::LongType i = start; i < stop; ++i) {
      const I eStart = rpBuf[i];
      const I eEnd   = rpBuf[i + 1];

      for (sd::LongType feat = 0; feat < f; ++feat) {
        X*        o = outBuf + i * os0 + feat * os1;
        if (eStart == eEnd) {
          *o = static_cast<X>(0);
          continue;
        }

        I firstNode = ciBuf[eStart];
        X m = xBuf[static_cast<sd::LongType>(firstNode) * xs0 + feat * xs1];

        for (I e = eStart + 1; e < eEnd; ++e) {
          I node = ciBuf[e];
          X v    = xBuf[static_cast<sd::LongType>(node) * xs0 + feat * xs1];
          if (v > m) m = v;
        }
        *o = m;
      }
    }
  });
}

void csr_segment_max(NDArray& colIdx, NDArray& rowPtr, NDArray& xArr, NDArray& out,
                     sd::LongType rows) {
  NDArray::preparePrimaryUse({&out}, {&colIdx, &rowPtr, &xArr});

  BUILD_DOUBLE_SELECTOR(xArr.dataType(), colIdx.dataType(), csrSegmentMax_,
                        (colIdx, rowPtr, xArr, out, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&out}, {&colIdx, &rowPtr, &xArr});
}

// ────────────────────────────────────────────────────────────────────────────
// Backward
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static void csrSegmentMaxBp_(NDArray& colIdx, NDArray& rowPtr, NDArray& xArr,
                              NDArray& gradOut, NDArray& dX, sd::LongType rows) {
  const I* ciBuf  = colIdx.bufferAsT<I>();
  const I* rpBuf  = rowPtr.bufferAsT<I>();
  const X* xBuf   = xArr.bufferAsT<X>();
  const X* goBuf  = gradOut.bufferAsT<X>();
  X*       dxBuf  = dX.bufferAsT<X>();

  const sd::LongType f    = xArr.sizeAt(1);
  const sd::LongType xs0  = xArr.strideAt(0);
  const sd::LongType xs1  = xArr.strideAt(1);
  const sd::LongType gs0  = gradOut.strideAt(0);
  const sd::LongType gs1  = gradOut.strideAt(1);
  const sd::LongType ds0  = dX.strideAt(0);
  const sd::LongType ds1  = dX.strideAt(1);

  // Zero-initialise dX (scatter target)
  std::memset(dxBuf, 0, sizeof(X) * static_cast<size_t>(dX.lengthOf()));
  if (rows <= 0 || f <= 0) return;

  // Partition features across threads so each thread owns disjoint columns of dX and walks all rows in exact
  // ascending order: race-free without atomics and 0-ULP identical to sequential accumulation.
  const sd::LongType totalWork = std::max<sd::LongType>(rows, colIdx.lengthOf()) * f;
  const bool unitFeat = (xs1 == 1 && gs1 == 1 && ds1 == 1);

  segMaxRunSpinOrParallel_(f, totalWork, [=](LongType fStart, LongType fStop) {
    if (unitFeat) {
      constexpr sd::LongType F_TILE = 256;
      X maxTile[F_TILE];
      I argmaxTile[F_TILE];
      for (sd::LongType f0 = fStart; f0 < fStop; f0 += F_TILE) {
        const sd::LongType tileLen = std::min(F_TILE, fStop - f0);
        for (sd::LongType i = 0; i < rows; ++i) {
          const I eStart = rpBuf[i];
          const I eEnd   = rpBuf[i + 1];
          if (eStart == eEnd) continue;

          const I firstNode = ciBuf[eStart];
          const X* firstRow = xBuf + static_cast<sd::LongType>(firstNode) * xs0 + f0;
          for (sd::LongType t = 0; t < tileLen; ++t) {
            maxTile[t] = firstRow[t];
            argmaxTile[t] = firstNode;
          }
          for (I e = eStart + 1; e < eEnd; ++e) {
            const I node = ciBuf[e];
            const X* xRow = xBuf + static_cast<sd::LongType>(node) * xs0 + f0;
            for (sd::LongType t = 0; t < tileLen; ++t) {
              if (xRow[t] > maxTile[t]) {
                maxTile[t] = xRow[t];
                argmaxTile[t] = node;
              }
            }
          }
          const X* goRow = goBuf + i * gs0 + f0;
          for (sd::LongType t = 0; t < tileLen; ++t) {
            dxBuf[static_cast<sd::LongType>(argmaxTile[t]) * ds0 + f0 + t] += goRow[t];
          }
        }
      }
      return;
    }

    for (sd::LongType i = 0; i < rows; ++i) {
      const I eStart = rpBuf[i];
      const I eEnd   = rpBuf[i + 1];
      if (eStart == eEnd) continue;

      for (sd::LongType feat = fStart; feat < fStop; ++feat) {
        I argmaxNode = ciBuf[eStart];
        X maxVal     = xBuf[static_cast<sd::LongType>(argmaxNode) * xs0 + feat * xs1];

        for (I e = eStart + 1; e < eEnd; ++e) {
          I node = ciBuf[e];
          X v    = xBuf[static_cast<sd::LongType>(node) * xs0 + feat * xs1];
          if (v > maxVal) {
            maxVal     = v;
            argmaxNode = node;
          }
        }

        dxBuf[static_cast<sd::LongType>(argmaxNode) * ds0 + feat * ds1] +=
            goBuf[i * gs0 + feat * gs1];
      }
    }
  });
}

void csr_segment_max_bp(NDArray& colIdx, NDArray& rowPtr, NDArray& xArr,
                         NDArray& gradOut, NDArray& dX, sd::LongType rows) {
  NDArray::preparePrimaryUse({&dX}, {&colIdx, &rowPtr, &xArr, &gradOut});

  BUILD_DOUBLE_SELECTOR(xArr.dataType(), colIdx.dataType(), csrSegmentMaxBp_,
                        (colIdx, rowPtr, xArr, gradOut, dX, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&dX}, {&colIdx, &rowPtr, &xArr, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
