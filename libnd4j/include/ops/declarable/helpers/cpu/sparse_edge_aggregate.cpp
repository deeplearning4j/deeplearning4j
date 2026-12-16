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
// csr_edge_aggregate / csr_edge_aggregate_bp — CPU implementation.
//
// Forward — outer loop over rows i, inner loop over feature dims f:
//   mode 0 (SUM):  out[i, f] = Σ edgeMsg[e, f]  for e in row i
//   mode 1 (MEAN): same, then divide by degree(i); empty row → 0
//   mode 2 (MAX):  out[i, f] = max edgeMsg[e, f] over e in row i; empty → 0
//
// Backward — routes gradients back to edges:
//   mode 0 (SUM):  dEdgeMsg[e, f] = gradOut[i, f]          for all e in row i
//   mode 1 (MEAN): dEdgeMsg[e, f] = gradOut[i, f] / deg(i)
//   mode 2 (MAX):  recompute argmax e* per (i, f); dEdgeMsg[e*, f] += gradOut[i, f]
//   dEdgeMsg is zeroed via std::memset before the loops.
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <ops/declarable/helpers/sparse_edge_aggregate.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <cstring>
#include <limits>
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
static void edgeAggRunSpinOrParallel_(LongType items, LongType totalWork, Fn&& fn) {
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
static void csrEdgeAggregate_(NDArray& rowPtr, NDArray& edgeMsg, NDArray& out,
                               sd::LongType rows, int mode) {
  const I* rpBuf  = rowPtr.bufferAsT<I>();
  const X* emBuf  = edgeMsg.bufferAsT<X>();
  X*       oBuf   = out.bufferAsT<X>();

  const sd::LongType F    = edgeMsg.sizeAt(1);
  if (rows <= 0 || F <= 0) return;
  const sd::LongType ems0 = edgeMsg.strideAt(0);
  const sd::LongType ems1 = edgeMsg.strideAt(1);
  const sd::LongType os0  = out.strideAt(0);
  const sd::LongType os1  = out.strideAt(1);
  const sd::LongType totalWork = std::max<sd::LongType>(rows, edgeMsg.sizeAt(0)) * F;
  const bool unitFeat = (ems1 == 1 && os1 == 1);

  edgeAggRunSpinOrParallel_(rows, totalWork, [=](LongType start, LongType stop) {
    if (unitFeat) {
      constexpr sd::LongType F_TILE = 256;
      if (mode == 2) {
        X mTile[F_TILE];
        for (sd::LongType i = start; i < stop; ++i) {
          const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
          const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
          X* oRow = oBuf + i * os0;
          if (eStart == eEnd) {
            std::fill_n(oRow, F, static_cast<X>(0));
            continue;
          }
          for (sd::LongType f0 = 0; f0 < F; f0 += F_TILE) {
            const sd::LongType tileLen = std::min(F_TILE, F - f0);
            const X* firstRow = emBuf + eStart * ems0 + f0;
            std::copy_n(firstRow, tileLen, mTile);
            for (sd::LongType e = eStart + 1; e < eEnd; ++e) {
              const X* emRow = emBuf + e * ems0 + f0;
              for (sd::LongType t = 0; t < tileLen; ++t) {
                if (emRow[t] > mTile[t]) mTile[t] = emRow[t];
              }
            }
            std::copy_n(mTile, tileLen, oRow + f0);
          }
        }
      } else {
        using AccT = kernelspec::DoubleOrFloat32AccT<X>;
        AccT accTile[F_TILE];
        for (sd::LongType i = start; i < stop; ++i) {
          const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
          const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
          const sd::LongType deg    = eEnd - eStart;
          X* oRow = oBuf + i * os0;
          if (deg == 0) {
            std::fill_n(oRow, F, static_cast<X>(0));
            continue;
          }
          const bool doMean = (mode == 1);
          const AccT degAcc = static_cast<AccT>(deg);
          for (sd::LongType f0 = 0; f0 < F; f0 += F_TILE) {
            const sd::LongType tileLen = std::min(F_TILE, F - f0);
            std::fill_n(accTile, tileLen, static_cast<AccT>(0));
            for (sd::LongType e = eStart; e < eEnd; ++e) {
              const X* emRow = emBuf + e * ems0 + f0;
              PRAGMA_OMP_SIMD
              for (sd::LongType t = 0; t < tileLen; ++t) {
                accTile[t] += static_cast<AccT>(emRow[t]);
              }
            }
            if (doMean) {
              PRAGMA_OMP_SIMD
              for (sd::LongType t = 0; t < tileLen; ++t) {
                oRow[f0 + t] = static_cast<X>(accTile[t] / degAcc);
              }
            } else {
              PRAGMA_OMP_SIMD
              for (sd::LongType t = 0; t < tileLen; ++t) {
                oRow[f0 + t] = static_cast<X>(accTile[t]);
              }
            }
          }
        }
      }
      return;
    }

    for (sd::LongType i = start; i < stop; ++i) {
      const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
      const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
      const sd::LongType deg    = eEnd - eStart;

      for (sd::LongType f = 0; f < F; ++f) {
        X* o = oBuf + i * os0 + f * os1;

        if (mode == 2) {
          if (deg == 0) {
            *o = static_cast<X>(0);
            continue;
          }
          X m = emBuf[eStart * ems0 + f * ems1];
          for (sd::LongType e = eStart + 1; e < eEnd; ++e) {
            X v = emBuf[e * ems0 + f * ems1];
            if (v > m) m = v;
          }
          *o = m;
        } else {
          using AccT = kernelspec::DoubleOrFloat32AccT<X>;
          AccT acc = static_cast<AccT>(0);
          for (sd::LongType e = eStart; e < eEnd; ++e) {
            acc += static_cast<AccT>(emBuf[e * ems0 + f * ems1]);
          }
          if (mode == 1 && deg > 0) {
            acc /= static_cast<AccT>(deg);
          }
          *o = static_cast<X>(acc);
        }
      }
    }
  });
}

void csr_edge_aggregate(NDArray& rowPtr, NDArray& edgeMsg, NDArray& out,
                         sd::LongType rows, int mode) {
  NDArray::preparePrimaryUse({&out}, {&rowPtr, &edgeMsg});

  BUILD_DOUBLE_SELECTOR(edgeMsg.dataType(), rowPtr.dataType(), csrEdgeAggregate_,
                        (rowPtr, edgeMsg, out, rows, mode),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&out}, {&rowPtr, &edgeMsg});
}

// ────────────────────────────────────────────────────────────────────────────
// Backward
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static void csrEdgeAggregateBp_(NDArray& rowPtr, NDArray& edgeMsg, NDArray& gradOut,
                                 NDArray& dEdgeMsg, sd::LongType rows, int mode) {
  const I* rpBuf  = rowPtr.bufferAsT<I>();
  const X* emBuf  = edgeMsg.bufferAsT<X>();
  const X* goBuf  = gradOut.bufferAsT<X>();
  X*       deBuf  = dEdgeMsg.bufferAsT<X>();

  const sd::LongType F    = edgeMsg.sizeAt(1);
  const sd::LongType ems0 = edgeMsg.strideAt(0);
  const sd::LongType ems1 = edgeMsg.strideAt(1);
  const sd::LongType gos0 = gradOut.strideAt(0);
  const sd::LongType gos1 = gradOut.strideAt(1);
  const sd::LongType des0 = dEdgeMsg.strideAt(0);
  const sd::LongType des1 = dEdgeMsg.strideAt(1);

  // Zero-initialise dEdgeMsg (needed for MAX, or if rowPtr does not cover all edges).
  const bool fullCoverage = (rows > 0 && static_cast<sd::LongType>(rpBuf[0]) == 0 &&
                             static_cast<sd::LongType>(rpBuf[rows]) == dEdgeMsg.sizeAt(0));
  if (mode == 2 || !fullCoverage) {
    std::memset(deBuf, 0, sizeof(X) * static_cast<size_t>(dEdgeMsg.lengthOf()));
  }
  if (rows <= 0 || F <= 0) return;

  const sd::LongType totalWork = std::max<sd::LongType>(rows, edgeMsg.sizeAt(0)) * F;
  const bool unitFeat = (ems1 == 1 && gos1 == 1 && des1 == 1);

  edgeAggRunSpinOrParallel_(rows, totalWork, [=](LongType start, LongType stop) {
    if (unitFeat) {
      constexpr sd::LongType F_TILE = 256;
      if (mode == 0) {
        for (sd::LongType i = start; i < stop; ++i) {
          const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
          const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
          if (eStart == eEnd) continue;
          const X* goRow = goBuf + i * gos0;
          for (sd::LongType e = eStart; e < eEnd; ++e) {
            std::copy_n(goRow, F, deBuf + e * des0);
          }
        }
      } else if (mode == 1) {
        X scaledTile[F_TILE];
        for (sd::LongType i = start; i < stop; ++i) {
          const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
          const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
          const sd::LongType deg    = eEnd - eStart;
          if (deg == 0) continue;
          const X* goRow = goBuf + i * gos0;
          const X degX = static_cast<X>(deg);
          for (sd::LongType f0 = 0; f0 < F; f0 += F_TILE) {
            const sd::LongType tileLen = std::min(F_TILE, F - f0);
            PRAGMA_OMP_SIMD
            for (sd::LongType t = 0; t < tileLen; ++t) {
              scaledTile[t] = goRow[f0 + t] / degX;
            }
            for (sd::LongType e = eStart; e < eEnd; ++e) {
              std::copy_n(scaledTile, tileLen, deBuf + e * des0 + f0);
            }
          }
        }
      } else {
        // MAX backward: each row owns disjoint edges [eStart, eEnd), so parallel over rows is race-free.
        X maxTile[F_TILE];
        sd::LongType argmaxTile[F_TILE];
        for (sd::LongType i = start; i < stop; ++i) {
          const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
          const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
          if (eStart == eEnd) continue;
          const X* goRow = goBuf + i * gos0;
          for (sd::LongType f0 = 0; f0 < F; f0 += F_TILE) {
            const sd::LongType tileLen = std::min(F_TILE, F - f0);
            const X* firstRow = emBuf + eStart * ems0 + f0;
            for (sd::LongType t = 0; t < tileLen; ++t) {
              maxTile[t] = firstRow[t];
              argmaxTile[t] = eStart;
            }
            for (sd::LongType e = eStart + 1; e < eEnd; ++e) {
              const X* emRow = emBuf + e * ems0 + f0;
              for (sd::LongType t = 0; t < tileLen; ++t) {
                if (emRow[t] > maxTile[t]) {
                  maxTile[t] = emRow[t];
                  argmaxTile[t] = e;
                }
              }
            }
            for (sd::LongType t = 0; t < tileLen; ++t) {
              deBuf[argmaxTile[t] * des0 + f0 + t] += goRow[f0 + t];
            }
          }
        }
      }
      return;
    }

    for (sd::LongType i = start; i < stop; ++i) {
      const sd::LongType eStart = static_cast<sd::LongType>(rpBuf[i]);
      const sd::LongType eEnd   = static_cast<sd::LongType>(rpBuf[i + 1]);
      const sd::LongType deg    = eEnd - eStart;
      if (deg == 0) continue;

      for (sd::LongType f = 0; f < F; ++f) {
        const X g = goBuf[i * gos0 + f * gos1];

        if (mode == 2) {
          sd::LongType argmaxE = eStart;
          X            maxVal  = emBuf[eStart * ems0 + f * ems1];
          for (sd::LongType e = eStart + 1; e < eEnd; ++e) {
            X v = emBuf[e * ems0 + f * ems1];
            if (v > maxVal) { maxVal = v; argmaxE = e; }
          }
          deBuf[argmaxE * des0 + f * des1] += g;
        } else if (mode == 1) {
          const X scale = g / static_cast<X>(deg);
          for (sd::LongType e = eStart; e < eEnd; ++e) {
            deBuf[e * des0 + f * des1] = scale;
          }
        } else {
          for (sd::LongType e = eStart; e < eEnd; ++e) {
            deBuf[e * des0 + f * des1] = g;
          }
        }
      }
    }
  });
}

void csr_edge_aggregate_bp(NDArray& rowPtr, NDArray& edgeMsg, NDArray& gradOut,
                            NDArray& dEdgeMsg, sd::LongType rows, int mode) {
  NDArray::preparePrimaryUse({&dEdgeMsg}, {&rowPtr, &edgeMsg, &gradOut});

  BUILD_DOUBLE_SELECTOR(edgeMsg.dataType(), rowPtr.dataType(), csrEdgeAggregateBp_,
                        (rowPtr, edgeMsg, gradOut, dEdgeMsg, rows, mode),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&dEdgeMsg}, {&rowPtr, &edgeMsg, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
