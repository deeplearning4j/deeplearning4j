/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// CPU implementation of segment_softmax and segment_softmax_bp.
//
// Segment s is the set of rows whose id is s (the ids are sorted, validated by the op, so a segment is one run of
// rows); the classes are 0 .. K-1 and a row with another id keeps the zero the op wrote.
//
// Forward, for every segment s and feature f (a column of a row; a row is the trailing dimensions of the logits in C
// order), the softmax op's row (kernelspec/RowSoftmaxTemplates.h) over the segment's logits:
//     1. max_s = the largest finite logits[i, f] for i in segment s, 0 when there is none
//     2. expSum_s = max(sum(e[i, f] for i in segment s), 1e-6), e = sd_exp of the bounded shift
//        (logits[i, f] - max_s for a finite logit, +88 for +inf and NaN, -88 for -inf)
//     3. out[i, f] = e[i, f] / expSum_s
//
// Backward:
//     dLogits[i, f] = out[i, f] * (gradOut[i, f] - dotProd_s)
//     where dotProd_s = sum_{j in segment s} gradOut[j, f] * out[j, f]
//
// The ids may have any integer dtype, rank and strides; the arrays are read and written through their own shapes and
// strides (any rank, order, offset or stepped view). The arithmetic is done in FLOAT (DOUBLE for DOUBLE).
//

#include <execution/Threads.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/segment_semantics.h>
#include <ops/declarable/helpers/segment_softmax.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <cmath>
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

namespace segment_softmax_cpu {

using namespace segment_sem;

template <typename Fn>
static void ssRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 4096) {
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
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

template <typename I>
static void readIds_(NDArray& indices, LongType* dst) {
  const I* ids = indices.bufferAsT<I>();
  const LongType n = indices.lengthOf();
  const LongType rank = indices.rankOf();
  const LongType* shp = shape::shapeOf(indices.shapeInfo());
  const LongType* str = shape::stride(indices.shapeInfo());
  if (rank == 1 && str[0] == 1) {
    for (LongType i = 0; i < n; ++i) dst[i] = idToLong<I>(ids[i]);
    return;
  }
  for (LongType i = 0; i < n; ++i) dst[i] = idToLong<I>(ids[logicalOffset(i, rank, shp, str)]);
}

static void readIds(NDArray& indices, std::vector<LongType>& out) {
  out.resize(static_cast<size_t>(indices.lengthOf()));
  if (out.empty()) return;
  BUILD_SINGLE_SELECTOR(indices.dataType(), readIds_, (indices, out.data()), SD_INTEGER_TYPES);
}

// ────────────────────────────────────────────────────────────────────────────
// Forward
// ────────────────────────────────────────────────────────────────────────────
template <typename X>
static void segmentSoftmax_(LongType K, NDArray& logits, NDArray& segmentIds, NDArray& out) {
  using A = typename AccFloat<X, X>::type;
  std::vector<LongType> ids;
  readIds(segmentIds, ids);
  const LongType N = static_cast<LongType>(ids.size());
  const SegMat lm = makeSegMat(logits.shapeInfo(), logits.shapeInfo());
  const SegMat om = makeSegMat(out.shapeInfo(), out.shapeInfo());
  const LongType inner = lm.inner;
  if (K <= 0 || N == 0 || inner == 0) return;

  std::vector<LongType> begin(static_cast<size_t>(K)), end(static_cast<size_t>(K));
  host::buildRanges(ids.data(), N, K, begin.data(), end.data());
  const X* x = logits.bufferAsT<X>();
  X* z = out.bufferAsT<X>();

  const LongType* beginPtr = begin.data();
  const LongType* endPtr = end.data();

  if (lm.innerStep == 1 && om.innerStep == 1 && inner >= 4) {
    // L1-tiled q-outer, f-inner fast path: unit-stride sequential reads/writes along inner with exact ascending-q
    // reduction order per feature (0-ULP identical).
    constexpr LongType F_TILE = 256;
    const LongType numFTiles = (inner + F_TILE - 1) / F_TILE;
    const LongType totalTiles = K * numFTiles;
    ssRunSpinOrParallel_(totalTiles, std::max<LongType>(K * inner, N * inner) * 4, [=](LongType start, LongType stop) {
      static thread_local std::vector<A> tlExps;
      A folded[F_TILE];
      A maxVal[F_TILE];
      A expSum[F_TILE];
      const kernelspec::ScalarRowSoftmaxLane<A> lane{};

      for (LongType tile = start; tile < stop; ++tile) {
        const LongType s = tile / numFTiles;
        const LongType f0 = (tile - s * numFTiles) * F_TILE;
        const LongType first = beginPtr[s];
        const LongType last = endPtr[s];
        if (last <= first) continue;
        const LongType segLen = last - first;
        const LongType tileLen = std::min(F_TILE, inner - f0);

        const size_t needed = static_cast<size_t>(segLen) * static_cast<size_t>(tileLen);
        if (tlExps.size() < needed) tlExps.resize(needed);
        A* expsPtr = tlExps.data();

        std::fill_n(folded, tileLen, lane.negativeInfinity());
        for (LongType q = first; q < last; ++q) {
          const X* xRow = x + q * lm.rowStride + f0;
          for (LongType t = 0; t < tileLen; ++t) {
            folded[t] = kernelspec::rowSoftmaxMaxCombine(
                lane, folded[t], kernelspec::rowSoftmaxMaxCandidate(lane, static_cast<A>(xRow[t])));
          }
        }
        for (LongType t = 0; t < tileLen; ++t) {
          maxVal[t] = kernelspec::rowSoftmaxMax(lane, folded[t]);
          expSum[t] = static_cast<A>(0);
        }

        for (LongType q = first; q < last; ++q) {
          const X* xRow = x + q * lm.rowStride + f0;
          A* eRow = expsPtr + (q - first) * tileLen;
          for (LongType t = 0; t < tileLen; ++t) {
            const A e = kernelspec::rowSoftmaxExponential(lane, static_cast<A>(xRow[t]), maxVal[t]);
            eRow[t] = e;
            expSum[t] += e;
          }
        }
        for (LongType t = 0; t < tileLen; ++t) {
          expSum[t] = kernelspec::rowSoftmaxSumFloor(lane, expSum[t]);
        }

        for (LongType q = first; q < last; ++q) {
          X* zRow = z + q * om.rowStride + f0;
          const A* eRow = expsPtr + (q - first) * tileLen;
          PRAGMA_OMP_SIMD
          for (LongType t = 0; t < tileLen; ++t) {
            zRow[t] = static_cast<X>(kernelspec::rowSoftmaxProbability(lane, eRow[t], expSum[t]));
          }
        }
      }
    });
    return;
  }

  ssRunSpinOrParallel_(K * inner, std::max<LongType>(K * inner, N * inner) * 4, [=](LongType start, LongType stop) {
    static thread_local std::vector<A> tlExps;
    for (LongType p = start; p < stop; ++p) {
      const LongType s = p / inner;
      const LongType f = p - s * inner;
      const LongType first = beginPtr[s];
      const LongType last = endPtr[s];
      if (last <= first) continue;
      const LongType segLen = last - first;
      if (static_cast<LongType>(tlExps.size()) < segLen) tlExps.resize(static_cast<size_t>(segLen));
      A* expsPtr = tlExps.data();

      const LongType lc = lm.colOffset(f);
      const LongType oc = om.colOffset(f);
      const kernelspec::ScalarRowSoftmaxLane<A> lane{};
      A folded = lane.negativeInfinity();
      for (LongType q = first; q < last; ++q)
        folded = kernelspec::rowSoftmaxMaxCombine(
            lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, static_cast<A>(x[q * lm.rowStride + lc])));
      const A maxVal = kernelspec::rowSoftmaxMax(lane, folded);
      A expSum = static_cast<A>(0);
      for (LongType q = first; q < last; ++q) {
        const A e = kernelspec::rowSoftmaxExponential(lane, static_cast<A>(x[q * lm.rowStride + lc]), maxVal);
        expsPtr[q - first] = e;
        expSum += e;
      }
      expSum = kernelspec::rowSoftmaxSumFloor(lane, expSum);
      for (LongType q = first; q < last; ++q) {
        z[q * om.rowStride + oc] = static_cast<X>(kernelspec::rowSoftmaxProbability(lane, expsPtr[q - first], expSum));
      }
    }
  });
}

// ────────────────────────────────────────────────────────────────────────────
// Backward
// ────────────────────────────────────────────────────────────────────────────
template <typename X>
static void segmentSoftmaxBp_(LongType K, NDArray& logits, NDArray& segmentIds, NDArray& out, NDArray& gradOut,
                              NDArray& dLogits) {
  using A = typename AccFloat<X, X>::type;
  std::vector<LongType> ids;
  readIds(segmentIds, ids);
  const LongType N = static_cast<LongType>(ids.size());
  const SegMat fm = makeSegMat(out.shapeInfo(), out.shapeInfo());
  const SegMat gm = makeSegMat(gradOut.shapeInfo(), gradOut.shapeInfo());
  const SegMat dm = makeSegMat(dLogits.shapeInfo(), dLogits.shapeInfo());
  const LongType inner = dm.inner;
  if (K <= 0 || N == 0 || inner == 0) return;

  std::vector<LongType> begin(static_cast<size_t>(K)), end(static_cast<size_t>(K));
  host::buildRanges(ids.data(), N, K, begin.data(), end.data());
  const X* fwd = out.bufferAsT<X>();
  const X* go = gradOut.bufferAsT<X>();
  X* dl = dLogits.bufferAsT<X>();
  const LongType* beginPtr = begin.data();
  const LongType* endPtr = end.data();

  if (fm.innerStep == 1 && gm.innerStep == 1 && dm.innerStep == 1 && inner >= 4) {
    constexpr LongType F_TILE = 256;
    const LongType numFTiles = (inner + F_TILE - 1) / F_TILE;
    const LongType totalTiles = K * numFTiles;
    ssRunSpinOrParallel_(totalTiles, std::max<LongType>(K * inner, N * inner) * 2, [=](LongType start, LongType stop) {
      A dot[F_TILE];
      const kernelspec::ScalarSoftmaxLane<A> lane{};
      for (LongType tile = start; tile < stop; ++tile) {
        const LongType s = tile / numFTiles;
        const LongType f0 = (tile - s * numFTiles) * F_TILE;
        const LongType first = beginPtr[s];
        const LongType last = endPtr[s];
        if (last <= first) continue;
        const LongType tileLen = std::min(F_TILE, inner - f0);

        std::fill_n(dot, tileLen, static_cast<A>(0));
        for (LongType q = first; q < last; ++q) {
          const X* fwdRow = fwd + q * fm.rowStride + f0;
          const X* goRow = go + q * gm.rowStride + f0;
          PRAGMA_OMP_SIMD
          for (LongType t = 0; t < tileLen; ++t) {
            dot[t] += static_cast<A>(goRow[t]) * static_cast<A>(fwdRow[t]);
          }
        }
        for (LongType q = first; q < last; ++q) {
          const X* fwdRow = fwd + q * fm.rowStride + f0;
          const X* goRow = go + q * gm.rowStride + f0;
          X* dlRow = dl + q * dm.rowStride + f0;
          PRAGMA_OMP_SIMD
          for (LongType t = 0; t < tileLen; ++t) {
            dlRow[t] = static_cast<X>(
                kernelspec::softmaxGradient(lane, static_cast<A>(fwdRow[t]), static_cast<A>(goRow[t]), dot[t]));
          }
        }
      }
    });
    return;
  }

  ssRunSpinOrParallel_(K * inner, std::max<LongType>(K * inner, N * inner) * 2, [=](LongType start, LongType stop) {
    for (LongType p = start; p < stop; ++p) {
      const LongType s = p / inner;
      const LongType f = p - s * inner;
      const LongType first = beginPtr[s];
      const LongType last = endPtr[s];
      if (last <= first) continue;
      const LongType fc = fm.colOffset(f);
      const LongType gc = gm.colOffset(f);
      const LongType dc = dm.colOffset(f);
      A dot = static_cast<A>(0);
      for (LongType q = first; q < last; ++q)
        dot += static_cast<A>(go[q * gm.rowStride + gc]) * static_cast<A>(fwd[q * fm.rowStride + fc]);
      const kernelspec::ScalarSoftmaxLane<A> lane{};
      for (LongType q = first; q < last; ++q) {
        const A o = static_cast<A>(fwd[q * fm.rowStride + fc]);
        const A g = static_cast<A>(go[q * gm.rowStride + gc]);
        dl[q * dm.rowStride + dc] = static_cast<X>(kernelspec::softmaxGradient(lane, o, g, dot));
      }
    }
  });
}

}  // namespace segment_softmax_cpu

// ────────────────────────────────────────────────────────────────────────────
// Public interface
// ────────────────────────────────────────────────────────────────────────────

void segmentSoftmax(sd::LongType K, NDArray& logits, NDArray& segmentIds, NDArray& out) {
  NDArray::preparePrimaryUse({&out}, {&logits, &segmentIds});
  BUILD_SINGLE_SELECTOR(logits.dataType(), segment_softmax_cpu::segmentSoftmax_, (K, logits, segmentIds, out),
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({&out}, {&logits, &segmentIds});
}

void segmentSoftmaxBp(sd::LongType K, NDArray& logits, NDArray& segmentIds, NDArray& out, NDArray& gradOut,
                      NDArray& dLogits) {
  NDArray::preparePrimaryUse({&dLogits}, {&logits, &segmentIds, &out, &gradOut});
  BUILD_SINGLE_SELECTOR(logits.dataType(), segment_softmax_cpu::segmentSoftmaxBp_,
                        (K, logits, segmentIds, out, gradOut, dLogits), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({&dLogits}, {&logits, &segmentIds, &out, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
