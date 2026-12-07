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
//  @author raver119@gmail.com
//
// Prefix scan (cumsum / cumprod). Same contract as helpers/cuda/prefix.cu: scalar::Add or
// scalar::Multiply only; input X and output Z independent; accumulation in AccT =
// simdOps::AggregateType<Z> (FLOAT for HALF/BFLOAT16, Z otherwise), each X element converted into
// it by native's conversion rule (sd_cast: a float into an integer saturates, NaN -> 0), with one
// cast at the store; an empty `dims` list scans the whole array; x may alias z (each element is
// read before it is written).
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cumsum) || NOT_EXCLUDED(OP_cumprod)

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <types/saturating_cast.h>

#include <algorithm>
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

inline bool prefixDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

static void prefixRunSpinOrParallelImpl_(sd::LongType workItems, size_t totalBytes,
                                         void (*fn)(void*, sd::LongType, sd::LongType), void* ctx) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 32768) {
    fn(ctx, 0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  struct SpinCtx {
    void (*fn)(void*, sd::LongType, sd::LongType);
    void* ctx;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->ctx, st, en);
  };
  if (totalBytes <= 524288) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(ctx, start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

template <typename Fn>
inline void prefixRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  auto thunk = [](void* raw, sd::LongType s, sd::LongType e) { (*static_cast<FnT*>(raw))(s, e); };
  prefixRunSpinOrParallelImpl_(workItems, totalBytes, thunk, &fn);
}

template <typename X, typename Z, bool IsAdd, bool Exclusive, bool Reverse>
SD_INLINE void prefixScan1DStrided_(const X* x, sd::LongType xStep, Z* z, sd::LongType zStep, sd::LongType length) {
  using AggT = typename simdOps::AggregateType<Z>::type;
  using AccT = sd::WrappingArithmeticOf<AggT>;
  AccT prevSum = IsAdd ? static_cast<AccT>(0) : static_cast<AccT>(1);
  AccT sum = prevSum;
  if constexpr (Reverse) {
    for (sd::LongType e = length - 1; e >= 0; --e) {
      const AccT value = static_cast<AccT>(sd::sd_cast<X, AggT>(x[e * xStep]));
      sum = IsAdd ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                  : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);
      if constexpr (!Exclusive) prevSum = sum;
      z[e * zStep] = static_cast<Z>(prevSum);
      prevSum = sum;
    }
  } else {
    for (sd::LongType e = 0; e < length; ++e) {
      const AccT value = static_cast<AccT>(sd::sd_cast<X, AggT>(x[e * xStep]));
      sum = IsAdd ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                  : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);
      if constexpr (!Exclusive) prevSum = sum;
      z[e * zStep] = static_cast<Z>(prevSum);
      prevSum = sum;
    }
  }
}

template <typename X, typename Z>
SD_INLINE void prefixScan1DDispatch_(scalar::Ops op, const X* x, sd::LongType xStep, Z* z, sd::LongType zStep,
                                     sd::LongType length, bool exclusive, bool reverse) {
  const bool isAdd = (op == scalar::Add);
  if (isAdd) {
    if (exclusive) {
      if (reverse)
        prefixScan1DStrided_<X, Z, true, true, true>(x, xStep, z, zStep, length);
      else
        prefixScan1DStrided_<X, Z, true, true, false>(x, xStep, z, zStep, length);
    } else {
      if (reverse)
        prefixScan1DStrided_<X, Z, true, false, true>(x, xStep, z, zStep, length);
      else
        prefixScan1DStrided_<X, Z, true, false, false>(x, xStep, z, zStep, length);
    }
  } else {
    if (exclusive) {
      if (reverse)
        prefixScan1DStrided_<X, Z, false, true, true>(x, xStep, z, zStep, length);
      else
        prefixScan1DStrided_<X, Z, false, true, false>(x, xStep, z, zStep, length);
    } else {
      if (reverse)
        prefixScan1DStrided_<X, Z, false, false, true>(x, xStep, z, zStep, length);
      else
        prefixScan1DStrided_<X, Z, false, false, false>(x, xStep, z, zStep, length);
    }
  }
}

}  // namespace

template <typename X, typename Z>
static void prefix_(scalar::Ops op, const void* vx, sd::LongType const* xShapeInfo, void* vz,
                    sd::LongType const* zShapeInfo, bool exclusive, bool reverse) {
  // AggregateType<Z> in its wrapping arithmetic (math/WrappingArithmetic.h): an integer scan wraps modulo 2^32 / 2^64 in
  // the unsigned twin, never as a signed overflow, and each store narrows to Z as before. Float types are unchanged.
  // Each X element enters the accumulator through native's conversion (sd_cast into AggregateType<Z>): the scan is
  // Z's, whatever the input type, and an X == Z call converts exactly as the plain cast did.
  using AggT = typename simdOps::AggregateType<Z>::type;
  using AccT = sd::WrappingArithmeticOf<AggT>;
  const auto x = reinterpret_cast<const X*>(vx);
  auto z = reinterpret_cast<Z*>(vz);
  const auto length = shape::length(xShapeInfo);
  if (length <= 0) return;

  const sd::LongType xRank = shape::rank(xShapeInfo);
  const sd::LongType zRank = shape::rank(zShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* zStride = shape::stride(zShapeInfo);

  // Fast path: both operands are dense C-order (step 1) or rank-1 strided (constant step).
  const bool xLinear = prefixDenseC_(xShapeInfo) || xRank == 1;
  const bool zLinear = prefixDenseC_(zShapeInfo) || zRank == 1;
  if (xLinear && zLinear) {
    const sd::LongType xStep = prefixDenseC_(xShapeInfo) ? 1 : (xRank == 1 ? xStride[0] : 1);
    const sd::LongType zStep = prefixDenseC_(zShapeInfo) ? 1 : (zRank == 1 ? zStride[0] : 1);
    prefixScan1DDispatch_<X, Z>(op, x, xStep, z, zStep, length, exclusive, reverse);
    return;
  }

  AccT prevSum = op == scalar::Add ? static_cast<AccT>(0) : static_cast<AccT>(1);
  AccT sum = prevSum;

  LongType xCoords[SD_MAX_RANK];
  LongType zCoords[SD_MAX_RANK];
  LongType xOffset;
  LongType zOffset;

  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* zShape = shape::shapeOf(zShapeInfo);

  if (reverse) {
    for (sd::LongType e = length - 1; e >= 0; --e) {
      INDEX2COORDS(e, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(e, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);

      const AccT value = static_cast<AccT>(sd::sd_cast<X, AggT>(x[xOffset]));
      sum = op == scalar::Add ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                              : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);

      if (!exclusive) prevSum = sum;

      z[zOffset] = static_cast<Z>(prevSum);
      prevSum = sum;
    }
  } else {
    for (sd::LongType e = 0; e < length; e++) {
      INDEX2COORDS(e, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(e, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);

      const AccT value = static_cast<AccT>(sd::sd_cast<X, AggT>(x[xOffset]));
      sum = op == scalar::Add ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                              : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);

      if (!exclusive) prevSum = sum;

      z[zOffset] = static_cast<Z>(prevSum);
      prevSum = sum;
    }
  }
}

template <typename X, typename Z>
static void prefix_(scalar::Ops op, NDArray* x, NDArray* z, const std::vector<LongType>& dims, bool exclusive,
                    bool reverse) {
  const sd::LongType totalLen = x->lengthOf();
  if (totalLen <= 0) return;

  // Single-axis dense C-order parallel fast path (zero allTensorsAlongDimension allocs, zero INDEX2COORDS).
  if (dims.size() == 1 && prefixDenseC_(x->shapeInfo()) && prefixDenseC_(z->shapeInfo()) &&
      shape::equalsSoft(x->shapeInfo(), z->shapeInfo())) {
    const int rank = x->rankOf();
    sd::LongType axis = dims[0];
    if (axis < 0) axis += rank;
    if (axis >= 0 && axis < rank) {
      const sd::LongType* sh = x->shapeOf();
      sd::LongType outer = 1;
      for (int d = 0; d < axis; ++d) outer *= sh[d];
      const sd::LongType axisLen = sh[axis];
      sd::LongType inner = 1;
      for (int d = static_cast<int>(axis) + 1; d < rank; ++d) inner *= sh[d];

      const X* xBuf = x->bufferAsT<X>();
      Z* zBuf = z->bufferAsT<Z>();
      const size_t totalBytes = static_cast<size_t>(totalLen) * (sizeof(X) + sizeof(Z));

      if (inner == 1) {
        prefixRunSpinOrParallel_(outer, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType o = start; o < stop; ++o) {
            prefixScan1DDispatch_<X, Z>(op, xBuf + o * axisLen, 1, zBuf + o * axisLen, 1, axisLen, exclusive, reverse);
          }
        });
        return;
      }

      // inner > 1: L1-strip tiled (kBlk=64) sweep along axis for contiguous SIMD-friendly access
      // with 100% identical per-lane sequential recurrence order (and read-before-write in-place safety).
      using AggT = typename simdOps::AggregateType<Z>::type;
      using AccT = sd::WrappingArithmeticOf<AggT>;
      constexpr sd::LongType kBlk = 64;
      const sd::LongType blocksPerOuter = (inner + kBlk - 1) / kBlk;
      const sd::LongType totalTiles = outer * blocksPerOuter;
      const bool isAdd = (op == scalar::Add);
      const AccT initVal = isAdd ? static_cast<AccT>(0) : static_cast<AccT>(1);

      prefixRunSpinOrParallel_(totalTiles, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        AccT prev[kBlk];
        AccT sum[kBlk];
        for (sd::LongType tile = start; tile < stop; ++tile) {
          const sd::LongType o = tile / blocksPerOuter;
          const sd::LongType kStart = (tile % blocksPerOuter) * kBlk;
          const sd::LongType kLen = std::min<sd::LongType>(kBlk, inner - kStart);
          const sd::LongType base = o * axisLen * inner + kStart;
          for (sd::LongType k = 0; k < kLen; ++k) {
            prev[k] = initVal;
            sum[k] = initVal;
          }
          const sd::LongType aStart = reverse ? (axisLen - 1) : 0;
          const sd::LongType aStop = reverse ? -1 : axisLen;
          const sd::LongType aStep = reverse ? -1 : 1;
          for (sd::LongType a = aStart; a != aStop; a += aStep) {
            const X* xRow = xBuf + base + a * inner;
            Z* zRow = zBuf + base + a * inner;
            if (isAdd) {
              if (exclusive) {
                for (sd::LongType k = 0; k < kLen; ++k) {
                  const AccT val = static_cast<AccT>(sd::sd_cast<X, AggT>(xRow[k]));
                  sum[k] = simdOps::Add<AccT, AccT, AccT>::op(sum[k], val);
                  zRow[k] = static_cast<Z>(prev[k]);
                  prev[k] = sum[k];
                }
              } else {
                for (sd::LongType k = 0; k < kLen; ++k) {
                  const AccT val = static_cast<AccT>(sd::sd_cast<X, AggT>(xRow[k]));
                  sum[k] = simdOps::Add<AccT, AccT, AccT>::op(sum[k], val);
                  zRow[k] = static_cast<Z>(sum[k]);
                }
              }
            } else {
              if (exclusive) {
                for (sd::LongType k = 0; k < kLen; ++k) {
                  const AccT val = static_cast<AccT>(sd::sd_cast<X, AggT>(xRow[k]));
                  sum[k] = simdOps::Multiply<AccT, AccT, AccT>::op(sum[k], val);
                  zRow[k] = static_cast<Z>(prev[k]);
                  prev[k] = sum[k];
                }
              } else {
                for (sd::LongType k = 0; k < kLen; ++k) {
                  const AccT val = static_cast<AccT>(sd::sd_cast<X, AggT>(xRow[k]));
                  sum[k] = simdOps::Multiply<AccT, AccT, AccT>::op(sum[k], val);
                  zRow[k] = static_cast<Z>(sum[k]);
                }
              }
            }
          }
        }
      });
      return;
    }
  }

  auto xTads = x->allTensorsAlongDimension(dims);
  auto zTads = z->allTensorsAlongDimension(dims);
  const sd::LongType t = xTads.size();
  const size_t totalBytes = static_cast<size_t>(totalLen) * (sizeof(X) + sizeof(Z));

  prefixRunSpinOrParallel_(t, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType e = start; e < stop; ++e) {
      auto tx = xTads.at(static_cast<int>(e));
      auto tz = zTads.at(static_cast<int>(e));
      prefix_<X, Z>(op, tx->buffer(), tx->shapeInfo(), tz->buffer(), tz->shapeInfo(), exclusive, reverse);
    }
  });
};

template <typename X, typename Z>
static void prefix_(scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefix_<X, Z>(op, x->buffer(), x->shapeInfo(), z->buffer(), z->shapeInfo(), exclusive, reverse);
};

// Raw-index logical offset into one operand of a cumprodBpScan line (see prefix_ above for
// the same INDEX2COORDS/COORDS2INDEX pattern; split out here since cumprodBpScan_ addresses
// three independent operands -- x, g, z -- at two different logical positions per step).
static SD_INLINE LongType cumprodBpOffset(LongType e, sd::LongType rank, const sd::LongType* shape,
                                          const sd::LongType* stride) {
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(e, rank, shape, coords);
  COORDS2INDEX(rank, stride, coords, offset);
  return offset;
}

template <typename T>
static SD_INLINE void cumprodBpScan1DStrided_(const T* x, sd::LongType xStep, const T* g, sd::LongType gStep, T* z,
                                              sd::LongType zStep, sd::LongType length, bool exclusive, bool reverse) {
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  AccT sNext = static_cast<AccT>(0);
  bool haveNext = false;
  const LongType step = reverse ? 1 : -1;
  const LongType start = reverse ? 0 : length - 1;
  const LongType stop = reverse ? length : -1;
  for (LongType e = start; e != stop; e += step) {
    const LongType nextE = e - step;
    const AccT gPrime = !exclusive
                            ? static_cast<AccT>(g[e * gStep])
                            : (haveNext ? static_cast<AccT>(g[nextE * gStep]) : static_cast<AccT>(0));
    AccT sHere = gPrime;
    if (haveNext) {
      const AccT xNext = static_cast<AccT>(x[nextE * xStep]);
      sHere = simdOps::Add<AccT, AccT, AccT>::op(gPrime, simdOps::Multiply<AccT, AccT, AccT>::op(xNext, sNext));
    }
    z[e * zStep] = static_cast<T>(sHere);
    sNext = sHere;
    haveNext = true;
  }
}

template <typename T>
static void cumprodBpScan_(const void* vx, const sd::LongType* xShapeInfo, const void* vg,
                           const sd::LongType* gShapeInfo, void* vz, const sd::LongType* zShapeInfo, bool exclusive,
                           bool reverse) {
  // The recurrence runs in AggregateType<T>'s wrapping arithmetic, as prefix_ does.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  const auto x = reinterpret_cast<const T*>(vx);
  const auto g = reinterpret_cast<const T*>(vg);
  auto z = reinterpret_cast<T*>(vz);
  const auto length = shape::length(xShapeInfo);
  if (length <= 0) return;

  const sd::LongType xRank = shape::rank(xShapeInfo), gRank = shape::rank(gShapeInfo), zRank = shape::rank(zShapeInfo);
  const sd::LongType *xStride = shape::stride(xShapeInfo), *gStride = shape::stride(gShapeInfo),
                     *zStride = shape::stride(zShapeInfo);

  const bool xLinear = prefixDenseC_(xShapeInfo) || xRank == 1;
  const bool gLinear = prefixDenseC_(gShapeInfo) || gRank == 1;
  const bool zLinear = prefixDenseC_(zShapeInfo) || zRank == 1;
  if (xLinear && gLinear && zLinear) {
    const sd::LongType xStep = prefixDenseC_(xShapeInfo) ? 1 : (xRank == 1 ? xStride[0] : 1);
    const sd::LongType gStep = prefixDenseC_(gShapeInfo) ? 1 : (gRank == 1 ? gStride[0] : 1);
    const sd::LongType zStep = prefixDenseC_(zShapeInfo) ? 1 : (zRank == 1 ? zStride[0] : 1);
    cumprodBpScan1DStrided_<T>(x, xStep, g, gStep, z, zStep, length, exclusive, reverse);
    return;
  }

  const sd::LongType *xShape = shape::shapeOf(xShapeInfo), *gShape = shape::shapeOf(gShapeInfo),
                     *zShape = shape::shapeOf(zShapeInfo);

  AccT sNext = static_cast<AccT>(0);
  bool haveNext = false;

  const LongType step = reverse ? 1 : -1;
  const LongType start = reverse ? 0 : length - 1;
  const LongType stop = reverse ? length : -1;  // exclusive bound, `e != stop` below

  for (LongType e = start; e != stop; e += step) {
    const LongType nextE = e - step;
    AccT gPrime;
    if (!exclusive) {
      gPrime = static_cast<AccT>(g[cumprodBpOffset(e, gRank, gShape, gStride)]);
    } else {
      gPrime = haveNext ? static_cast<AccT>(g[cumprodBpOffset(nextE, gRank, gShape, gStride)])
                        : static_cast<AccT>(0);
    }

    AccT sHere = gPrime;
    if (haveNext) {
      const AccT xNext = static_cast<AccT>(x[cumprodBpOffset(nextE, xRank, xShape, xStride)]);
      sHere = simdOps::Add<AccT, AccT, AccT>::op(gPrime, simdOps::Multiply<AccT, AccT, AccT>::op(xNext, sNext));
    }

    z[cumprodBpOffset(e, zRank, zShape, zStride)] = static_cast<T>(sHere);
    sNext = sHere;
    haveNext = true;
  }
}

template <typename T>
static void cumprodBpScan_(NDArray* x, NDArray* g, NDArray* z, const std::vector<LongType>& dims, bool exclusive,
                           bool reverse) {
  const sd::LongType totalLen = x->lengthOf();
  if (totalLen <= 0) return;

  if (dims.size() == 1 && prefixDenseC_(x->shapeInfo()) && prefixDenseC_(g->shapeInfo()) &&
      prefixDenseC_(z->shapeInfo()) && shape::equalsSoft(x->shapeInfo(), g->shapeInfo()) &&
      shape::equalsSoft(x->shapeInfo(), z->shapeInfo())) {
    const int rank = x->rankOf();
    sd::LongType axis = dims[0];
    if (axis < 0) axis += rank;
    if (axis >= 0 && axis < rank) {
      const sd::LongType* sh = x->shapeOf();
      sd::LongType outer = 1;
      for (int d = 0; d < axis; ++d) outer *= sh[d];
      const sd::LongType axisLen = sh[axis];
      sd::LongType inner = 1;
      for (int d = static_cast<int>(axis) + 1; d < rank; ++d) inner *= sh[d];

      const T* xBuf = x->bufferAsT<T>();
      const T* gBuf = g->bufferAsT<T>();
      T* zBuf = z->bufferAsT<T>();
      const size_t totalBytes = static_cast<size_t>(totalLen) * sizeof(T) * 3;

      if (inner == 1) {
        prefixRunSpinOrParallel_(outer, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType o = start; o < stop; ++o) {
            const sd::LongType off = o * axisLen;
            cumprodBpScan1DStrided_<T>(xBuf + off, 1, gBuf + off, 1, zBuf + off, 1, axisLen, exclusive, reverse);
          }
        });
        return;
      }

      using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
      constexpr sd::LongType kBlk = 64;
      const sd::LongType blocksPerOuter = (inner + kBlk - 1) / kBlk;
      const sd::LongType totalTiles = outer * blocksPerOuter;
      const LongType step = reverse ? 1 : -1;
      const LongType aStart = reverse ? 0 : axisLen - 1;
      const LongType aStop = reverse ? axisLen : -1;

      prefixRunSpinOrParallel_(totalTiles, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        AccT sNext[kBlk];
        for (sd::LongType tile = start; tile < stop; ++tile) {
          const sd::LongType o = tile / blocksPerOuter;
          const sd::LongType kStart = (tile % blocksPerOuter) * kBlk;
          const sd::LongType kLen = std::min<sd::LongType>(kBlk, inner - kStart);
          const sd::LongType base = o * axisLen * inner + kStart;
          for (sd::LongType k = 0; k < kLen; ++k) sNext[k] = static_cast<AccT>(0);
          bool haveNext = false;
          for (LongType e = aStart; e != aStop; e += step) {
            const LongType nextE = e - step;
            T* zRow = zBuf + base + e * inner;
            const T* gRow = !exclusive ? (gBuf + base + e * inner) : (haveNext ? (gBuf + base + nextE * inner) : nullptr);
            if (!haveNext) {
              if (!exclusive) {
                for (sd::LongType k = 0; k < kLen; ++k) {
                  const AccT sHere = static_cast<AccT>(gRow[k]);
                  zRow[k] = static_cast<T>(sHere);
                  sNext[k] = sHere;
                }
              } else {
                for (sd::LongType k = 0; k < kLen; ++k) {
                  zRow[k] = static_cast<T>(0);
                  sNext[k] = static_cast<AccT>(0);
                }
              }
              haveNext = true;
            } else {
              const T* xNextRow = xBuf + base + nextE * inner;
              for (sd::LongType k = 0; k < kLen; ++k) {
                const AccT gPrime = static_cast<AccT>(gRow[k]);
                const AccT xNext = static_cast<AccT>(xNextRow[k]);
                const AccT sHere =
                    simdOps::Add<AccT, AccT, AccT>::op(gPrime, simdOps::Multiply<AccT, AccT, AccT>::op(xNext, sNext[k]));
                zRow[k] = static_cast<T>(sHere);
                sNext[k] = sHere;
              }
            }
          }
        }
      });
      return;
    }
  }

  auto xTads = x->allTensorsAlongDimension(dims);
  auto gTads = g->allTensorsAlongDimension(dims);
  auto zTads = z->allTensorsAlongDimension(dims);
  const sd::LongType t = xTads.size();
  const size_t totalBytes = static_cast<size_t>(totalLen) * sizeof(T) * 3;

  prefixRunSpinOrParallel_(t, totalBytes, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType e = start; e < stop; ++e) {
      auto tx = xTads.at(static_cast<int>(e));
      auto tg = gTads.at(static_cast<int>(e));
      auto tz = zTads.at(static_cast<int>(e));
      cumprodBpScan_<T>(tx->buffer(), tx->shapeInfo(), tg->buffer(), tg->shapeInfo(), tz->buffer(), tz->shapeInfo(),
                        exclusive, reverse);
    }
  });
};

template <typename T>
static void cumprodBpScan_(NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse) {
  cumprodBpScan_<T>(x->buffer(), x->shapeInfo(), g->buffer(), g->shapeInfo(), z->buffer(), z->shapeInfo(), exclusive,
                    reverse);
};

static void cumprodBpScanValidate(NDArray* x, NDArray* g, NDArray* z) {
  if (x->dataType() != z->dataType() || g->dataType() != z->dataType())
    THROW_EXCEPTION("cumprodBpScan: x, gradOut and output must share one storage dtype");
  if (x->lengthOf() != z->lengthOf() || g->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("cumprodBpScan: x, gradOut and output must have equal lengths");
}

void cumprodBpScan(sd::LaunchContext* context, NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse) {
  cumprodBpScanValidate(x, g, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(x->dataType(), cumprodBpScan_, (x, g, z, exclusive, reverse), SD_COMMON_TYPES);
}

void cumprodBpScan(sd::LaunchContext* context, NDArray* x, NDArray* g, NDArray* z,
                   const std::vector<sd::LongType>& dims, bool exclusive, bool reverse) {
  if (dims.empty() || x->rankOf() == 0) {
    cumprodBpScan(context, x, g, z, exclusive, reverse);
    return;
  }
  cumprodBpScanValidate(x, g, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(x->dataType(), cumprodBpScan_, (x, g, z, dims, exclusive, reverse), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (const void* vx, sd::LongType const* xShapeInfo, const void* vg,
                       sd::LongType const* gShapeInfo, void* vz, sd::LongType const* zShapeInfo, bool exclusive,
                       bool reverse),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (NDArray* x, NDArray* g, NDArray* z, const std::vector<sd::LongType>& dims, bool exclusive,
                          bool reverse),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse), SD_COMMON_TYPES);

// The input and output types are independent: prefix_ converts each input element into the output's accumulator.
static void prefixValidate(scalar::Ops op, NDArray* x, NDArray* z) {
  if (op != scalar::Add && op != scalar::Multiply)
    THROW_EXCEPTION("prefix (cumsum/cumprod): only scalar::Add and scalar::Multiply scans are supported");
  if (x->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output lengths must be equal");
}

template <typename Z>
static void prefixDispatchWhole_(scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  using AggT = typename simdOps::AggregateType<Z>::type;
  if (x->dataType() == z->dataType()) {
    prefix_<Z, Z>(op, x, z, exclusive, reverse);
    return;
  }
  const DataType aggType = DataTypeUtils::fromT<AggT>();
  if (x->dataType() == aggType) {
    prefix_<AggT, Z>(op, x, z, exclusive, reverse);
    return;
  }
  NDArray* castX = x->cast(aggType);
  prefix_<AggT, Z>(op, castX, z, exclusive, reverse);
  delete castX;
}

template <typename Z>
static void prefixDispatchDims_(scalar::Ops op, NDArray* x, NDArray* z, const std::vector<sd::LongType>& dims,
                                bool exclusive, bool reverse) {
  using AggT = typename simdOps::AggregateType<Z>::type;
  if (x->dataType() == z->dataType()) {
    prefix_<Z, Z>(op, x, z, dims, exclusive, reverse);
    return;
  }
  const DataType aggType = DataTypeUtils::fromT<AggT>();
  if (x->dataType() == aggType) {
    prefix_<AggT, Z>(op, x, z, dims, exclusive, reverse);
    return;
  }
  NDArray* castX = x->cast(aggType);
  prefix_<AggT, Z>(op, castX, z, dims, exclusive, reverse);
  delete castX;
}

void prefix(sd::LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefixValidate(op, x, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(z->dataType(), prefixDispatchWhole_, (op, x, z, exclusive, reverse), SD_COMMON_TYPES);
}

void prefix(sd::LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, const std::vector<sd::LongType>& dims,
            bool exclusive, bool reverse) {
  // No dimensions (or a scalar input): one scan over the whole array, as the whole-array overload.
  if (dims.empty() || x->rankOf() == 0) {
    prefix(context, op, x, z, exclusive, reverse);
    return;
  }
  prefixValidate(op, x, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(z->dataType(), prefixDispatchDims_, (op, x, z, dims, exclusive, reverse), SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
