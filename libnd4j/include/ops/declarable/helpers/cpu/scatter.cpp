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
#include <execution/Threads.h>
#include <helpers/ShapeUtils.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/scatter.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <system/env_functions.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>
#if NOT_EXCLUDED(OP_scatter)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool scatterIsDenseC_(const LongType* shapeInfo) {
  if (shape::order(shapeInfo) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) return false;
  const int rank = shape::rank(shapeInfo);
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

inline bool scatterTailIsDenseC_(const LongType* shape, const LongType* stride, LongType rank) {
  LongType expected = 1;
  for (LongType d = rank - 1; d >= 0; --d) {
    if (shape[d] > 1 && stride[d] != expected) return false;
    expected *= shape[d];
  }
  return true;
}

static void scatterRunSpinOrParallelImpl_(LongType totalTasks, LongType totalOps,
                                          void (*fn)(void*, LongType, LongType), void* ctx) {
  if (totalTasks <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (totalTasks <= 1 || physMax <= 1 || totalOps < 16384) {
    fn(ctx, 0, totalTasks);
    return;
  }
  struct SpinCtx {
    void (*fn)(void*, LongType, LongType);
    void* ctx;
    LongType total;
    int workers;
  };
  auto spinFn = [](int tid, void* raw) {
    auto* c = static_cast<SpinCtx*>(raw);
    const LongType s = (c->total * tid) / c->workers;
    const LongType e = (c->total * (tid + 1)) / c->workers;
    if (s < e) c->fn(c->ctx, s, e);
  };
  if (totalOps < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, totalTasks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, totalTasks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(ctx, start, stop); };
  samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}

template <typename Fn>
inline void scatterRunSpinOrParallel_(LongType totalTasks, LongType totalOps, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  auto thunk = [](void* raw, LongType s, LongType e) { (*static_cast<FnT*>(raw))(s, e); };
  scatterRunSpinOrParallelImpl_(totalTasks, totalOps, thunk, &fn);
}
}  // namespace

///////////////////////////////////////////////////////////////////
// x - indices, z - input/output
template <typename T>
sd::LongType checkIndices_(NDArray& indices, NDArray& output, const int axis) {
  const LongType xLen = indices.lengthOf();
  if (xLen <= 0) return 0;

  std::atomic<int64_t> numOfBadIndx{0};
  const auto x = indices.bufferAsT<T>();
  const auto xShapeInfo = indices.shapeInfo();
  const auto zShapeInfo = output.shapeInfo();
  const auto xRank = shape::rank(xShapeInfo);
  const auto* xShape = shape::shapeOf(xShapeInfo);
  const auto* xStride = shape::stride(xShapeInfo);
  const auto* zShape = shape::shapeOf(zShapeInfo);

  if (scatterIsDenseC_(xShapeInfo)) {
    if (axis != -1) {
      const LongType limit = zShape[axis];
      scatterRunSpinOrParallel_(xLen, xLen, [&](LongType start, LongType stop) {
        int64_t localBad = 0;
        for (LongType i = start; i < stop; ++i) {
          const LongType currentInd = static_cast<LongType>(x[i]);
          if (currentInd < 0 || currentInd >= limit) ++localBad;
        }
        if (localBad > 0) numOfBadIndx.fetch_add(localBad, std::memory_order_relaxed);
      });
    } else {
      const LongType lastDim = xRank > 0 ? xShape[xRank - 1] : 1;
      scatterRunSpinOrParallel_(xLen, xLen, [&](LongType start, LongType stop) {
        int64_t localBad = 0;
        for (LongType i = start; i < stop; ++i) {
          const LongType currentInd = static_cast<LongType>(x[i]);
          const LongType dimIdx = xRank > 0 ? (i % lastDim) : 0;
          if (currentInd < 0 || currentInd >= zShape[dimIdx]) ++localBad;
        }
        if (localBad > 0) numOfBadIndx.fetch_add(localBad, std::memory_order_relaxed);
      });
    }
    return numOfBadIndx.load(std::memory_order_relaxed);
  }

  scatterRunSpinOrParallel_(xLen, xLen * 4, [&](LongType start, LongType stop) {
    sd::LongType xCoords[SD_MAX_RANK];
    int64_t localBad = 0;
    for (LongType i = start; i < stop; ++i) {
      INDEX2COORDS(i, xRank, xShape, xCoords);
      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      const sd::LongType currentInd = static_cast<sd::LongType>(x[xOffset]);
      if (currentInd < 0 || currentInd >= shape::sizeAt(zShapeInfo, axis == -1 ? xCoords[xRank - 1] : axis)) {
        ++localBad;
      }
    }
    if (localBad > 0) numOfBadIndx.fetch_add(localBad, std::memory_order_relaxed);
  });

  return numOfBadIndx.load(std::memory_order_relaxed);
}

///////////////////////////////////////////////////////////////////
sd::LongType checkIndices(sd::LaunchContext* context, NDArray& indices, NDArray& output, const int axis) {
  BUILD_SINGLE_SELECTOR(indices.dataType(), return checkIndices_, (indices, output, axis), SD_INTEGER_TYPES);
}

///////////////////////////////////////////////////////////////////
// Applies update y to output element z. Integer Add / Subtract / Multiply / ReverseSubtract run in AggregateType<Y>'s
// wrapping arithmetic (math/WrappingArithmetic.h) and narrow to Y once: a signed sum, difference or product may
// overflow, and a 16-bit product promotes to int, where UINT16 * UINT16 overflows. The narrowed value is the
// two's-complement result these arms always produced. Float and bool arithmetic is unchanged.
template <typename Y>
static SD_INLINE void applyScatterUpdate(const pairwise::Ops op, Y& z, const Y y) {
  using Wrapping = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
  constexpr bool wraps = std::is_integral<Y>::value && !std::is_same<Y, bool>::value;
  switch (op) {
    case pairwise::Add:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(z) + static_cast<Wrapping>(y));
      else
        z += y;
      break;
    case pairwise::Subtract:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(z) - static_cast<Wrapping>(y));
      else
        z -= y;
      break;
    case pairwise::Multiply:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(z) * static_cast<Wrapping>(y));
      else
        z *= y;
      break;
    // A quotient goes through sd_quotient (integral x / 0 = 0, MIN / -1 = MIN), never a raw /.
    case pairwise::Divide:
      z = sd::math::sd_quotient<Y>(z, y);
      break;
    case pairwise::ReverseSubtract:
      if constexpr (wraps)
        z = static_cast<Y>(static_cast<Wrapping>(y) - static_cast<Wrapping>(z));
      else
        z = y - z;
      break;
    case pairwise::ReverseDivide:
      z = sd::math::sd_quotient<Y>(y, z);
      break;
    case pairwise::CopyPws:
      z = y;
      break;
    case pairwise::MaxPairwise:
      z = sd::math::sd_max<Y>(z, y);
      break;
    case pairwise::MinPairwise:
      z = sd::math::sd_min<Y>(z, y);
      break;
    default:
      break;
  }
}

///////////////////////////////////////////////////////////////////
// scatter: index k, the k-th element of indices in logical order, names slice indices[k] of output along its
// first dimension (numSlices of them, sliceLen elements each); update slice k is the k-th run of sliceLen
// elements of updates in logical order, and element p of a slice is its p-th in logical order. That pairing
// serves every updates layout the ops accept: indices.shape + output.shape[1:], [indices.length] +
// output.shape[1:] for vector indices, and indices' shape for a vector output. Indices outside
// [0, numSlices) are skipped.
//
// Updates sharing a destination apply one after another in index order: when an index repeats (or lock is
// set), each thread owns element p of every slice and walks the indices in turn. Otherwise the updates are
// independent and the threads split them.
//
// Add / Subtract (scatter_add, scatter_sub) are the libnd4j-math-kernels accumulation case: when a
// destination repeats, every valid contribution targeting it is folded in
// AccT = simdOps::AggregateType<Y> (float for half/bfloat16, Y otherwise) from +0 and rounded to storage
// ONCE, ascending index order -- the same contract as scatterND_ below, so e.g. a HALF destination
// receiving 2048 + 1 + 1 gives 2050, not the 2048 a per-step storage-typed accumulation would give. A
// destination named once applies its single update directly, whether or not other indices repeat or lock
// is set, so the result never depends on the rest of the indices (CUDA applies the same rule). The repeated-
// destination rows are resolved once and grouped by a sort on (slice, k): rows sharing a slice end up
// adjacent with ascending k, so each (group, output position) work item owns a disjoint z element and the
// parallel fold is race-free and bit-reproducible, mirroring scatterND_'s realization. Non-accumulating ops
// (Multiply/Divide/Max/Min/CopyPws/...) keep applying directly to storage in index order: CopyPws's "last
// row wins" and Max/Min's idempotence need no fold, and Multiply/Divide are outside this cohort's decided
// accumulation-width contract.
template <typename I>
static void copyScatterIndicesToInt64_(NDArray& indices, LongType* dst) {
  const auto* x = indices.bufferAsT<I>();
  const LongType len = indices.lengthOf();
  const LongType* xShapeInfo = indices.shapeInfo();
  if (scatterIsDenseC_(xShapeInfo)) {
    scatterRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
      for (LongType k = start; k < stop; ++k) dst[k] = static_cast<LongType>(x[k]);
    });
  } else {
    const int xRank = shape::rank(xShapeInfo);
    const LongType* xShape = shape::shapeOf(xShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    scatterRunSpinOrParallel_(len, len * 4, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType k = start; k < stop; ++k) {
        LongType xOffset;
        INDEX2COORDS(k, xRank, xShape, coords);
        COORDS2INDEX(xRank, xStride, coords, xOffset);
        dst[k] = static_cast<LongType>(x[xOffset]);
      }
    });
  }
}

static const LongType* resolveScatterIndicesInt64_(NDArray& indices, std::vector<LongType>& storage) {
  if (indices.dataType() == DataType::INT64 && scatterIsDenseC_(indices.shapeInfo())) {
    return indices.bufferAsT<LongType>();
  }
  storage.resize(static_cast<size_t>(indices.lengthOf()));
  BUILD_SINGLE_SELECTOR(indices.dataType(), copyScatterIndicesToInt64_, (indices, storage.data()), SD_INTEGER_TYPES);
  return storage.data();
}

template <typename Y>
static void scatter_(pairwise::Ops op, const LongType* x, LongType xLen, NDArray& updates, NDArray& output,
                     const bool lock) {
  const auto y = updates.bufferAsT<Y>();
  auto z = output.bufferAsT<Y>();
  const auto yShapeInfo = updates.shapeInfo();
  const auto zShapeInfo = output.shapeInfo();
  const int yRank = updates.rankOf();
  const int zRank = output.rankOf();
  const LongType numSlices = zRank == 0 ? 1 : output.sizeAt(0);
  const LongType sliceLen = output.lengthOf() / numSlices;
  const bool denseY = scatterIsDenseC_(yShapeInfo);
  const bool denseZ = scatterIsDenseC_(zShapeInfo);
  const LongType* yShape = shape::shapeOf(yShapeInfo);
  const LongType* yStride = shape::stride(yShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);

  bool ordered = lock;
  if (!ordered) {
    std::vector<uint8_t> named(static_cast<size_t>(numSlices), 0);
    for (LongType k = 0; k < xLen; ++k) {
      const LongType slice = x[k];
      if (slice < 0 || slice >= numSlices) continue;
      if (named[slice]) {
        ordered = true;
        break;
      }
      named[slice] = 1;
    }
  }

  const bool accumulate = ordered && (op == pairwise::Add || op == pairwise::Subtract);

  if (accumulate) {
    using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
    if (numSlices > std::numeric_limits<LongType>::max() / (xLen == 0 ? 1 : xLen))
      THROW_EXCEPTION("scatter: (num slices) x (index length) exceeds the int64 key range");

    constexpr LongType kNoKey = std::numeric_limits<LongType>::max();
    std::vector<LongType> keys(static_cast<size_t>(xLen));
    LongType* keysPtr = keys.data();
    scatterRunSpinOrParallel_(xLen, xLen, [=](LongType start, LongType stop) {
      for (LongType k = start; k < stop; ++k) {
        const LongType slice = x[k];
        keysPtr[k] = (slice < 0 || slice >= numSlices) ? kNoKey : slice * xLen + k;
      }
    });

    std::sort(keys.begin(), keys.end());
    LongType numValid = xLen;
    while (numValid > 0 && keys[numValid - 1] == kNoKey) --numValid;
    if (numValid == 0) return;
    std::vector<LongType> groupStart;
    groupStart.reserve(static_cast<size_t>(numValid) + 1);
    for (LongType p = 0; p < numValid; ++p) {
      if (p == 0 || keys[p] / xLen != keys[p - 1] / xLen) groupStart.push_back(p);
    }
    const LongType numGroups = static_cast<LongType>(groupStart.size());
    groupStart.push_back(numValid);
    const LongType* gsPtr = groupStart.data();

    const bool subtract = op == pairwise::Subtract;
    if (denseY && denseZ) {
      const LongType totalItems = numGroups * sliceLen;
      if (numGroups >= 16) {
        scatterRunSpinOrParallel_(numGroups, totalItems, [=](LongType gStart, LongType gStop) {
          for (LongType g = gStart; g < gStop; ++g) {
            const LongType first = gsPtr[g];
            const LongType last = gsPtr[g + 1];
            const LongType slice = keysPtr[first] / xLen;
            Y* zRow = z + slice * sliceLen;
            if (last - first == 1) {
              const Y* yRow = y + (keysPtr[first] % xLen) * sliceLen;
              for (LongType p = 0; p < sliceLen; ++p) applyScatterUpdate<Y>(op, zRow[p], yRow[p]);
            } else {
              for (LongType p = 0; p < sliceLen; ++p) {
                AccT acc = static_cast<AccT>(0);
                for (LongType idx = first; idx < last; ++idx) {
                  const LongType k = keysPtr[idx] % xLen;
                  const AccT update = static_cast<AccT>(y[k * sliceLen + p]);
                  acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
                }
                zRow[p] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRow[p]) + acc));
              }
            }
          }
        });
      } else {
        scatterRunSpinOrParallel_(totalItems, totalItems, [=](LongType start, LongType stop) {
          for (LongType item = start; item < stop; ++item) {
            const LongType g = item / sliceLen;
            const LongType p = item - g * sliceLen;
            const LongType first = gsPtr[g];
            const LongType last = gsPtr[g + 1];
            const LongType slice = keysPtr[first] / xLen;
            Y& zRef = z[slice * sliceLen + p];
            if (last - first == 1) {
              applyScatterUpdate<Y>(op, zRef, y[(keysPtr[first] % xLen) * sliceLen + p]);
            } else {
              AccT acc = static_cast<AccT>(0);
              for (LongType idx = first; idx < last; ++idx) {
                const LongType k = keysPtr[idx] % xLen;
                const AccT update = static_cast<AccT>(y[k * sliceLen + p]);
                acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
              }
              zRef = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRef) + acc));
            }
          }
        });
      }
      return;
    }

    const LongType totalItems = numGroups * sliceLen;
    scatterRunSpinOrParallel_(totalItems, totalItems * 4, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType item = start; item < stop; ++item) {
        const LongType g = item / sliceLen;
        const LongType p = item - g * sliceLen;
        const LongType first = gsPtr[g];
        const LongType last = gsPtr[g + 1];
        const LongType slice = keysPtr[first] / xLen;

        LongType zOffset;
        INDEX2COORDS(slice * sliceLen + p, zRank, zShape, coords);
        COORDS2INDEX(zRank, zStride, coords, zOffset);

        if (last - first == 1) {
          LongType yOffset;
          INDEX2COORDS((keysPtr[first] % xLen) * sliceLen + p, yRank, yShape, coords);
          COORDS2INDEX(yRank, yStride, coords, yOffset);
          applyScatterUpdate<Y>(op, z[zOffset], y[yOffset]);
          continue;
        }
        AccT acc = static_cast<AccT>(0);
        for (LongType idx = first; idx < last; ++idx) {
          const LongType k = keysPtr[idx] % xLen;
          LongType yOffset;
          INDEX2COORDS(k * sliceLen + p, yRank, yShape, coords);
          COORDS2INDEX(yRank, yStride, coords, yOffset);
          const AccT update = static_cast<AccT>(y[yOffset]);
          acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
        }
        z[zOffset] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(z[zOffset]) + acc));
      }
    });
  } else if (ordered) {
    // Pre-resolve valid (k, slice) pairs once outside the parallel loop.
    std::vector<std::pair<LongType, LongType>> validKS;
    validKS.reserve(static_cast<size_t>(xLen));
    for (LongType k = 0; k < xLen; ++k) {
      const LongType slice = x[k];
      if (slice >= 0 && slice < numSlices) validKS.emplace_back(k, slice);
    }
    if (validKS.empty()) return;
    const auto* ksPtr = validKS.data();
    const LongType ksLen = static_cast<LongType>(validKS.size());

    if (denseY && denseZ) {
      scatterRunSpinOrParallel_(sliceLen, sliceLen * ksLen, [=](LongType start, LongType stop) {
        for (LongType idx = 0; idx < ksLen; ++idx) {
          const Y* yRow = y + ksPtr[idx].first * sliceLen;
          Y* zRow = z + ksPtr[idx].second * sliceLen;
          if (op == pairwise::CopyPws) {
            std::memcpy(zRow + start, yRow + start, static_cast<size_t>(stop - start) * sizeof(Y));
          } else {
            for (LongType p = start; p < stop; ++p) applyScatterUpdate<Y>(op, zRow[p], yRow[p]);
          }
        }
      });
      return;
    }

    scatterRunSpinOrParallel_(sliceLen, sliceLen * ksLen * 4, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType p = start; p < stop; ++p) {
        for (LongType idx = 0; idx < ksLen; ++idx) {
          const LongType k = ksPtr[idx].first;
          const LongType slice = ksPtr[idx].second;
          LongType yOffset, zOffset;
          INDEX2COORDS(k * sliceLen + p, yRank, yShape, coords);
          COORDS2INDEX(yRank, yStride, coords, yOffset);
          INDEX2COORDS(slice * sliceLen + p, zRank, zShape, coords);
          COORDS2INDEX(zRank, zStride, coords, zOffset);
          applyScatterUpdate<Y>(op, z[zOffset], y[yOffset]);
        }
      }
    });
  } else {
    const LongType uLen = updates.lengthOf();
    if (denseY && denseZ) {
      if (xLen >= 16) {
        scatterRunSpinOrParallel_(xLen, uLen, [=](LongType kStart, LongType kStop) {
          for (LongType k = kStart; k < kStop; ++k) {
            const LongType slice = x[k];
            if (slice < 0 || slice >= numSlices) continue;
            const Y* yRow = y + k * sliceLen;
            Y* zRow = z + slice * sliceLen;
            if (op == pairwise::CopyPws) {
              std::memcpy(zRow, yRow, static_cast<size_t>(sliceLen) * sizeof(Y));
            } else {
              for (LongType p = 0; p < sliceLen; ++p) applyScatterUpdate<Y>(op, zRow[p], yRow[p]);
            }
          }
        });
      } else {
        scatterRunSpinOrParallel_(uLen, uLen, [=](LongType start, LongType stop) {
          for (LongType i = start; i < stop; ++i) {
            const LongType k = i / sliceLen;
            const LongType slice = x[k];
            if (slice < 0 || slice >= numSlices) continue;
            applyScatterUpdate<Y>(op, z[slice * sliceLen + (i - k * sliceLen)], y[i]);
          }
        });
      }
      return;
    }

    scatterRunSpinOrParallel_(uLen, uLen * 4, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType i = start; i < stop; ++i) {
        const LongType slice = x[i / sliceLen];
        if (slice < 0 || slice >= numSlices) continue;

        LongType yOffset, zOffset;
        INDEX2COORDS(i, yRank, yShape, coords);
        COORDS2INDEX(yRank, yStride, coords, yOffset);
        INDEX2COORDS(slice * sliceLen + i % sliceLen, zRank, zShape, coords);
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        applyScatterUpdate<Y>(op, z[zOffset], y[yOffset]);
      }
    });
  }
}

///////////////////////////////////////////////////////////////////
// checkIndices arms the device record (scatter.h). CPU indices are always host-actual, so the generic op's host
// check is the whole CPU check and there is nothing to arm here.
void scatter(sd::LaunchContext* context, pairwise::Ops op, NDArray& indices, NDArray& updates,
             NDArray& output, const bool lock, const bool /*checkIndices*/) {
  if (indices.lengthOf() == 0 || updates.lengthOf() == 0 || output.lengthOf() == 0) return;
  // The updates are read in output's type.
  NDArray* castUpdates = updates.dataType() == output.dataType() ? nullptr : updates.cast(output.dataType());
  NDArray& typedUpdates = castUpdates != nullptr ? *castUpdates : updates;
  std::vector<LongType> idxStorage;
  const LongType* idxPtr = resolveScatterIndicesInt64_(indices, idxStorage);
  BUILD_SINGLE_SELECTOR(output.dataType(), scatter_, (op, idxPtr, indices.lengthOf(), typedUpdates, output, lock),
                        SD_COMMON_TYPES);
  delete castUpdates;
}

///////////////////////////////////////////////////////////////////
template <typename Y>
static void scatterND_(pairwise::Ops op, const LongType* x, const LongType* xShapeInfo, NDArray& updates,
                       NDArray& output) {
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
  const Y* y = updates.bufferAsT<Y>();
  Y* z = output.bufferAsT<Y>();

  const LongType* yShapeInfo = updates.shapeInfo();
  const LongType* zShapeInfo = output.shapeInfo();

  const LongType xRank = shape::rank(xShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* yStride = shape::stride(yShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);

  const LongType prefixRank = xRank - 1;
  const LongType depth = xShape[prefixRank];
  const LongType sliceRank = zRank - depth;

  LongType numRows = 1;
  for (LongType d = 0; d < prefixRank; ++d) numRows *= xShape[d];
  LongType sliceLen = 1;
  for (LongType d = depth; d < zRank; ++d) sliceLen *= zShape[d];
  if (numRows == 0 || sliceLen == 0) return;

  LongType targetRows = 1;
  for (LongType d = 0; d < depth; ++d) targetRows *= zShape[d];
  if (targetRows > std::numeric_limits<LongType>::max() / numRows)
    THROW_EXCEPTION("scatterND: (output target rows) x (index rows) exceeds the int64 key range");

  const bool denseY = scatterIsDenseC_(yShapeInfo);
  const LongType* zSliceShape = zShape + depth;
  const LongType* zSliceStride = zStride + depth;
  const LongType* ySliceStride = yStride + prefixRank;
  const bool denseSlices = scatterTailIsDenseC_(zSliceShape, zSliceStride, sliceRank) &&
                           scatterTailIsDenseC_(zSliceShape, ySliceStride, sliceRank);

  // Fast path for dense-slice scatterND (CopyPws / scatter_nd_update always, and duplicate-free
  // Add/Subtract): avoids 3x O(numRows) heap allocations, single-threaded O(N log N) std::sort,
  // and per-element 64-bit integer divisions/modulos. Preserves exact last-writer-wins semantics
  // for CopyPws (even with duplicates) and exact 0-ULP single-update semantics for unique Add/Sub.
  if (denseSlices && updates.dataBuffer() != output.dataBuffer()) {
    const bool isCopy = (op == pairwise::CopyPws);
    const bool isAddSub = (op == pairwise::Add || op == pairwise::Subtract);
    const bool isSub = (op == pairwise::Subtract);
    const bool tryParallelUnique =
        targetRows > 0 && targetRows <= (1LL << 22) &&
        ((isCopy && numRows >= 4096) || (isAddSub && numRows >= 1024));

    bool uniqueIndices = false;
    if (tryParallelUnique) {
      struct ThreadSeenBitset_ {
        std::atomic<uint64_t>* data = nullptr;
        size_t cap = 0;
        ~ThreadSeenBitset_() { delete[] data; }
        std::atomic<uint64_t>* acquire(size_t need) {
          if (need > cap) {
            delete[] data;
            data = new std::atomic<uint64_t>[need];
            cap = need;
          }
          for (size_t w = 0; w < need; ++w) data[w].store(0, std::memory_order_relaxed);
          return data;
        }
      };
      thread_local ThreadSeenBitset_ s_seenBuf;
      const size_t words = static_cast<size_t>((targetRows + 63) / 64);
      std::atomic<uint64_t>* seen = s_seenBuf.acquire(words);
      std::atomic<bool> hasDuplicate{false};
      scatterRunSpinOrParallel_(numRows, numRows * std::max<LongType>(1, depth),
                                [x, depth, zShape, seen, &hasDuplicate](LongType start, LongType stop) {
                                  for (LongType u = start; u < stop; ++u) {
                                    if (hasDuplicate.load(std::memory_order_relaxed)) return;
                                    const LongType* xRow = x + u * depth;
                                    LongType targetRow = 0;
                                    bool valid = true;
                                    for (LongType j = 0; j < depth; ++j) {
                                      const LongType target = xRow[j];
                                      if (static_cast<uint64_t>(target) >= static_cast<uint64_t>(zShape[j])) {
                                        valid = false;
                                        break;
                                      }
                                      targetRow = targetRow * zShape[j] + target;
                                    }
                                    if (!valid) continue;
                                    const uint64_t bit = uint64_t(1) << (targetRow & 63);
                                    if (seen[static_cast<size_t>(targetRow >> 6)].fetch_or(
                                            bit, std::memory_order_relaxed) &
                                        bit) {
                                      hasDuplicate.store(true, std::memory_order_relaxed);
                                      return;
                                    }
                                  }
                                });
      uniqueIndices = !hasDuplicate.load(std::memory_order_relaxed);
    }

    if (uniqueIndices) {
      scatterRunSpinOrParallel_(
          numRows, numRows * std::max<LongType>(sliceLen, depth),
          [x, y, z, depth, prefixRank, sliceLen, denseY, isCopy, isSub, xShape, yStride, zShape, zStride](
              LongType start, LongType stop) {
            LongType xCoords[SD_MAX_RANK];
            for (LongType u = start; u < stop; ++u) {
              const LongType* xRow = x + u * depth;
              LongType zRowOffset = 0;
              bool valid = true;
              for (LongType j = 0; j < depth; ++j) {
                const LongType target = xRow[j];
                if (target < 0 || target >= zShape[j]) {
                  valid = false;
                  break;
                }
                zRowOffset += target * zStride[j];
              }
              if (!valid) continue;
              LongType yRowOffset = 0;
              if (denseY) {
                yRowOffset = u * sliceLen;
              } else if (prefixRank > 0) {
                INDEX2COORDS(u, prefixRank, xShape, xCoords);
                COORDS2INDEX(prefixRank, yStride, xCoords, yRowOffset);
              }
              Y* zRow = z + zRowOffset;
              const Y* yRow = y + yRowOffset;
              if (isCopy) {
                if (sliceLen == 1) {
                  *zRow = *yRow;
                } else {
                  std::memcpy(zRow, yRow, static_cast<size_t>(sliceLen) * sizeof(Y));
                }
              } else if (isSub) {
                for (LongType s = 0; s < sliceLen; ++s) {
                  const AccT acc = static_cast<AccT>(static_cast<AccT>(0) - static_cast<AccT>(yRow[s]));
                  zRow[s] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRow[s]) + acc));
                }
              } else {
                for (LongType s = 0; s < sliceLen; ++s) {
                  zRow[s] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRow[s]) + static_cast<AccT>(yRow[s])));
                }
              }
            }
          });
      return;
    }

    if (isCopy) {
      if (denseY && sliceLen == 1) {
        if (depth == 1) {
          const LongType d0 = zShape[0], s0 = zStride[0];
          for (LongType u = 0; u < numRows; ++u) {
            const LongType i0 = x[u];
            if (static_cast<uint64_t>(i0) < static_cast<uint64_t>(d0)) z[i0 * s0] = y[u];
          }
          return;
        }
        if (depth == 2) {
          const LongType d0 = zShape[0], d1 = zShape[1];
          const LongType s0 = zStride[0], s1 = zStride[1];
          for (LongType u = 0; u < numRows; ++u) {
            const LongType i0 = x[u * 2 + 0], i1 = x[u * 2 + 1];
            if (static_cast<uint64_t>(i0) < static_cast<uint64_t>(d0) &&
                static_cast<uint64_t>(i1) < static_cast<uint64_t>(d1)) {
              z[i0 * s0 + i1 * s1] = y[u];
            }
          }
          return;
        }
        if (depth == 3) {
          const LongType d0 = zShape[0], d1 = zShape[1], d2 = zShape[2];
          const LongType s0 = zStride[0], s1 = zStride[1], s2 = zStride[2];
          for (LongType u = 0; u < numRows; ++u) {
            const LongType* xRow = x + u * 3;
            const LongType i0 = xRow[0], i1 = xRow[1], i2 = xRow[2];
            if (static_cast<uint64_t>(i0) < static_cast<uint64_t>(d0) &&
                static_cast<uint64_t>(i1) < static_cast<uint64_t>(d1) &&
                static_cast<uint64_t>(i2) < static_cast<uint64_t>(d2)) {
              z[i0 * s0 + i1 * s1 + i2 * s2] = y[u];
            }
          }
          return;
        }
        if (depth == 4) {
          const LongType d0 = zShape[0], d1 = zShape[1], d2 = zShape[2], d3 = zShape[3];
          const LongType s0 = zStride[0], s1 = zStride[1], s2 = zStride[2], s3 = zStride[3];
          for (LongType u = 0; u < numRows; ++u) {
            const LongType* xRow = x + u * 4;
            const LongType i0 = xRow[0], i1 = xRow[1], i2 = xRow[2], i3 = xRow[3];
            if (static_cast<uint64_t>(i0) < static_cast<uint64_t>(d0) &&
                static_cast<uint64_t>(i1) < static_cast<uint64_t>(d1) &&
                static_cast<uint64_t>(i2) < static_cast<uint64_t>(d2) &&
                static_cast<uint64_t>(i3) < static_cast<uint64_t>(d3)) {
              z[i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3] = y[u];
            }
          }
          return;
        }
      }
      LongType xCoords[SD_MAX_RANK];
      for (LongType u = 0; u < numRows; ++u) {
        const LongType* xRow = x + u * depth;
        LongType zRowOffset = 0;
        bool valid = true;
        for (LongType j = 0; j < depth; ++j) {
          const LongType target = xRow[j];
          if (static_cast<uint64_t>(target) >= static_cast<uint64_t>(zShape[j])) {
            valid = false;
            break;
          }
          zRowOffset += target * zStride[j];
        }
        if (!valid) continue;
        LongType yRowOffset = 0;
        if (denseY) {
          yRowOffset = u * sliceLen;
        } else if (prefixRank > 0) {
          INDEX2COORDS(u, prefixRank, xShape, xCoords);
          COORDS2INDEX(prefixRank, yStride, xCoords, yRowOffset);
        }
        if (sliceLen == 1) {
          z[zRowOffset] = y[yRowOffset];
        } else {
          std::memcpy(z + zRowOffset, y + yRowOffset, static_cast<size_t>(sliceLen) * sizeof(Y));
        }
      }
      return;
    }
  }

  constexpr LongType kNoKey = std::numeric_limits<LongType>::max();
  std::vector<LongType> rowY(static_cast<size_t>(numRows));
  std::vector<LongType> rowZ(static_cast<size_t>(numRows));
  std::vector<LongType> keys(static_cast<size_t>(numRows));
  LongType* rowYPtr = rowY.data();
  LongType* rowZPtr = rowZ.data();
  LongType* keysPtr = keys.data();

  if (denseY) {
    scatterRunSpinOrParallel_(numRows, numRows * std::max<LongType>(1, depth), [=](LongType start, LongType stop) {
      for (LongType u = start; u < stop; ++u) {
        const LongType* xRow = x + u * depth;
        LongType zRowOffset = 0;
        LongType targetRow = 0;
        bool valid = true;
        for (LongType j = 0; j < depth; ++j) {
          const LongType target = xRow[j];
          if (target < 0 || target >= zShape[j]) {
            valid = false;
            break;
          }
          zRowOffset += target * zStride[j];
          targetRow = targetRow * zShape[j] + target;
        }
        rowYPtr[u] = u * sliceLen;
        rowZPtr[u] = zRowOffset;
        keysPtr[u] = valid ? targetRow * numRows + u : kNoKey;
      }
    });
  } else {
    scatterRunSpinOrParallel_(numRows, numRows * std::max<LongType>(1, depth) * 4, [=](LongType start, LongType stop) {
      LongType xCoords[SD_MAX_RANK];
      for (LongType u = start; u < stop; ++u) {
        INDEX2COORDS(u, prefixRank, xShape, xCoords);
        LongType yRowOffset;
        COORDS2INDEX(prefixRank, yStride, xCoords, yRowOffset);
        const LongType* xRow = x + u * depth;
        LongType zRowOffset = 0;
        LongType targetRow = 0;
        bool valid = true;
        for (LongType j = 0; j < depth; ++j) {
          const LongType target = xRow[j];
          if (target < 0 || target >= zShape[j]) {
            valid = false;
            break;
          }
          zRowOffset += target * zStride[j];
          targetRow = targetRow * zShape[j] + target;
        }
        rowYPtr[u] = yRowOffset;
        rowZPtr[u] = zRowOffset;
        keysPtr[u] = valid ? targetRow * numRows + u : kNoKey;
      }
    });
  }

  std::sort(keys.begin(), keys.end());
  LongType numValid = numRows;
  while (numValid > 0 && keys[numValid - 1] == kNoKey) --numValid;
  if (numValid == 0) return;
  std::vector<LongType> groupStart;
  groupStart.reserve(static_cast<size_t>(numValid) + 1);
  for (LongType p = 0; p < numValid; ++p) {
    if (p == 0 || keys[p] / numRows != keys[p - 1] / numRows) groupStart.push_back(p);
  }
  const LongType numGroups = static_cast<LongType>(groupStart.size());
  groupStart.push_back(numValid);
  const LongType* gsPtr = groupStart.data();

  const bool subtract = op == pairwise::Subtract;
  const bool assign = op == pairwise::CopyPws;
  const LongType totalItems = numGroups * sliceLen;

  if (denseSlices) {
    if (numGroups >= 16) {
      scatterRunSpinOrParallel_(numGroups, totalItems, [=](LongType gStart, LongType gStop) {
        for (LongType g = gStart; g < gStop; ++g) {
          const LongType first = gsPtr[g];
          const LongType last = gsPtr[g + 1];
          Y* zRow = z + rowZPtr[keysPtr[first] % numRows];
          if (assign) {
            const Y* yRow = y + rowYPtr[keysPtr[last - 1] % numRows];
            std::memcpy(zRow, yRow, static_cast<size_t>(sliceLen) * sizeof(Y));
          } else if (last - first == 1) {
            const Y* yRow = y + rowYPtr[keysPtr[first] % numRows];
            if (subtract) {
              for (LongType s = 0; s < sliceLen; ++s) {
                const AccT acc = static_cast<AccT>(static_cast<AccT>(0) - static_cast<AccT>(yRow[s]));
                zRow[s] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRow[s]) + acc));
              }
            } else {
              for (LongType s = 0; s < sliceLen; ++s) {
                zRow[s] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRow[s]) + static_cast<AccT>(yRow[s])));
              }
            }
          } else {
            for (LongType s = 0; s < sliceLen; ++s) {
              AccT acc = static_cast<AccT>(0);
              for (LongType p = first; p < last; ++p) {
                const AccT update = static_cast<AccT>(y[rowYPtr[keysPtr[p] % numRows] + s]);
                acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
              }
              zRow[s] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(zRow[s]) + acc));
            }
          }
        }
      });
    } else {
      scatterRunSpinOrParallel_(totalItems, totalItems, [=](LongType start, LongType stop) {
        for (LongType item = start; item < stop; ++item) {
          const LongType g = item / sliceLen;
          const LongType s = item - g * sliceLen;
          const LongType first = gsPtr[g];
          const LongType last = gsPtr[g + 1];
          Y& target = z[rowZPtr[keysPtr[first] % numRows] + s];
          if (assign) {
            target = y[rowYPtr[keysPtr[last - 1] % numRows] + s];
          } else {
            AccT acc = static_cast<AccT>(0);
            for (LongType p = first; p < last; ++p) {
              const AccT update = static_cast<AccT>(y[rowYPtr[keysPtr[p] % numRows] + s]);
              acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
            }
            target = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(target) + acc));
          }
        }
      });
    }
    return;
  }

  scatterRunSpinOrParallel_(totalItems, totalItems * 4, [=](LongType start, LongType stop) {
    LongType sliceCoords[SD_MAX_RANK];
    for (LongType item = start; item < stop; ++item) {
      const LongType g = item / sliceLen;
      const LongType s = item - g * sliceLen;
      INDEX2COORDS(s, sliceRank, zSliceShape, sliceCoords);
      LongType zSliceOffset;
      COORDS2INDEX(sliceRank, zSliceStride, sliceCoords, zSliceOffset);
      LongType ySliceOffset;
      COORDS2INDEX(sliceRank, ySliceStride, sliceCoords, ySliceOffset);
      const LongType first = gsPtr[g];
      const LongType last = gsPtr[g + 1];
      Y& target = z[rowZPtr[keysPtr[first] % numRows] + zSliceOffset];
      if (assign) {
        target = y[rowYPtr[keysPtr[last - 1] % numRows] + ySliceOffset];
        continue;
      }
      AccT acc = static_cast<AccT>(0);
      for (LongType p = first; p < last; ++p) {
        const AccT update = static_cast<AccT>(y[rowYPtr[keysPtr[p] % numRows] + ySliceOffset]);
        acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
      }
      target = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(target) + acc));
    }
  });
}

///////////////////////////////////////////////////////////////////
// checkIndices: as for scatter() above.
void scatterND(sd::LaunchContext* context, pairwise::Ops op, NDArray& indices, NDArray& updates,
               NDArray& output, const bool lock, const bool /*checkIndices*/) {
  // Validate before any dispatch/mutation: a rejected call must leave output untouched (unlike
  // generic/transforms/scatter_nd.cpp's output->nullify(), which the op layer corrects separately).
  if (op != pairwise::Add && op != pairwise::Subtract && op != pairwise::CopyPws)
    THROW_EXCEPTION("scatterND: only Add (scatter_nd/scatter_nd_add), Subtract (scatter_nd_sub) and CopyPws "
                    "(scatter_nd_update) have a defined cross-backend contract");
  if (indices.rankOf() < 1)
    THROW_EXCEPTION("scatterND: indices must have rank >= 1");
  const LongType depth = indices.sizeAt(-1);
  if (depth > output.rankOf())
    THROW_EXCEPTION("scatterND: indices.sizeAt(-1) must not exceed output rank");
  if (updates.rankOf() != indices.rankOf() - 1 + output.rankOf() - depth)
    THROW_EXCEPTION("scatterND: updates rank must equal indices.rank - 1 + output.rank - indices.sizeAt(-1)");
  if (output.isEmpty() || updates.isEmpty() || indices.isEmpty()) return;

  // The updates are read in output's type (matches scatter() above).
  NDArray* castUpdates = updates.dataType() == output.dataType() ? nullptr : updates.cast(output.dataType());
  NDArray& typedUpdates = castUpdates != nullptr ? *castUpdates : updates;
  std::vector<LongType> idxStorage;
  const LongType* idxPtr = resolveScatterIndicesInt64_(indices, idxStorage);
  BUILD_SINGLE_SELECTOR(output.dataType(), scatterND_, (op, idxPtr, indices.shapeInfo(), typedUpdates, output),
                        SD_NUMERIC_TYPES);
  delete castUpdates;
}

void scatterForLoss(sd::LaunchContext* context, NDArray& indices, NDArray& updates, NDArray& output,
                    const bool calcGrad) {
  const sd::LongType indicesLen = indices.lengthOf();
  // evalDimsToExclude returns all dims NOT in the given list.
  // We pass the last dimension so that the returned set = {0, 1, ..., rank-2},
  // i.e. the "batch" dimensions that we enumerate over when slicing rows of updates.
  // (Passing -1 as a sentinel would return ALL dims {0,...,rank-1}, giving scalars instead of rows.)
  std::vector<sd::LongType> dim = {updates.rankOf() - 1};
  std::vector<sd::LongType > *dimsToExclude = ShapeUtils::evalDimsToExclude(updates.rankOf(), dim.size(),dim.data());

  if (!calcGrad) {
    // Forward pass: output[i] = updates[i, indices[i]]
    // i.e., gather the log-softmax value at the label index for each example.
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        NDArray* subArr = updates(i, *dimsToExclude);
        auto curr = indices.e<sd::LongType>(i);
        output.p(i, subArr->e<double>(curr));
        delete subArr;
      }
    };

    samediff::Threads::parallel_for(func, 0, indicesLen);

    delete dimsToExclude;
  } else {
    // Gradient path: updates[i, indices[i]] -= 1
    // (matches CUDA: y[yOffset] -= 1.f)
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        auto subArr = updates(i, *dimsToExclude);
        auto ind = indices.e<sd::LongType>(i);
        // Read as double (not LongType) to avoid truncating float softmax values.
        auto curr = subArr->e<double>(ind) - 1.;
        subArr->p(ind, curr);
        delete subArr;
      }
    };

    samediff::Threads::parallel_for(func, 0, indicesLen);
    delete dimsToExclude;
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
