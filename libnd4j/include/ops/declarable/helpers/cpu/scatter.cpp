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
#include <system/env_functions.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_scatter)
namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// x - indices, z - input/output
template <typename T>
sd::LongType checkIndices_(NDArray& indices, NDArray& output, const int axis) {
  std::atomic<int64_t> numOfBadIndx{0};

  const auto x = indices.bufferAsT<T>();

  const auto xShapeInfo = indices.shapeInfo();
  const auto zShapeInfo = output.shapeInfo();

  // Cache shape information
  const auto xRank = shape::rank(xShapeInfo);
  const auto* xShape = shape::shapeOf(xShapeInfo);
  const auto* xStride = shape::stride(xShapeInfo);

  auto func = PRAGMA_THREADS_FOR {
    sd::LongType xCoords[SD_MAX_RANK];

    for (auto i = start; i < stop; i++) {
      INDEX2COORDS(i, xRank, xShape, xCoords);

      sd::LongType xOffset;
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);

      const sd::LongType currentInd = x[xOffset];

      if (currentInd < 0 || currentInd >= shape::sizeAt(zShapeInfo, axis == -1 ? xCoords[xRank - 1] : axis)) {
        ++numOfBadIndx;
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, indices.lengthOf());

  return numOfBadIndx;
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
template <typename X, typename Y>
static void scatter_(pairwise::Ops op, NDArray& indices, NDArray& updates, NDArray& output, const bool lock) {
  const auto x = indices.bufferAsT<X>();
  const auto y = updates.bufferAsT<Y>();
  auto z = output.bufferAsT<Y>();
  const auto xShapeInfo = indices.shapeInfo();
  const auto yShapeInfo = updates.shapeInfo();
  const auto zShapeInfo = output.shapeInfo();
  const int xRank = indices.rankOf();
  const int yRank = updates.rankOf();
  const int zRank = output.rankOf();
  const LongType xLen = indices.lengthOf();
  const LongType numSlices = zRank == 0 ? 1 : output.sizeAt(0);
  const LongType sliceLen = output.lengthOf() / numSlices;

  bool ordered = lock;
  if (!ordered) {
    std::vector<bool> named(numSlices, false);
    LongType coords[SD_MAX_RANK];
    for (LongType k = 0; k < xLen && !ordered; ++k) {
      LongType xOffset;
      INDEX2COORDS(k, xRank, shape::shapeOf(xShapeInfo), coords);
      COORDS2INDEX(xRank, shape::stride(xShapeInfo), coords, xOffset);
      const auto slice = static_cast<LongType>(x[xOffset]);
      if (slice < 0 || slice >= numSlices) continue;
      ordered = named[slice];
      named[slice] = true;
    }
  }

  const bool accumulate = ordered && (op == pairwise::Add || op == pairwise::Subtract);

  if (accumulate) {
    // Duplicate destinations with an accumulating op: fold every valid row targeting the same slice in
    // AccT, ascending k, and round to storage once (ADR 0128 / libnd4j-math-kernels accumulation rule).
    // AggregateType<Y> in its wrapping arithmetic: an integer fold wraps in the unsigned twin, never as a signed overflow.
    using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
    if (numSlices > std::numeric_limits<LongType>::max() / (xLen == 0 ? 1 : xLen))
      THROW_EXCEPTION("scatter: (num slices) x (index length) exceeds the int64 key range");

    constexpr LongType kNoKey = std::numeric_limits<LongType>::max();
    std::vector<LongType> keys(xLen);
    auto resolveRows = PRAGMA_THREADS_FOR {
      LongType coords[SD_MAX_RANK];
      for (auto k = start; k < stop; k++) {
        LongType xOffset;
        INDEX2COORDS(k, xRank, shape::shapeOf(xShapeInfo), coords);
        COORDS2INDEX(xRank, shape::stride(xShapeInfo), coords, xOffset);
        const auto slice = static_cast<LongType>(x[xOffset]);
        keys[k] = (slice < 0 || slice >= numSlices) ? kNoKey : slice * xLen + k;
      }
    };
    samediff::Threads::parallel_for(resolveRows, 0, xLen);

    std::sort(keys.begin(), keys.end());
    LongType numValid = xLen;
    while (numValid > 0 && keys[numValid - 1] == kNoKey) --numValid;
    if (numValid == 0) return;
    std::vector<LongType> groupStart;
    for (LongType p = 0; p < numValid; ++p) {
      if (p == 0 || keys[p] / xLen != keys[p - 1] / xLen) groupStart.push_back(p);
    }
    const LongType numGroups = static_cast<LongType>(groupStart.size());
    groupStart.push_back(numValid);

    const bool subtract = op == pairwise::Subtract;
    auto apply = PRAGMA_THREADS_FOR {
      LongType coords[SD_MAX_RANK];
      for (auto item = start; item < stop; item++) {
        const LongType g = item / sliceLen;
        const LongType p = item - g * sliceLen;
        const LongType first = groupStart[g];
        const LongType last = groupStart[g + 1];
        const LongType slice = keys[first] / xLen;

        LongType zOffset;
        INDEX2COORDS(slice * sliceLen + p, zRank, shape::shapeOf(zShapeInfo), coords);
        COORDS2INDEX(zRank, shape::stride(zShapeInfo), coords, zOffset);

        if (last - first == 1) {
          // A destination named once applies directly, as without repeats (and as CUDA does).
          LongType yOffset;
          INDEX2COORDS((keys[first] % xLen) * sliceLen + p, yRank, shape::shapeOf(yShapeInfo), coords);
          COORDS2INDEX(yRank, shape::stride(yShapeInfo), coords, yOffset);
          applyScatterUpdate<Y>(op, z[zOffset], y[yOffset]);
          continue;
        }
        AccT acc = static_cast<AccT>(0);
        for (LongType idx = first; idx < last; ++idx) {
          const LongType k = keys[idx] % xLen;
          LongType yOffset;
          INDEX2COORDS(k * sliceLen + p, yRank, shape::shapeOf(yShapeInfo), coords);
          COORDS2INDEX(yRank, shape::stride(yShapeInfo), coords, yOffset);
          const AccT update = static_cast<AccT>(y[yOffset]);
          acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
        }
        z[zOffset] = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(z[zOffset]) + acc));
      }
    };
    samediff::Threads::parallel_for(apply, 0, numGroups * sliceLen);
  } else if (ordered) {
    auto func = PRAGMA_THREADS_FOR {
      LongType coords[SD_MAX_RANK];
      for (auto p = start; p < stop; p++) {
        for (LongType k = 0; k < xLen; ++k) {
          LongType xOffset, yOffset, zOffset;
          INDEX2COORDS(k, xRank, shape::shapeOf(xShapeInfo), coords);
          COORDS2INDEX(xRank, shape::stride(xShapeInfo), coords, xOffset);
          const auto slice = static_cast<LongType>(x[xOffset]);
          if (slice < 0 || slice >= numSlices) continue;

          INDEX2COORDS(k * sliceLen + p, yRank, shape::shapeOf(yShapeInfo), coords);
          COORDS2INDEX(yRank, shape::stride(yShapeInfo), coords, yOffset);
          INDEX2COORDS(slice * sliceLen + p, zRank, shape::shapeOf(zShapeInfo), coords);
          COORDS2INDEX(zRank, shape::stride(zShapeInfo), coords, zOffset);
          applyScatterUpdate<Y>(op, z[zOffset], y[yOffset]);
        }
      }
    };
    samediff::Threads::parallel_for(func, 0, sliceLen);
  } else {
    auto func = PRAGMA_THREADS_FOR {
      LongType coords[SD_MAX_RANK];
      for (auto i = start; i < stop; i++) {
        LongType xOffset, yOffset, zOffset;
        INDEX2COORDS(i / sliceLen, xRank, shape::shapeOf(xShapeInfo), coords);
        COORDS2INDEX(xRank, shape::stride(xShapeInfo), coords, xOffset);
        const auto slice = static_cast<LongType>(x[xOffset]);
        if (slice < 0 || slice >= numSlices) continue;

        INDEX2COORDS(i, yRank, shape::shapeOf(yShapeInfo), coords);
        COORDS2INDEX(yRank, shape::stride(yShapeInfo), coords, yOffset);
        INDEX2COORDS(slice * sliceLen + i % sliceLen, zRank, shape::shapeOf(zShapeInfo), coords);
        COORDS2INDEX(zRank, shape::stride(zShapeInfo), coords, zOffset);
        applyScatterUpdate<Y>(op, z[zOffset], y[yOffset]);
      }
    };
    samediff::Threads::parallel_for(func, 0, updates.lengthOf());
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
  BUILD_DOUBLE_SELECTOR(indices.dataType(), output.dataType(), scatter_, (op, indices, typedUpdates, output, lock),
                        SD_INTEGER_TYPES, SD_COMMON_TYPES);
  delete castUpdates;
}

///////////////////////////////////////////////////////////////////
// scatterND -- cross-backend deterministic contract (CPU / CUDA / Vulkan):
//
//   indices x: [p0..p{P-1}, D]  -> U = prod(p) index rows, row u = x[prefix(u), 0..D)
//   updates y: [p0..p{P-1}, s0..s{R-1}] where z.shape[D..] == s (S = prod(s) slice elements)
//   output  z: [t0..t{D-1}, s0..s{R-1}]
//
//   * A row with any coordinate outside [0, z.dim(j)) is SKIPPED (no write) on every backend;
//     the op layer raises an error instead when checkIndices (B_ARG(1)) is set.
//   * Add / Subtract (scatter_nd, scatter_nd_add, scatter_nd_sub): every valid contribution is
//     applied, so duplicate rows ACCUMULATE, bit-identically on every backend:
//         acc = +0 (AccT);  for each valid row u targeting t, ascending u:  acc = acc (+|-) (AccT)y[u]
//         z[t] = (Y)((AccT)z[t] + acc)            -- ONE rounding to the storage dtype
//     AccT = simdOps::AggregateType<Y> (float for half/bfloat16, Y otherwise). Subtract is
//     acc - u, which is IEEE-identical to acc + (-u). Because acc starts at +0 it is never -0,
//     so a zero seed (scatter_nd) gives exactly (Y)acc.
//   * CopyPws (scatter_nd_update): for every target the row with the HIGHEST linear row id u
//     (last in row-major order of the indices' leading dims) wins; untouched targets keep their
//     prior value.
//   * The `lock` flag carries no semantics: the result is identical with or without it.
//
// CPU realization: every valid row gets the unique key (target * U + u); sorting the keys groups
// the rows by target with ascending u inside each group (the same grouping CUDA and Vulkan
// build on the device). Work items are then (group, slice element) pairs: each folds its group
// in row order in AccT and stores once (or, for CopyPws, copies the group's last row). Items
// own disjoint z elements, so the parallel loop is race-free and bit-reproducible. The serial
// fold inside one group is the only ordered chain: IEEE addition is not associative, so a
// row-order sum cannot be split without changing its bits.
template <typename X, typename Y>
static void scatterND_(pairwise::Ops op, NDArray& indices, NDArray& updates, NDArray& output) {
  // AggregateType<Y> in its wrapping arithmetic, as scatter_ folds.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<Y>::type>;
  const X* x = indices.bufferAsT<X>();
  const Y* y = updates.bufferAsT<Y>();
  Y* z = output.bufferAsT<Y>();

  const LongType* xShapeInfo = indices.shapeInfo();
  const LongType* yShapeInfo = updates.shapeInfo();
  const LongType* zShapeInfo = output.shapeInfo();

  const LongType xRank = shape::rank(xShapeInfo);
  const LongType yRank = shape::rank(yShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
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
  // Keys (target * U + u) must stay below the int64 range.
  if (targetRows > std::numeric_limits<LongType>::max() / numRows)
    THROW_EXCEPTION("scatterND: (output target rows) x (index rows) exceeds the int64 key range");

  // Pass 1: resolve every index row once (row base offsets into y and z) and give each valid
  // row its grouping key; skipped rows get the int64 maximum, which sorts after every key.
  constexpr LongType kNoKey = std::numeric_limits<LongType>::max();
  std::vector<LongType> rowY(numRows);
  std::vector<LongType> rowZ(numRows);
  std::vector<LongType> keys(numRows);

  auto resolveRows = PRAGMA_THREADS_FOR {
    LongType xCoords[SD_MAX_RANK];
    for (auto u = start; u < stop; u++) {
      INDEX2COORDS(u, prefixRank, xShape, xCoords);
      LongType yRowOffset;
      COORDS2INDEX(prefixRank, yStride, xCoords, yRowOffset);
      LongType zRowOffset = 0;
      LongType targetRow = 0;
      bool valid = true;
      for (LongType j = 0; j < depth; ++j) {
        xCoords[prefixRank] = j;
        LongType xOffset;
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        const LongType target = static_cast<LongType>(x[xOffset]);
        if (target < 0 || target >= zShape[j]) {
          valid = false;
          break;
        }
        zRowOffset += target * zStride[j];
        targetRow = targetRow * zShape[j] + target;
      }
      rowY[u] = yRowOffset;
      rowZ[u] = zRowOffset;
      keys[u] = valid ? targetRow * numRows + u : kNoKey;
    }
  };
  samediff::Threads::parallel_for(resolveRows, 0, numRows);

  // Group rows by target, ascending u within a group (keys are unique, so the order is total).
  std::sort(keys.begin(), keys.end());
  LongType numValid = numRows;
  while (numValid > 0 && keys[numValid - 1] == kNoKey) --numValid;
  if (numValid == 0) return;
  std::vector<LongType> groupStart;
  for (LongType p = 0; p < numValid; ++p) {
    if (p == 0 || keys[p] / numRows != keys[p - 1] / numRows) groupStart.push_back(p);
  }
  const LongType numGroups = static_cast<LongType>(groupStart.size());
  groupStart.push_back(numValid);

  // Pass 2: one work item per (group, slice element); each owns one z element.
  const LongType* zSliceShape = zShape + depth;
  const LongType* zSliceStride = zStride + depth;
  const LongType* ySliceStride = yStride + prefixRank;
  const bool subtract = op == pairwise::Subtract;
  const bool assign = op == pairwise::CopyPws;
  auto apply = PRAGMA_THREADS_FOR {
    LongType sliceCoords[SD_MAX_RANK];
    for (auto item = start; item < stop; item++) {
      const LongType g = item / sliceLen;
      const LongType s = item - g * sliceLen;
      INDEX2COORDS(s, sliceRank, zSliceShape, sliceCoords);
      LongType zSliceOffset;
      COORDS2INDEX(sliceRank, zSliceStride, sliceCoords, zSliceOffset);
      LongType ySliceOffset;
      COORDS2INDEX(sliceRank, ySliceStride, sliceCoords, ySliceOffset);
      const LongType first = groupStart[g];
      const LongType last = groupStart[g + 1];
      Y& target = z[rowZ[keys[first] % numRows] + zSliceOffset];
      if (assign) {
        // CopyPws (validated by the caller): the group's highest row id wins.
        target = y[rowY[keys[last - 1] % numRows] + ySliceOffset];
        continue;
      }
      AccT acc = static_cast<AccT>(0);
      for (LongType p = first; p < last; ++p) {
        const AccT update = static_cast<AccT>(y[rowY[keys[p] % numRows] + ySliceOffset]);
        acc = subtract ? static_cast<AccT>(acc - update) : static_cast<AccT>(acc + update);
      }
      target = static_cast<Y>(static_cast<AccT>(static_cast<AccT>(target) + acc));
    }
  };
  samediff::Threads::parallel_for(apply, 0, numGroups * sliceLen);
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
  BUILD_DOUBLE_SELECTOR(indices.dataType(), output.dataType(), scatterND_, (op, indices, typedUpdates, output),
                        SD_INTEGER_TYPES, SD_NUMERIC_TYPES);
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
