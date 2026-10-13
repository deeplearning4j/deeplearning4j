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
#include <ops/declarable/helpers/scatter.h>
#include <ops/op_types.h>
#include <system/env_functions.h>

#include <algorithm>
#include <limits>
#include <numeric>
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
// Deterministic contract (same as scatterND): every row i applies `op` to the output slice its
// index names, and rows sharing an index apply in ascending i -- exactly the serial (lock=true)
// result, whatever the thread count. Rows are grouped by index (a stable sort of (index, i));
// groups own disjoint output slices and run in parallel, each applying its rows in row order.
// The serial chain inside one group is required: the pairwise ops (add, sub, mul, div, max,
// min, assign) are applied with one rounding per step, and IEEE steps do not reassociate. The
// `lock` flag therefore carries no semantics any more.
void scatter(sd::LaunchContext* context, pairwise::Ops op, NDArray& indices, NDArray& updates,
             NDArray& output, const bool lock) {
  const int outRank = output.rankOf();
  const int indRank = indices.rankOf();
  const int updRank = updates.rankOf();
  const sd::LongType indLen = indices.lengthOf();
  (void)lock;
  if (indLen == 0) return;

  // A row whose index lies outside the output's first dimension (the output length for a rank-1
  // output) is skipped, as on CUDA and Vulkan; checkIndices (B_ARG(1)) reports such rows first.
  const sd::LongType targetRows = outRank == 1 ? output.lengthOf() : output.sizeAt(0);
  std::vector<sd::LongType> rowIndex(indLen);
  std::vector<sd::LongType> order;
  order.reserve(indLen);
  for (sd::LongType i = 0; i < indLen; ++i) {
    rowIndex[i] = indices.e<sd::LongType>(i);
    if (rowIndex[i] >= 0 && rowIndex[i] < targetRows) order.push_back(i);
  }
  const sd::LongType numValid = static_cast<sd::LongType>(order.size());
  if (numValid == 0) return;
  std::stable_sort(order.begin(), order.end(),
                   [&](sd::LongType a, sd::LongType b) { return rowIndex[a] < rowIndex[b]; });
  std::vector<sd::LongType> groupStart;
  for (sd::LongType p = 0; p < numValid; ++p) {
    if (p == 0 || rowIndex[order[p]] != rowIndex[order[p - 1]]) groupStart.push_back(p);
  }
  const sd::LongType numGroups = static_cast<sd::LongType>(groupStart.size());
  groupStart.push_back(numValid);

  if (outRank == 1) {
    auto func = PRAGMA_THREADS_FOR {
      for (auto g = start; g < stop; g++) {
        for (sd::LongType p = groupStart[g]; p < groupStart[g + 1]; ++p) {
          const sd::LongType i = order[p];
          const sd::LongType idx = rowIndex[i];
          NDArray *out = output({idx, idx + 1});
          NDArray updateE = updates.e(i);
          out->applyPairwiseTransform(op, &updateE);
          delete out;
        }
      }
    };

    samediff::Threads::parallel_tad(func, 0, numGroups);
  } else {  // outRank > 1

    int sizeOfDims = indRank;
    if (outRank == updRank && indices.isVector()) sizeOfDims = 1;

    std::vector<sd::LongType > dimsToExcludeUpd(sizeOfDims);
    std::iota(dimsToExcludeUpd.begin(), dimsToExcludeUpd.end(), 0);

    auto func = PRAGMA_THREADS_FOR {
      for (auto g = start; g < stop; g++) {
        for (sd::LongType p = groupStart[g]; p < groupStart[g + 1]; ++p) {
          const sd::LongType i = order[p];
          NDArray *outSubArr = output(rowIndex[i], std::vector<sd::LongType >({0}));
          NDArray *updSubArr = updates(i, dimsToExcludeUpd);
          outSubArr->applyPairwiseTransform(op, updSubArr);
          delete outSubArr;
          delete updSubArr;
        }
      }
    };

    samediff::Threads::parallel_tad(func, 0, numGroups);
  }
}

///////////////////////////////////////////////////////////////////
// scatterND — cross-backend deterministic contract (CPU / CUDA / Vulkan):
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
  using AccT = typename simdOps::AggregateType<Y>::type;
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

void scatterND(sd::LaunchContext* context, pairwise::Ops op, NDArray& indices, NDArray& updates,
               NDArray& output, const bool lock) {
  if (op != pairwise::Add && op != pairwise::Subtract && op != pairwise::CopyPws)
    THROW_EXCEPTION("scatterND: only Add (scatter_nd/scatter_nd_add), Subtract (scatter_nd_sub) and CopyPws "
                    "(scatter_nd_update) have a defined cross-backend contract");
  if (updates.dataType() != output.dataType())
    THROW_EXCEPTION("scatterND: updates and output must have the same data type");
  if (indices.rankOf() < 1)
    THROW_EXCEPTION("scatterND: indices must have rank >= 1");
  const LongType depth = indices.sizeAt(-1);
  if (depth > output.rankOf())
    THROW_EXCEPTION("scatterND: indices.sizeAt(-1) must not exceed output rank");
  if (updates.rankOf() != indices.rankOf() - 1 + output.rankOf() - depth)
    THROW_EXCEPTION("scatterND: updates rank must equal indices.rank - 1 + output.rank - indices.sizeAt(-1)");
  if (output.isEmpty() || updates.isEmpty()) return;

  BUILD_DOUBLE_SELECTOR(indices.dataType(), updates.dataType(), scatterND_, (op, indices, updates, output),
                        SD_INTEGER_TYPES, SD_NUMERIC_TYPES);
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