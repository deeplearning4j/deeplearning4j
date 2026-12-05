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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//
#include <helpers/Loops.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/transforms.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <vector>
#if NOT_EXCLUDED(OP_scatter_update)
namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static void scatterSimpleCopy(NDArray& input, NDArray& updates, NDArray& indices,
                              const std::vector<LongType>& tadDimensions) {
  if (tadDimensions.empty()) {
    THROW_EXCEPTION("helpers::scatterSimple: TAD dimensions must not be empty for copy operation");
  }

  auto tadPack =
      ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), const_cast<LongType*>(tadDimensions.data()),
                                                        tadDimensions.size());
  auto* tadShapeInfo = tadPack->primaryShapeInfo();
  auto* tadOffsets = tadPack->primaryOffsets();
  const auto numTads = tadPack->numberOfTads();
  const auto tadLen = shape::length(tadShapeInfo);
  const auto tadRank = shape::rank(tadShapeInfo);
  const auto* tadShape = shape::shapeOf(tadShapeInfo);
  const auto* tadStride = shape::stride(tadShapeInfo);

  if (indices.lengthOf() != updates.lengthOf()) {
    THROW_EXCEPTION("helpers::scatterSimple: indices and updates must have the same length");
  }
  if (indices.lengthOf() != numTads) {
    THROW_EXCEPTION("helpers::scatterSimple: number of indices/updates must match number of TADs");
  }

  auto* inputBuffer = input.bufferAsT<T>();

  auto func = PRAGMA_THREADS_FOR {
    for (auto t = start; t < stop; t++) {
      const auto localIndex = indices.t<sd::LongType>(t);
      if (localIndex < 0 || localIndex >= tadLen) {
        THROW_EXCEPTION("helpers::scatterSimple: local index is out of bounds for TAD length");
      }

      sd::LongType coords[SD_MAX_RANK];
      sd::LongType localOffset = 0;
      INDEX2COORDS(localIndex, tadRank, tadShape, coords);
      COORDS2INDEX(tadRank, tadStride, coords, localOffset);

      inputBuffer[tadOffsets[t] + localOffset] = updates.e<T>(t);
    }
  };

  samediff::Threads::parallel_for(func, 0, numTads);
}

//////////////////////////////////////////////////////////////////////////
// Applies the grouped entries: item (g, k) owns element k (C order over the
// TAD's own shape) of group g's target TAD and applies the group's rows to it
// in ascending entry order with the CUDA kernel's per-element expressions, so
// every z element has one writer and the result is deterministic.
template <typename T>
static void scatterUpdateTads(NDArray& input, NDArray& updates, const LongType opCode, TadPack& packX,
                              TadPack& packY, const LongType* indices, const std::vector<LongType>& order,
                              const std::vector<LongType>& groupStarts) {
  auto* x = input.bufferAsT<T>();
  const auto* y = updates.bufferAsT<T>();
  const LongType* xTadShapeInfo = packX.primaryShapeInfo();
  const LongType* yTadShapeInfo = packY.primaryShapeInfo();
  const LongType* xTadOffsets = packX.primaryOffsets();
  const LongType* yTadOffsets = packY.primaryOffsets();
  const LongType xRank = shape::rank(xTadShapeInfo);
  const LongType yRank = shape::rank(yTadShapeInfo);
  const LongType* xShape = shape::shapeOf(xTadShapeInfo);
  const LongType* yShape = shape::shapeOf(yTadShapeInfo);
  const LongType* xStride = shape::stride(xTadShapeInfo);
  const LongType* yStride = shape::stride(yTadShapeInfo);
  const LongType tadLength = shape::length(xTadShapeInfo);
  const LongType numGroups = static_cast<LongType>(groupStarts.size()) - 1;

  auto func = PRAGMA_THREADS_FOR {
    LongType xCoords[SD_MAX_RANK];
    LongType yCoords[SD_MAX_RANK];
    for (auto item = start; item < stop; item++) {
      const LongType g = item / tadLength;
      const LongType linearIndex = item % tadLength;
      LongType xOffset;
      LongType yOffset;
      INDEX2COORDS(linearIndex, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(linearIndex, yRank, yShape, yCoords);
      COORDS2INDEX(yRank, yStride, yCoords, yOffset);
      T* target = x + xTadOffsets[indices[order[groupStarts[g]]]] + xOffset;
      for (LongType p = groupStarts[g]; p < groupStarts[g + 1]; p++) {
        const T value = y[yTadOffsets[order[p]] + yOffset];
        switch (opCode) {
          case 0: *target += value; break;
          case 1: *target -= value; break;
          case 2: *target *= value; break;
          // sd_quotient: integer x / 0 = 0 and MIN / -1 = MIN, where C's / traps (SIGFPE).
          case 3: *target = sd::math::sd_quotient<T>(*target, value); break;
          case 4: *target = value - *target; break;
          case 5: *target = sd::math::sd_quotient<T>(value, *target); break;
          case 6: *target = value; break;
          default: break;
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, numGroups * tadLength);
}

//////////////////////////////////////////////////////////////////////////
// IArgs: opCode, numOfDims, dims..., numOfInd, indices... -- the CUDA helper's
// contract (helpers/cuda/scatter_update.cu): the sub-arrays are each operand's
// ConstantTadHelper TADs over `dims` (no dims or the lone -1 / SD_MAX_INT
// sentinel = the whole array, negative dims counted from the end of THAT
// operand's rank, repeats collapsed, a rank-0 operand = one scalar TAD), TADs
// numbered in C order over the outer dims; entry e pairs operand TAD
// indices[e] with updates TAD e element by element in C order over each TAD's
// own shape. The DECLARED index count is used and validated; an unknown
// opCode or a TAD-length mismatch leaves the seed. Duplicate indices apply
// in ascending index-position order: entries are stably grouped by target,
// (group, element) items run in parallel (disjoint z elements) and each item
// applies its group's rows serially -- CUDA's per-block owner loop.
void scatterUpdate(sd::LaunchContext* context, NDArray& input, NDArray& updates, const std::vector<LongType>* intArgs) {
  const auto numArgs = static_cast<sd::LongType>(intArgs->size());
  if (numArgs < 2) THROW_EXCEPTION("scatterUpdate: IArgs need an op code and a TAD dimension count");
  const sd::LongType opCode = (*intArgs)[0];
  const sd::LongType numOfDims = (*intArgs)[1];
  if (numOfDims < 0 || numOfDims > numArgs - 3) {
    THROW_EXCEPTION("scatterUpdate: IArgs do not hold the declared TAD dimensions and the index count");
  }
  std::vector<sd::LongType> tadDimensions(intArgs->begin() + 2, intArgs->begin() + 2 + numOfDims);
  const sd::LongType numOfInd = (*intArgs)[2 + numOfDims];

  auto packX = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), &tadDimensions);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(updates.shapeInfo(), &tadDimensions);

  if (numOfInd <= 0) return;
  if (numOfInd > numArgs - 3 - numOfDims) THROW_EXCEPTION("scatterUpdate: IArgs hold fewer indices than declared");
  const sd::LongType* indices = intArgs->data() + 3 + numOfDims;

  // Same host validation as the CUDA helper: every index must name an operand
  // TAD and every index position an updates TAD.
  const sd::LongType inputTads = packX->numberOfTads();
  if (packY->numberOfTads() < numOfInd) THROW_EXCEPTION("scatterUpdate: updates have fewer sub-arrays than indices");
  for (sd::LongType e = 0; e < numOfInd; e++) {
    if (indices[e] < 0 || indices[e] >= inputTads) {
      THROW_EXCEPTION("scatterUpdate: index is outside the operand's sub-array range");
    }
  }

  // CUDA: an unknown opCode skips every entry, and so does a TAD length
  // mismatch (the kernel's arrLenX != arrLenY return).
  if (opCode < 0 || opCode > 6) return;
  if (shape::length(packX->primaryShapeInfo()) != shape::length(packY->primaryShapeInfo())) return;

  // Stable grouping by target: ascending index position within each group.
  std::vector<sd::LongType> order(static_cast<size_t>(numOfInd));
  std::iota(order.begin(), order.end(), static_cast<sd::LongType>(0));
  std::stable_sort(order.begin(), order.end(),
                   [indices](sd::LongType a, sd::LongType b) { return indices[a] < indices[b]; });
  std::vector<sd::LongType> groupStarts;
  for (sd::LongType p = 0; p < numOfInd; p++) {
    if (p == 0 || indices[order[p]] != indices[order[p - 1]]) groupStarts.push_back(p);
  }
  groupStarts.push_back(numOfInd);

  BUILD_SINGLE_SELECTOR(input.dataType(), scatterUpdateTads,
                        (input, updates, opCode, *packX, *packY, indices, order, groupStarts), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
void scatterSimple(sd::LaunchContext* context, const int opId, NDArray& input, NDArray& updates,
                   NDArray& indices, const std::vector<LongType>& dimensions) {
  switch (opId) {
    case 6: {  // copy
      BUILD_SINGLE_SELECTOR(input.dataType(), scatterSimpleCopy, (input, updates, indices, dimensions), SD_COMMON_TYPES);
    } break;

    default:
      THROW_EXCEPTION("helpers::scatterSimple: operation is not implemented for given id !");
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
