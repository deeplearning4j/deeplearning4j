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
// Created by raver119 on 24/09/18.
//
#include <array/NDArrayList.h>
#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#include <array/ArrayOptions.h>
#include <execution/Threads.h>
#include <helpers/shape.h>

#if NOT_EXCLUDED(OP_Where)
#include <ops/declarable/helpers/where.h>

namespace sd {
namespace ops {
namespace helpers {
// A condition element is true when it is non-zero in its own dtype (NaN included), exactly like
// the CUDA kernels' `cond != (T)0`. `index` is a LOGICAL index (e() maps it through the strides).
template <typename C>
static bool conditionAt(NDArray& condition, LongType index) {
  return condition.e<C>(index) != static_cast<C>(0);
}

static bool evaluateConditionValue(NDArray& condition, LongType index) {
  BUILD_SINGLE_SELECTOR(condition.dataType(), return conditionAt, (condition, index), SD_COMMON_TYPES);
}

// Single input where: row r of the [numTrue, rank] output holds the coordinates of the r-th true
// element in C (row-major) logical order, numpy.nonzero's order and the CUDA prefix-sum order.
// Every operand is read and written through its own shape and strides.
template <typename C, typename Z>
static void whereCoordinatesTyped(NDArray& condition, NDArray& output) {
  const auto cond = condition.bufferAsT<C>();
  auto z = output.bufferAsT<Z>();
  const LongType rank = condition.rankOf();
  const LongType* condShape = shape::shapeOf(condition.shapeInfo());
  const LongType* condStride = shape::stride(condition.shapeInfo());
  const LongType* zStride = shape::stride(output.shapeInfo());
  const LongType rows = output.sizeAt(0);
  const LongType length = condition.lengthOf();
  LongType row = 0;
  for (LongType linearIndex = 0; linearIndex < length; linearIndex++) {
    LongType coords[SD_MAX_RANK];
    LongType offset;
    INDEX2COORDS(linearIndex, rank, condShape, coords);
    COORDS2INDEX(rank, condStride, coords, offset);
    if (cond[offset] == static_cast<C>(0)) continue;
    if (row >= rows) THROW_EXCEPTION("where: the condition has more true elements than the output has rows");
    for (LongType f = 0; f < rank; f++) z[row * zStride[0] + f * zStride[1]] = static_cast<Z>(coords[f]);
    row++;
  }
  if (row != rows) THROW_EXCEPTION("where: the condition has fewer true elements than the output has rows");
}

void _where(sd::LaunchContext *context, NDArray &condition, NDArray &output, memory::Workspace *workspace) {
  if (output.isEmpty() || output.lengthOf() == 0) return;
  if (condition.isEmpty() || condition.lengthOf() == 0) return;
  if (output.rankOf() != 2 || output.sizeAt(1) != condition.rankOf())
    THROW_EXCEPTION("where: the single-input output must be [numTrue, conditionRank]");

  NDArray::preparePrimaryUse({&output}, {&condition});
  BUILD_DOUBLE_SELECTOR(condition.dataType(), output.dataType(), whereCoordinatesTyped, (condition, output),
                        SD_COMMON_TYPES, SD_NUMERIC_TYPES);
  NDArray::registerPrimaryUse({&output}, {&condition});
}

//////////////////////////////////////////////////////////////////////////
// 3-input where: z = condition ? x : y with right-aligned broadcasting of every operand into z
// (the op validates that each one broadcasts into z). x, y and z share one dtype X, the CUDA
// kernel's contract. Each element is located through its own operand's shape and strides, so
// views of any layout are exact.
template <typename C, typename X>
static void whereElementWiseTyped(NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
  const auto cond = condition.bufferAsT<C>();
  const auto xBuf = x.bufferAsT<X>();
  const auto yBuf = y.bufferAsT<X>();
  auto zBuf = output.bufferAsT<X>();

  const LongType* condShapeInfo = condition.shapeInfo();
  const LongType* xShapeInfo = x.shapeInfo();
  const LongType* yShapeInfo = y.shapeInfo();
  const LongType* zShapeInfo = output.shapeInfo();
  const LongType condRank = shape::rank(condShapeInfo);
  const LongType xRank = shape::rank(xShapeInfo);
  const LongType yRank = shape::rank(yShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);
  const LongType* condShape = shape::shapeOf(condShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* yShape = shape::shapeOf(yShapeInfo);
  const LongType* zShape = shape::shapeOf(zShapeInfo);
  const LongType* condStride = shape::stride(condShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType* yStride = shape::stride(yShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);
  const bool sameShapes = shape::equalsSoft(condShapeInfo, xShapeInfo) && shape::equalsSoft(xShapeInfo, yShapeInfo) &&
                          shape::equalsSoft(xShapeInfo, zShapeInfo);

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      LongType zCoords[SD_MAX_RANK];
      LongType zOffset, condOffset, xOffset, yOffset;
      INDEX2COORDS(i, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      if (sameShapes) {
        COORDS2INDEX(condRank, condStride, zCoords, condOffset);
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
        COORDS2INDEX(yRank, yStride, zCoords, yOffset);
      } else {
        // Operand dim k is output dim k + (zRank - rank); a size-1 dim always reads coordinate 0.
        LongType condCoords[SD_MAX_RANK];
        LongType xCoords[SD_MAX_RANK];
        LongType yCoords[SD_MAX_RANK];
        for (LongType k = 0; k < condRank; k++)
          condCoords[k] = condShape[k] == 1 ? 0 : zCoords[k + zRank - condRank];
        for (LongType k = 0; k < xRank; k++) xCoords[k] = xShape[k] == 1 ? 0 : zCoords[k + zRank - xRank];
        for (LongType k = 0; k < yRank; k++) yCoords[k] = yShape[k] == 1 ? 0 : zCoords[k + zRank - yRank];
        COORDS2INDEX(condRank, condStride, condCoords, condOffset);
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
      }
      zBuf[zOffset] = cond[condOffset] != static_cast<C>(0) ? xBuf[xOffset] : yBuf[yOffset];
    }
  };
  samediff::Threads::parallel_for(func, 0, shape::length(zShapeInfo));
}

void _whereElementWise(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                        NDArray& output) {
  if (output.isEmpty() || output.lengthOf() == 0) return;

  NDArray::preparePrimaryUse({&output}, {&condition, &x, &y});
  BUILD_DOUBLE_SELECTOR(condition.dataType(), x.dataType(), whereElementWiseTyped, (condition, x, y, output),
                        SD_COMMON_TYPES, SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({&output}, {&condition, &x, &y});
}

//////////////////////////////////////////////////////////////////////////
// Helper for TAD-based where - CPU implementation
void _whereTad(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
               NDArray& output, const std::vector<LongType>& axis) {
  // Early return if output is empty
  if (output.isEmpty() || output.lengthOf() == 0) {
    return;
  }

  condition.syncToHost();

  std::vector<LongType> dimsToExclude;
  for (LongType i = 0; i < x.rankOf(); i++) {
    bool found = false;
    for (auto& a : axis) {
      if (a == i) {
        found = true;
        break;
      }
    }
    if (!found) dimsToExclude.push_back(i);
  }

  auto tadsX = x.allTensorsAlongDimension(dimsToExclude);
  auto tadsY = y.allTensorsAlongDimension(dimsToExclude);
  auto tadsZ = output.allTensorsAlongDimension(dimsToExclude);

  for (LongType e = 0; e < tadsX.size(); e++) {
    bool condVal = evaluateConditionValue(condition, e);
    if (condVal) {
      tadsZ.at(e)->assign(tadsX.at(e));
    } else {
      tadsZ.at(e)->assign(tadsY.at(e));
    }
  }
}

//////////////////////////////////////////////////////////////////////////
// Count true elements - CPU implementation
LongType countTrue(LaunchContext* context, NDArray& condition) {
  if (condition.isEmpty() || condition.lengthOf() == 0) {
    return 0;
  }

  condition.syncToHost();

  LongType count = 0;
  for (LongType i = 0; i < condition.lengthOf(); i++) {
    if (evaluateConditionValue(condition, i)) {
      count++;
    }
  }
  return count;
}

//////////////////////////////////////////////////////////////////////////
// where_np scalar-broadcast path: z[e] = condition[e] ? scalarY : x[e]
// condition and x have the same shape. scalarY is a scalar NDArray.
template <typename T>
static void whereNpScalarBroadcastTyped(NDArray& condition, NDArray& x, NDArray& scalarY,
                                        NDArray& output) {
  const auto len = output.lengthOf();
  const T yValue = scalarY.e<T>(0);

  for (LongType e = 0; e < len; e++) {
    output.p<T>(e, condition.e<bool>(e) ? yValue : x.e<T>(e));
  }
}
BUILD_SINGLE_TEMPLATE(void whereNpScalarBroadcastTyped,
                      (NDArray& condition, NDArray& x, NDArray& scalarY, NDArray& output),
                      SD_COMMON_TYPES);

void _whereNpScalarBroadcast(LaunchContext* context, NDArray& condition, NDArray& x,
                              NDArray& scalarY, NDArray& output) {
  if (output.isEmpty() || output.lengthOf() == 0) return;

  condition.syncToHost();
  x.syncToHost();
  scalarY.syncToHost();

  BUILD_SINGLE_SELECTOR(output.dataType(), whereNpScalarBroadcastTyped,
                        (condition, x, scalarY, output), SD_COMMON_TYPES);

  output.tickWriteHost();
  output.syncToDevice();
}

//////////////////////////////////////////////////////////////////////////
// where_np gather path: z[e] = condition[e] ? y[numMatches++] : x[e]
// condition and x have the same shape; y has lengthOf() == number of true
// elements in condition. The match counter only advances on true.
template <typename T>
static void whereNpGatherTyped(NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
  const auto len = output.lengthOf();
  LongType numMatches = 0;

  for (LongType e = 0; e < len; e++) {
    if (condition.e<bool>(e)) {
      output.p<T>(e, y.e<T>(numMatches++));
    } else {
      output.p<T>(e, x.e<T>(e));
    }
  }
}
BUILD_SINGLE_TEMPLATE(void whereNpGatherTyped,
                      (NDArray& condition, NDArray& x, NDArray& y, NDArray& output),
                      SD_COMMON_TYPES);

void _whereNpGather(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                    NDArray& output) {
  if (output.isEmpty() || output.lengthOf() == 0) return;

  condition.syncToHost();
  x.syncToHost();
  y.syncToHost();

  BUILD_SINGLE_SELECTOR(output.dataType(), whereNpGatherTyped,
                        (condition, x, y, output), SD_COMMON_TYPES);

  output.tickWriteHost();
  output.syncToDevice();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
