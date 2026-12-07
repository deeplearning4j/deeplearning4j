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
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_where_np) || NOT_EXCLUDED(OP_select)
#include <ops/declarable/helpers/where.h>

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

inline bool whereDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void whereRunSpinOrParallel_(LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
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
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

}  // namespace

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
// A condition element is true when it is non-zero in its own dtype (NaN included), exactly like
// the CUDA kernels' `cond != (T)0`. `index` is a LOGICAL index (e() maps it through the strides).
// Dispatched over the full SD_COMMON_TYPES list rather than a hardcoded switch, so HALF, BFLOAT16,
// UINT16/32/64 and friends are read in their own type instead of silently falling through to the
// int32_t reinterpretation a partial switch's default case would apply.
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
  const C zero = static_cast<C>(0);
  const bool condDenseC = whereDenseC_(condition.shapeInfo());
  const LongType zStr0 = zStride[0];
  const LongType zStr1 = zStride[1];
  LongType row = 0;

  if (condDenseC) {
    LongType coords[SD_MAX_RANK];
    for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
      if (cond[linearIndex] == zero) continue;
      if (row >= rows) THROW_EXCEPTION("where: the condition has more true elements than the output has rows");
      INDEX2COORDS(linearIndex, rank, condShape, coords);
      Z* zRow = z + row * zStr0;
      if (zStr1 == 1) {
        for (LongType f = 0; f < rank; ++f) zRow[f] = static_cast<Z>(coords[f]);
      } else {
        for (LongType f = 0; f < rank; ++f) zRow[f * zStr1] = static_cast<Z>(coords[f]);
      }
      ++row;
    }
  } else {
    LongType coords[SD_MAX_RANK];
    for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
      LongType offset;
      INDEX2COORDS(linearIndex, rank, condShape, coords);
      COORDS2INDEX(rank, condStride, coords, offset);
      if (cond[offset] == zero) continue;
      if (row >= rows) THROW_EXCEPTION("where: the condition has more true elements than the output has rows");
      for (LongType f = 0; f < rank; ++f) z[row * zStr0 + f * zStr1] = static_cast<Z>(coords[f]);
      ++row;
    }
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
static void whereElementWiseTyped(NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                                  bool selectSlices) {
  const auto cond = condition.bufferAsT<C>();
  const auto xBuf = x.bufferAsT<X>();
  const auto yBuf = y.bufferAsT<X>();
  auto zBuf = output.bufferAsT<X>();

  const LongType* condShapeInfo = condition.shapeInfo();
  const LongType* xShapeInfo = x.shapeInfo();
  const LongType* yShapeInfo = y.shapeInfo();
  const LongType* zShapeInfo = output.shapeInfo();
  const LongType zLen = shape::length(zShapeInfo);
  if (zLen == 0) return;

  const size_t totalBytes = static_cast<size_t>(zLen) * (sizeof(X) * 3 + sizeof(C));
  const bool sameShapes = shape::equalsSoft(condShapeInfo, xShapeInfo) && shape::equalsSoft(xShapeInfo, yShapeInfo) &&
                          shape::equalsSoft(xShapeInfo, zShapeInfo);
  const bool allDenseC = whereDenseC_(condShapeInfo) && whereDenseC_(xShapeInfo) &&
                         whereDenseC_(yShapeInfo) && whereDenseC_(zShapeInfo);

  // Fast path 1: same-shape dense C-order elementwise select.
  if (!selectSlices && sameShapes && allDenseC) {
    whereRunSpinOrParallel_(zLen, totalBytes, [=](LongType start, LongType stop) {
      const C zero = static_cast<C>(0);
      for (LongType i = start; i < stop; ++i) {
        zBuf[i] = cond[i] != zero ? xBuf[i] : yBuf[i];
      }
    });
    return;
  }

  // Fast path 2: slice-select along axis 0 on dense C-order operands.
  if (selectSlices && allDenseC) {
    const LongType zRank = shape::rank(zShapeInfo);
    const LongType numSlices = zRank == 0 ? 1 : shape::sizeAt(zShapeInfo, 0);
    const LongType sliceLen = numSlices > 0 ? (zLen / numSlices) : 0;
    const size_t sliceBytes = static_cast<size_t>(sliceLen) * sizeof(X);
    whereRunSpinOrParallel_(numSlices, totalBytes, [=](LongType start, LongType stop) {
      const C zero = static_cast<C>(0);
      for (LongType s = start; s < stop; ++s) {
        const X* src = (cond[s] != zero ? xBuf : yBuf) + s * sliceLen;
        std::memcpy(zBuf + s * sliceLen, src, sliceBytes);
      }
    });
    return;
  }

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

  whereRunSpinOrParallel_(zLen, totalBytes, [=](LongType start, LongType stop) {
    const C zero = static_cast<C>(0);
    for (LongType i = start; i < stop; ++i) {
      LongType zCoords[SD_MAX_RANK];
      LongType zOffset, condOffset, xOffset, yOffset;
      INDEX2COORDS(i, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      if (selectSlices) {
        LongType condCoords[SD_MAX_RANK];
        const LongType slice = zRank == 0 ? 0 : zCoords[0];
        INDEX2COORDS(slice, condRank, condShape, condCoords);
        COORDS2INDEX(condRank, condStride, condCoords, condOffset);
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
        COORDS2INDEX(yRank, yStride, zCoords, yOffset);
      } else if (sameShapes) {
        COORDS2INDEX(condRank, condStride, zCoords, condOffset);
        COORDS2INDEX(xRank, xStride, zCoords, xOffset);
        COORDS2INDEX(yRank, yStride, zCoords, yOffset);
      } else {
        // Operand dim k is output dim k + (zRank - rank); a size-1 dim always reads coordinate 0.
        LongType condCoords[SD_MAX_RANK];
        LongType xCoords[SD_MAX_RANK];
        LongType yCoords[SD_MAX_RANK];
        for (LongType k = 0; k < condRank; ++k)
          condCoords[k] = condShape[k] == 1 ? 0 : zCoords[k + zRank - condRank];
        for (LongType k = 0; k < xRank; ++k) xCoords[k] = xShape[k] == 1 ? 0 : zCoords[k + zRank - xRank];
        for (LongType k = 0; k < yRank; ++k) yCoords[k] = yShape[k] == 1 ? 0 : zCoords[k + zRank - yRank];
        COORDS2INDEX(condRank, condStride, condCoords, condOffset);
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
      }
      zBuf[zOffset] = cond[condOffset] != zero ? xBuf[xOffset] : yBuf[yOffset];
    }
  });
}

void _whereElementWise(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                        NDArray& output, bool selectSlices) {
  if (output.isEmpty() || output.lengthOf() == 0) return;

  NDArray::preparePrimaryUse({&output}, {&condition, &x, &y});
  BUILD_DOUBLE_SELECTOR(condition.dataType(), x.dataType(), whereElementWiseTyped,
                        (condition, x, y, output, selectSlices),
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

#endif  // OP_Where

// Count and coordinate traversal use C-logical indices, not an array's storage order.
template <typename T>
static LongType countTrueTyped(NDArray& condition) {
  const LongType len = condition.lengthOf();
  if (len == 0) return 0;
  const auto buffer = condition.bufferAsT<T>();
  const T zero = static_cast<T>(0);

  if (whereDenseC_(condition.shapeInfo())) {
    if (len <= 8192) {
      LongType matches = 0;
      for (LongType e = 0; e < len; ++e) matches += buffer[e] != zero;
      return matches;
    }
    auto count = PRAGMA_REDUCE_LONG {
      LongType matches = 0;
      for (LongType e = start; e < stop; e += increment) {
        matches += buffer[e] != zero;
      }
      return matches;
    };
    return samediff::Threads::parallel_long(count, LAMBDA_SUML, 0, len);
  }

  const auto rank = condition.rankOf();
  const auto dims = condition.shapeOf();
  const auto strides = condition.stridesOf();
  auto count = PRAGMA_REDUCE_LONG {
    LongType matches = 0;
    for (LongType e = start; e < stop; e += increment) {
      LongType coords[SD_MAX_RANK], offset;
      INDEX2COORDS(e, rank, dims, coords);
      COORDS2INDEX(rank, strides, coords, offset);
      matches += buffer[offset] != zero;
    }
    return matches;
  };
  return samediff::Threads::parallel_long(count, LAMBDA_SUML, 0, len);
}
BUILD_SINGLE_TEMPLATE(LongType countTrueTyped, (NDArray& condition), SD_COMMON_TYPES);

LongType countTrue(LaunchContext* context, NDArray& condition) {
  if (condition.isEmpty()) return 0;
  NDArray::preparePrimaryUse({}, {&condition});
  LongType result = 0;
  BUILD_SINGLE_SELECTOR(condition.dataType(), result = countTrueTyped, (condition), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({}, {&condition});
  return result;
}

#if NOT_EXCLUDED(OP_where_np)
// Output storage is X by the op contract; replacement storage Y is independently dispatched.
template <typename X, typename Y>
static void whereNpSelectTyped(NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                               bool rowMask, bool scalarY) {
  const LongType length = x.lengthOf();
  if (length == 0) return;
  const auto cond = condition.bufferAsT<bool>();
  const auto xb = x.bufferAsT<X>();
  const auto yb = y.isEmpty() ? nullptr : y.bufferAsT<Y>();
  auto zb = output.bufferAsT<X>();

  const bool condDenseC = whereDenseC_(condition.shapeInfo());
  const bool xDenseC = whereDenseC_(x.shapeInfo());
  const bool zDenseC = whereDenseC_(output.shapeInfo());
  const bool yDenseC = y.isEmpty() || scalarY || whereDenseC_(y.shapeInfo());
  const size_t totalBytes = static_cast<size_t>(length) * (sizeof(X) * 2 + sizeof(bool));

  if (condDenseC && xDenseC && zDenseC && yDenseC) {
    if (!rowMask && scalarY) {
      const X yVal = static_cast<X>(yb[0]);
      whereRunSpinOrParallel_(length, totalBytes, [=](LongType start, LongType stop) {
        for (LongType e = start; e < stop; ++e) {
          zb[e] = cond[e] ? yVal : xb[e];
        }
      });
      return;
    }
    if (!rowMask && !scalarY) {
      LongType matches = 0;
      for (LongType e = 0; e < length; ++e) {
        zb[e] = cond[e] ? static_cast<X>(yb[matches++]) : xb[e];
      }
      return;
    }
    if (rowMask) {
      const LongType rows = x.rankOf() == 0 ? 1 : x.sizeAt(0);
      const LongType rowLen = rows > 0 ? (length / rows) : 0;
      whereRunSpinOrParallel_(rows, totalBytes, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
          const LongType base = r * rowLen;
          if (!cond[r]) {
            for (LongType c = 0; c < rowLen; ++c) zb[base + c] = static_cast<X>(yb[base + c]);
          } else {
            std::memcpy(zb + base, xb + base, static_cast<size_t>(rowLen) * sizeof(X));
          }
        }
      });
      return;
    }
  }

  const auto rank = x.rankOf();
  const auto dims = x.shapeOf();
  const auto cs = condition.stridesOf();
  const auto xs = x.stridesOf();
  const auto ys = y.stridesOf();
  const auto zs = output.stridesOf();
  const auto cr = condition.rankOf();
  const auto cd = condition.shapeOf();
  const auto yr = y.rankOf();
  const auto yd = y.shapeOf();
  LongType matches = 0;
  for (LongType e = 0; e < length; ++e) {
    LongType coords[SD_MAX_RANK], co, xo, zo;
    INDEX2COORDS(e, rank, dims, coords);
    COORDS2INDEX(rank, xs, coords, xo);
    COORDS2INDEX(rank, zs, coords, zo);
    if (rowMask) {
      LongType cc[SD_MAX_RANK];
      const LongType row = coords[0];
      INDEX2COORDS(row, cr, cd, cc);
      COORDS2INDEX(cr, cs, cc, co);
    } else {
      COORDS2INDEX(rank, cs, coords, co);
    }
    const bool useY = rowMask ? !cond[co] : cond[co];
    if (useY) {
      LongType yo = 0;
      if (rowMask) {
        COORDS2INDEX(rank, ys, coords, yo);
      } else if (!scalarY) {
        LongType yc[SD_MAX_RANK];
        const LongType replacement = matches++;
        INDEX2COORDS(replacement, yr, yd, yc);
        COORDS2INDEX(yr, ys, yc, yo);
      }
      zb[zo] = static_cast<X>(yb[yo]);
    } else {
      zb[zo] = xb[xo];
    }
  }
}
BUILD_DOUBLE_TEMPLATE(void whereNpSelectTyped,
                      (NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                       bool rowMask, bool scalarY), SD_COMMON_TYPES, SD_COMMON_TYPES);

static void whereNpSelect(NDArray& condition, NDArray& x, NDArray& y, NDArray& output, bool rowMask) {
  if (output.isEmpty()) return;
  NDArray::preparePrimaryUse({&output}, {&condition, &x, &y});
  BUILD_DOUBLE_SELECTOR(x.dataType(), y.dataType(), whereNpSelectTyped,
                        (condition, x, y, output, rowMask, y.isScalar()), SD_COMMON_TYPES, SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({&output}, {&condition, &x, &y});
}

void _whereNpScalarBroadcast(LaunchContext* context, NDArray& condition, NDArray& x,
                              NDArray& scalarY, NDArray& output) {
  whereNpSelect(condition, x, scalarY, output, false);
}

void _whereNpGather(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
  whereNpSelect(condition, x, y, output, false);
}

void _whereNpRows(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
  whereNpSelect(condition, x, y, output, true);
}

void _whereNpCoordinates(LaunchContext* context, NDArray& condition, const std::vector<NDArray*>& outputs) {
  if (outputs.empty() || outputs[0]->isEmpty()) return;
  NDArray::preparePrimaryUse(outputs, {&condition});
  const auto cond = condition.bufferAsT<bool>();
  std::vector<LongType*> buffers;
  for (auto output : outputs) buffers.push_back(output->bufferAsT<LongType>());
  const auto rank = condition.rankOf();
  const auto dims = condition.shapeOf();
  const auto strides = condition.stridesOf();
  std::vector<LongType> outputStrides;
  for (auto output : outputs) outputStrides.push_back(output->stridesOf()[0]);
  const LongType condLen = condition.lengthOf();
  LongType match = 0;
  if (whereDenseC_(condition.shapeInfo())) {
    LongType coords[SD_MAX_RANK];
    for (LongType e = 0; e < condLen; ++e) {
      if (!cond[e]) continue;
      INDEX2COORDS(e, rank, dims, coords);
      for (LongType axis = 0; axis < rank; ++axis)
        buffers[axis][match * outputStrides[axis]] = coords[axis];
      ++match;
    }
  } else {
    for (LongType e = 0; e < condLen; ++e) {
      LongType coords[SD_MAX_RANK], offset;
      INDEX2COORDS(e, rank, dims, coords);
      COORDS2INDEX(rank, strides, coords, offset);
      if (!cond[offset]) continue;
      for (LongType axis = 0; axis < rank; ++axis)
        buffers[axis][match * outputStrides[axis]] = coords[axis];
      ++match;
    }
  }
  NDArray::registerPrimaryUse(outputs, {&condition});
}
#endif  // OP_where_np

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
