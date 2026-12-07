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
//  @author sgazeos@gmail.com
//
#include <execution/Threads.h>
#include <ops/declarable/helpers/roll.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_roll)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void rollRunSpinOrParallel_(LongType length, Fn&& fn) {
  if (length <= 8192) {
    if (length > 0) fn(0, length);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType length;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->length / c->numTasks;
    const LongType rem = c->length % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (length <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({length, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, length, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(length, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, length, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, length, 1, std::min<LongType>(length, physMax));
}
}  // namespace

static LongType normalizedShift(LongType shift, LongType dimension) {
  if (dimension <= 1) return 0;
  shift %= dimension;
  return shift < 0 ? shift + dimension : shift;
}

template <typename T>
static void snapshotCOrder(NDArray* input, T* snapshot) {
  const auto length = input->lengthOf();
  if (input->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(input->shapeInfo()))) {
    std::memcpy(snapshot, input->bufferAsT<T>(), static_cast<size_t>(length) * sizeof(T));
    return;
  }
  const auto rank = input->rankOf();
  const auto shape = input->shapeOf();
  const auto strides = input->stridesOf();
  const auto buffer = input->bufferAsT<T>();

  rollRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
    for (LongType e = start; e < stop; ++e) {
      LongType coords[SD_MAX_RANK];
      LongType offset;
      INDEX2COORDS(e, rank, shape, coords);
      COORDS2INDEX(rank, strides, coords, offset);
      snapshot[static_cast<size_t>(e)] = buffer[offset];
    }
  });
}

template <typename T>
static void rollFunctorLinear_(NDArray* input, NDArray* output, LongType shift, bool inplace) {
  const auto length = input->lengthOf();
  if (length == 0) return;

  NDArray::preparePrimaryUse({output}, {input});
  const auto actualShift = normalizedShift(shift, length);
  const bool denseIn =
      input->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(input->shapeInfo()));
  const bool denseOut =
      output->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(output->shapeInfo()));

  if (!inplace && denseIn && denseOut && input->buffer() != output->buffer()) {
    const T* inBuf = input->bufferAsT<T>();
    T* outBuf = output->bufferAsT<T>();
    if (actualShift == 0) {
      std::memcpy(outBuf, inBuf, static_cast<size_t>(length) * sizeof(T));
    } else {
      const LongType tail = length - actualShift;
      std::memcpy(outBuf, inBuf + tail, static_cast<size_t>(actualShift) * sizeof(T));
      std::memcpy(outBuf + actualShift, inBuf, static_cast<size_t>(tail) * sizeof(T));
    }
    NDArray::registerPrimaryUse({output}, {input});
    return;
  }

  T* snapshot = nullptr;
  if (inplace) {
    snapshot = new T[static_cast<size_t>(length)];
    snapshotCOrder(input, snapshot);
  }

  const auto inputRank = input->rankOf();
  const auto inputShape = input->shapeOf();
  const auto inputStrides = input->stridesOf();
  const auto inputBuffer = input->bufferAsT<T>();
  const auto outputRank = output->rankOf();
  const auto outputShape = output->shapeOf();
  const auto outputStrides = output->stridesOf();
  auto outputBuffer = output->bufferAsT<T>();

  if (inplace && denseOut) {
    const T* src = snapshot;
    if (actualShift == 0) {
      std::memcpy(outputBuffer, src, static_cast<size_t>(length) * sizeof(T));
    } else {
      const LongType tail = length - actualShift;
      std::memcpy(outputBuffer, src + tail, static_cast<size_t>(actualShift) * sizeof(T));
      std::memcpy(outputBuffer + actualShift, src, static_cast<size_t>(tail) * sizeof(T));
    }
    delete[] snapshot;
    NDArray::registerPrimaryUse({output}, {input});
    return;
  }

  rollRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
    for (LongType e = start; e < stop; ++e) {
      const auto sourceIndex = (e + length - actualShift) % length;
      T value;
      if (inplace) {
        value = snapshot[static_cast<size_t>(sourceIndex)];
      } else {
        LongType inputCoords[SD_MAX_RANK];
        LongType inputOffset;
        INDEX2COORDS(sourceIndex, inputRank, inputShape, inputCoords);
        COORDS2INDEX(inputRank, inputStrides, inputCoords, inputOffset);
        value = inputBuffer[inputOffset];
      }

      LongType outputCoords[SD_MAX_RANK];
      LongType outputOffset;
      INDEX2COORDS(e, outputRank, outputShape, outputCoords);
      COORDS2INDEX(outputRank, outputStrides, outputCoords, outputOffset);
      outputBuffer[outputOffset] = value;
    }
  });
  delete[] snapshot;
  NDArray::registerPrimaryUse({output}, {input});
}

template <typename T>
static void rollFunctorFull_(NDArray* input, NDArray* output, const std::vector<LongType>& shifts,
                             const std::vector<LongType>& axes, bool inplace) {
  const auto length = input->lengthOf();
  if (length == 0) return;

  NDArray::preparePrimaryUse({output}, {input});

  const auto rank = output->rankOf();
  const auto shape = output->shapeOf();
  const auto inputBuffer = input->bufferAsT<T>();
  auto outputBuffer = output->bufferAsT<T>();

  std::vector<LongType> normShifts(axes.size());
  for (size_t i = 0; i < axes.size(); ++i) {
    normShifts[i] = normalizedShift(shifts[i], shape[axes[i]]);
  }

  // Single-axis dense C-order fast path: pure row memcpy (out-of-place) or zero-alloc std::rotate (in-place).
  const bool inputDenseC =
      (input->rankOf() <= 1 || input->ordering() == 'c') &&
      shape::strideDescendingCAscendingF(const_cast<LongType*>(input->shapeInfo()));
  const bool outputDenseC =
      (rank <= 1 || output->ordering() == 'c') &&
      shape::strideDescendingCAscendingF(const_cast<LongType*>(output->shapeInfo()));
  if (axes.size() == 1 && inputDenseC && outputDenseC && shape::equalsSoft(input->shapeInfo(), output->shapeInfo())) {
    const LongType axis = axes[0];
    if (axis >= 0 && axis < rank) {
      const LongType shift = normShifts[0];
      if (shift == 0) {
        if (!inplace && inputBuffer != outputBuffer) {
          std::memcpy(outputBuffer, inputBuffer, static_cast<size_t>(length) * sizeof(T));
        }
        NDArray::registerPrimaryUse({output}, {input});
        return;
      }
      LongType outer = 1;
      for (LongType d = 0; d < axis; ++d) outer *= shape[d];
      const LongType dim = shape[axis];
      LongType inner = 1;
      for (LongType d = axis + 1; d < rank; ++d) inner *= shape[d];
      const LongType rowElems = dim * inner;
      const LongType headElems = shift * inner;
      const LongType tailElems = (dim - shift) * inner;

      if (inplace || inputBuffer == outputBuffer) {
        auto doRows = [&](LongType start, LongType stop) {
          for (LongType o = start; o < stop; ++o) {
            T* row = outputBuffer + o * rowElems;
            std::rotate(row, row + tailElems, row + rowElems);
          }
        };
        if (length <= 8192 || outer <= 1) {
          doRows(0, outer);
        } else {
          rollRunSpinOrParallel_(outer, doRows);
        }
      } else {
        const size_t headBytes = static_cast<size_t>(headElems) * sizeof(T);
        const size_t tailBytes = static_cast<size_t>(tailElems) * sizeof(T);
        auto doRows = [&](LongType start, LongType stop) {
          for (LongType o = start; o < stop; ++o) {
            const T* srcRow = inputBuffer + o * rowElems;
            T* dstRow = outputBuffer + o * rowElems;
            std::memcpy(dstRow, srcRow + tailElems, headBytes);
            std::memcpy(dstRow + headElems, srcRow, tailBytes);
          }
        };
        if (length <= 8192 || outer <= 1) {
          doRows(0, outer);
        } else {
          rollRunSpinOrParallel_(outer, doRows);
        }
      }
      NDArray::registerPrimaryUse({output}, {input});
      return;
    }
  }

  T* snapshot = nullptr;
  if (inplace) {
    snapshot = new T[static_cast<size_t>(length)];
    snapshotCOrder(input, snapshot);
  }

  const auto inputStrides = input->stridesOf();
  const auto outputStrides = output->stridesOf();

  rollRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
    for (LongType e = start; e < stop; ++e) {
      LongType outputCoords[SD_MAX_RANK];
      LongType sourceCoords[SD_MAX_RANK];
      INDEX2COORDS(e, rank, shape, outputCoords);
      for (LongType d = 0; d < rank; ++d) sourceCoords[d] = outputCoords[d];

      for (size_t i = 0; i < axes.size(); ++i) {
        const auto axis = axes[i];
        const auto dimension = shape[axis];
        sourceCoords[axis] = (sourceCoords[axis] + dimension - normShifts[i]) % dimension;
      }

      T value;
      if (inplace) {
        LongType sourceIndex = 0;
        for (LongType dimension = 0; dimension < rank; ++dimension) {
          sourceIndex = sourceIndex * shape[dimension] + sourceCoords[dimension];
        }
        value = snapshot[static_cast<size_t>(sourceIndex)];
      } else {
        LongType inputOffset;
        COORDS2INDEX(rank, inputStrides, sourceCoords, inputOffset);
        value = inputBuffer[inputOffset];
      }

      LongType outputOffset;
      COORDS2INDEX(rank, outputStrides, outputCoords, outputOffset);
      outputBuffer[outputOffset] = value;
    }
  });
  delete[] snapshot;
  NDArray::registerPrimaryUse({output}, {input});
}

void rollFunctorFull(sd::LaunchContext* context, NDArray* input, NDArray* output,
                     const std::vector<LongType>& shifts, const std::vector<LongType>& axes, bool inplace) {
  BUILD_SINGLE_SELECTOR(input->dataType(), rollFunctorFull_, (input, output, shifts, axes, inplace), SD_COMMON_TYPES);
}

void rollFunctorLinear(sd::LaunchContext* context, NDArray* input, NDArray* output, LongType shift, bool inplace) {
  BUILD_SINGLE_SELECTOR(input->dataType(), rollFunctorLinear_, (input, output, shift, inplace), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE(void rollFunctorLinear_, (NDArray* input, NDArray* output, LongType shift, bool inplace),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void rollFunctorFull_,
                      (NDArray* input, NDArray* output, const std::vector<LongType>& shifts,
                       const std::vector<LongType>& axes, bool inplace),
                      SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif