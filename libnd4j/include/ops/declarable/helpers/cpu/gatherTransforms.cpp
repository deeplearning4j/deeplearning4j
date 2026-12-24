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
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/transforms.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <system/selective_rendering.h>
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

inline bool gatherTfmDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void gatherTfmRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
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
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

}  // namespace

////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void gatherND_(NDArray& input, NDArray& indices, NDArray& output) {
  const sd::LongType zLen = output.lengthOf();
  if (zLen <= 0) return;

  const X* x = reinterpret_cast<X*>(input.buffer());
  const Y* y = reinterpret_cast<Y*>(indices.buffer());
  X* z = reinterpret_cast<X*>(output.buffer());

  const sd::LongType xRank = input.rankOf();
  const sd::LongType yRank = indices.rankOf();
  const sd::LongType zRank = output.rankOf();
  const sd::LongType yLastDim = indices.sizeAt(-1);
  const sd::LongType* inputShape = shape::shapeOf(input.shapeInfo());
  const sd::LongType* inputStride = shape::stride(input.shapeInfo());
  const size_t totalBytes = static_cast<size_t>(zLen) * sizeof(X) * 2;

  // Dense C-order tuple-wise slice memcpy fast path: resolves each index tuple once and copies
  // (or zero-fills per ADR 0128) its entire contiguous output slice.
  if (yLastDim > 0 && yLastDim <= xRank && gatherTfmDenseC_(input.shapeInfo()) &&
      gatherTfmDenseC_(indices.shapeInfo()) && gatherTfmDenseC_(output.shapeInfo())) {
    const sd::LongType numTuples = indices.lengthOf() / yLastDim;
    sd::LongType sliceLen = 1;
    for (sd::LongType d = yLastDim; d < xRank; ++d) sliceLen *= inputShape[d];
    if (numTuples * sliceLen == zLen) {
      const size_t sliceBytes = static_cast<size_t>(sliceLen) * sizeof(X);
      const X zero = static_cast<X>(0);
      gatherTfmRunSpinOrParallel_(numTuples, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType t = start; t < stop; ++t) {
          const Y* tup = y + t * yLastDim;
          bool outOfRange = false;
          sd::LongType xBase = 0;
          for (sd::LongType j = 0; j < yLastDim; ++j) {
            const sd::LongType idx = static_cast<sd::LongType>(tup[j]);
            if (idx < 0 || idx >= inputShape[j]) {
              outOfRange = true;
              break;
            }
            xBase += idx * inputStride[j];
          }
          X* dst = z + t * sliceLen;
          if (outOfRange) {
            std::fill_n(dst, sliceLen, zero);
          } else if (sliceLen == 1) {
            dst[0] = x[xBase];
          } else {
            std::memcpy(dst, x + xBase, sliceBytes);
          }
        }
      });
      return;
    }
  }

  // Wave 115 CPU: Strided-input, dense-C indices & output tuple-wise fast path for scalar
  // (yLastDim == xRank) or 1D-tail (yLastDim == xRank - 1) gathers (e.g. Piper gather_nd after
  // strided_slice [1,1,256,10]{strides=[7424,7424,1,256]}). Resolves each index tuple once
  // instead of running INDEX2COORDS + COORDS2INDEX + memcpy per output element.
  if (yLastDim > 0 && yLastDim <= xRank && (xRank - yLastDim <= 1) &&
      gatherTfmDenseC_(indices.shapeInfo()) && gatherTfmDenseC_(output.shapeInfo())) {
    const sd::LongType numTuples = indices.lengthOf() / yLastDim;
    const sd::LongType sliceLen = (yLastDim == xRank) ? 1 : inputShape[xRank - 1];
    if (numTuples * sliceLen == zLen) {
      const sd::LongType tailStride = (yLastDim == xRank) ? 1 : inputStride[xRank - 1];
      const size_t sliceBytes = static_cast<size_t>(sliceLen) * sizeof(X);
      const X zero = static_cast<X>(0);
      gatherTfmRunSpinOrParallel_(numTuples, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType t = start; t < stop; ++t) {
          const Y* tup = y + t * yLastDim;
          bool outOfRange = false;
          sd::LongType xBase = 0;
          for (sd::LongType j = 0; j < yLastDim; ++j) {
            const sd::LongType idx = static_cast<sd::LongType>(tup[j]);
            if (static_cast<uint64_t>(idx) >= static_cast<uint64_t>(inputShape[j])) {
              outOfRange = true;
              break;
            }
            xBase += idx * inputStride[j];
          }
          X* dst = z + t * sliceLen;
          if (outOfRange) {
            std::fill_n(dst, sliceLen, zero);
          } else if (sliceLen == 1) {
            dst[0] = x[xBase];
          } else if (tailStride == 1) {
            std::memcpy(dst, x + xBase, sliceBytes);
          } else {
            const X* src = x + xBase;
            for (sd::LongType k = 0; k < sliceLen; ++k) {
              dst[k] = src[k * tailStride];
            }
          }
        }
      });
      return;
    }
  }

  const int diff = zRank - xRank;
  const bool bEqual = yLastDim == xRank;

  const sd::LongType outputRank = output.rankOf();
  const sd::LongType* outputShape = shape::shapeOf(output.shapeInfo());
  const sd::LongType* outputStride = shape::stride(output.shapeInfo());
  const sd::LongType indicesRank = indices.rankOf();
  const sd::LongType* indicesStride = shape::stride(indices.shapeInfo());
  const sd::LongType inputRank = input.rankOf();

  gatherTfmRunSpinOrParallel_(zLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    sd::LongType xCoords[SD_MAX_RANK], zCoords[SD_MAX_RANK], temp;

    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, outputRank, outputShape, zCoords);

      sd::LongType zOffset;
      COORDS2INDEX(outputRank, outputStride, zCoords, zOffset);

      temp = zCoords[yRank - 1];
      zCoords[yRank - 1] = 0;

      sd::LongType yOffset;
      COORDS2INDEX(indicesRank, indicesStride, zCoords, yOffset);

      zCoords[yRank - 1] = temp;

      if (bEqual)
        std::memcpy(xCoords, zCoords, static_cast<size_t>(zRank) * sizeof(sd::LongType));
      else if (diff >= 0)
        std::memcpy(xCoords, zCoords + diff, static_cast<size_t>(xRank) * sizeof(sd::LongType));
      else
        std::memcpy(xCoords - diff, zCoords, static_cast<size_t>(zRank) * sizeof(sd::LongType));

      bool outOfRange = false;
      for (sd::LongType j = 0; j < yLastDim; ++j) {
        const sd::LongType idx = y[yOffset + j * indicesStride[yRank - 1]];  // last stride
        if (idx < 0 || idx >= inputShape[j]) {
          outOfRange = true;
          break;
        }
        xCoords[j] = idx;
      }

      if (outOfRange) {
        z[zOffset] = static_cast<X>(0);
        continue;
      }

      sd::LongType xOffset;
      COORDS2INDEX(inputRank, inputStride, xCoords, xOffset);

      z[zOffset] = x[xOffset];
    }
  });
}

////////////////////////////////////////////////////////////////////////
template <typename Y>
static void gatherNdWidenIndices_(NDArray& indices, NDArray& widened) {
  const sd::LongType n = indices.lengthOf();
  if (n <= 0) return;
  const Y* y = indices.bufferAsT<Y>();
  sd::LongType* out = widened.bufferAsT<sd::LongType>();
  const size_t totalBytes = static_cast<size_t>(n) * (sizeof(Y) + sizeof(sd::LongType));

  if (gatherTfmDenseC_(indices.shapeInfo())) {
    gatherTfmRunSpinOrParallel_(n, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) out[i] = static_cast<sd::LongType>(y[i]);
    });
    return;
  }

  const sd::LongType rank = indices.rankOf();
  const sd::LongType* yShape = shape::shapeOf(indices.shapeInfo());
  const sd::LongType* yStride = shape::stride(indices.shapeInfo());
  gatherTfmRunSpinOrParallel_(n, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    sd::LongType yCoords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; ++i) {
      sd::LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      out[i] = static_cast<sd::LongType>(y[yOffset]);
    }
  });
}

// checkIndices arms the device record (transforms.h). CPU indices are always host-actual, so the generic
// gather_nd op's host check is the whole CPU check and there is nothing to arm here.
void gatherND(sd::LaunchContext* context, NDArray& input, NDArray& indices, NDArray& output,
              const bool /*checkIndices*/) {
  const auto indicesDType = indices.dataType();
  if (indicesDType == sd::DataType::INT32 || indicesDType == sd::DataType::INT64 || indices.isEmpty()) {
    BUILD_DOUBLE_SELECTOR(input.dataType(), indicesDType, gatherND_, (input, indices, output), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
    return;
  }
  if (!DataTypeUtils::isZ(indicesDType)) {
    std::string error = "gather_nd: indices must have an integer data type, but got ";
    error += DataTypeUtils::asString(indicesDType);
    THROW_EXCEPTION(error.c_str());
  }
  std::vector<sd::LongType> widenedShape(shape::shapeOf(indices.shapeInfo()),
                                         shape::shapeOf(indices.shapeInfo()) + indices.rankOf());
  NDArray widened('c', widenedShape, sd::DataType::INT64, context);
  NDArray::preparePrimaryUse({&widened}, {&indices});
  BUILD_SINGLE_SELECTOR(indicesDType, gatherNdWidenIndices_, (indices, widened), SD_INTEGER_TYPES);
  NDArray::registerPrimaryUse({&widened}, {&indices});
  BUILD_DOUBLE_SELECTOR(input.dataType(), sd::DataType::INT64, gatherND_, (input, widened, output), SD_COMMON_TYPES,
                        SD_INDEXING_TYPES);
}

////////////////////////////////////////////////////////////////////////
template <typename T>
static void gather_(NDArray* input, NDArray* indices, NDArray* output, const std::vector<int>& intArgs) {
  int axis = intArgs.size() > 0 ? intArgs[0] : 0;
  const int inputRank = input->rankOf();
  if (axis < 0) axis += inputRank;

  const int numOfIntArgs = intArgs.size();

  if (indices != nullptr) {
    const sd::LongType numIdx = indices->lengthOf();
    const sd::LongType dimSize = input->sizeAt(axis);
    std::vector<sd::LongType> idxVals(static_cast<size_t>(numIdx));
    const bool idxDense = gatherTfmDenseC_(indices->shapeInfo());
    if (idxDense && indices->dataType() == DataType::INT64) {
      const auto* ib = indices->bufferAsT<sd::LongType>();
      for (sd::LongType i = 0; i < numIdx; ++i) idxVals[i] = ib[i];
    } else if (idxDense && indices->dataType() == DataType::INT32) {
      const auto* ib = indices->bufferAsT<int>();
      for (sd::LongType i = 0; i < numIdx; ++i) idxVals[i] = static_cast<sd::LongType>(ib[i]);
    } else {
      for (sd::LongType i = 0; i < numIdx; ++i) idxVals[i] = indices->e<sd::LongType>(i);
    }
    for (sd::LongType i = 0; i < numIdx; ++i) {
      if (idxVals[i] < 0 || idxVals[i] >= dimSize)
        THROW_EXCEPTION(
            "helpers::gather function: indices array contains wrong elements, each element must be in range [0, "
            "corresponding dimension of input array) !");
    }

    // Dense C-order fast path for any axis and any indices rank (zero NDArray subarray heap allocations).
    if (gatherTfmDenseC_(input->shapeInfo()) && gatherTfmDenseC_(output->shapeInfo()) &&
        input->buffer() != output->buffer()) {
      const sd::LongType* inShape = input->shapeOf();
      sd::LongType outer = 1;
      for (int d = 0; d < axis; ++d) outer *= inShape[d];
      sd::LongType inner = 1;
      for (int d = axis + 1; d < inputRank; ++d) inner *= inShape[d];
      if (outer * numIdx * inner == output->lengthOf()) {
        const T* xBuf = input->bufferAsT<T>();
        T* zBuf = output->bufferAsT<T>();
        const sd::LongType* idxPtr = idxVals.data();
        const size_t totalBytes = static_cast<size_t>(output->lengthOf()) * sizeof(T) * 2;
        const size_t innerBytes = static_cast<size_t>(inner) * sizeof(T);
        const sd::LongType work = outer * numIdx;
        gatherTfmRunSpinOrParallel_(work, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType oi = start; oi < stop; ++oi) {
            const sd::LongType o = oi / numIdx;
            const sd::LongType k = oi % numIdx;
            const sd::LongType srcOff = (o * dimSize + idxPtr[k]) * inner;
            const sd::LongType dstOff = oi * inner;
            if (inner == 1) {
              zBuf[dstOff] = xBuf[srcOff];
            } else {
              std::memcpy(zBuf + dstOff, xBuf + srcOff, innerBytes);
            }
          }
        });
        return;
      }
    }

    // first case: indices consist of only one scalar
    if (indices->isScalar()) {
      if (input->rankOf() <= 1) {
        // For scalar indices, rank 0 or 1 input: can't do tensor along dimension 0 as this is whole array... instead,
        // we want to get a scalar
        auto idx = idxVals[0];
        auto scalarNDArray = input->e(idx);
        output->assign(&scalarNDArray);
      } else {
        // tadForDimensions expects the dimensions to create TADs along,
        // NOT the dimensions to exclude
        std::vector<sd::LongType> axesVec = {axis};
        // Pass the axis directly - TadCalculator will handle the exclusion internally
        auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), &axesVec);

        auto tadArr = NDArray(reinterpret_cast<void*>(reinterpret_cast<T*>(input->buffer()) +
                                                      tadPack->primaryOffsets()[idxVals[0]]),
                              tadPack->primaryShapeInfo(), output->getContext(), 0, 0);
        output->assign(&tadArr);
      }
    } else if (input->rankOf() == 1 && indices->isVector()) {
      // special case
      auto func = PRAGMA_THREADS_FOR {
        for (auto e = start; e < stop; e++) output->p(e, input->e<T>(idxVals[e]));
      };

      samediff::Threads::parallel_for(func, 0, numIdx);
    } else {
      std::vector<sd::LongType> dimsOut(indices->rankOf());
      std::iota(dimsOut.begin(), dimsOut.end(), axis);  // fill with axis, axis+1, ... indices->rankOf()-1
      const sd::LongType numOfSubArrs = ShapeUtils::getNumOfSubArrs(output->shapeInfo(), dimsOut);

      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
          NDArray *subArrOut = (*output)(i, dimsOut);
          NDArray *subArrIn = (*input)(idxVals[i], {axis});
          subArrOut->assign(subArrIn);
          delete subArrOut;
          delete subArrIn;
        }
      };

      samediff::Threads::parallel_tad(func, 0, numOfSubArrs);
    }
  } else {
    for (int i = 1; i < numOfIntArgs; ++i)
      if (intArgs[i] < 0 || intArgs[i] >= input->sizeAt(axis))
        THROW_EXCEPTION(
            "helpers::gather function: some of input indexes is out of range [0, corresponding shape of input array) !");

    // we only allow scalar/vector case here
    if (numOfIntArgs == 2) {  // scalar case
      NDArray *view = (*input)(intArgs[1], {axis});
      output->assign(view);
      delete view;
    } else {  // vector case
      const sd::LongType numOfSubArrs = ShapeUtils::getNumOfSubArrs(output->shapeInfo(), {axis});

      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
          NDArray *subArrOut = (*output)(i, {axis});
          NDArray *subArrIn = (*input)(intArgs[i + 1], {axis});
          subArrOut->assign(subArrIn);
          delete subArrIn;
          delete subArrOut;
        }
      };

      samediff::Threads::parallel_tad(func, 0, numOfSubArrs);
    }
  }
}

void gather(NDArray* input, NDArray* indices, NDArray* output, const std::vector<int>& intArgs) {
  BUILD_SINGLE_SELECTOR(input->dataType(), gather_, (input, indices, output, intArgs), SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
