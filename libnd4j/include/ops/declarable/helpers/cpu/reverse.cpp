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
// @author Yurii Shyrma, created on 16.04.2018
//
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/reverse.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_reverse)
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

inline bool reverseDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void reverseRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 32768) {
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
  if (totalBytes <= 524288) {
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

template <typename T>
void reverseSingleAxisDenseC_(const void* vinArr, void* voutArr, sd::LongType outer, sd::LongType axisLen,
                              sd::LongType inner) {
  const T* inArr = reinterpret_cast<const T*>(vinArr);
  T* outArr = reinterpret_cast<T*>(voutArr);
  const bool inPlace = (inArr == outArr);
  const size_t totalBytes = static_cast<size_t>(outer * axisLen * inner) * sizeof(T) * (inPlace ? 2 : 2);

  if (inner == 1) {
    if (inPlace) {
      const sd::LongType half = axisLen / 2;
      if (outer == 1) {
        reverseRunSpinOrParallel_(half, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType a = start; a < stop; ++a) {
            T tmp = outArr[a];
            outArr[a] = outArr[axisLen - 1 - a];
            outArr[axisLen - 1 - a] = tmp;
          }
        });
      } else {
        reverseRunSpinOrParallel_(outer, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType o = start; o < stop; ++o) {
            T* row = outArr + o * axisLen;
            for (sd::LongType a = 0; a < half; ++a) {
              T tmp = row[a];
              row[a] = row[axisLen - 1 - a];
              row[axisLen - 1 - a] = tmp;
            }
          }
        });
      }
    } else {
      if (outer == 1) {
        reverseRunSpinOrParallel_(axisLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType a = start; a < stop; ++a) {
            outArr[axisLen - 1 - a] = inArr[a];
          }
        });
      } else {
        reverseRunSpinOrParallel_(outer, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType o = start; o < stop; ++o) {
            const T* srcRow = inArr + o * axisLen;
            T* dstRow = outArr + o * axisLen;
            for (sd::LongType a = 0; a < axisLen; ++a) {
              dstRow[axisLen - 1 - a] = srcRow[a];
            }
          }
        });
      }
    }
    return;
  }

  const size_t chunkBytes = static_cast<size_t>(inner) * sizeof(T);
  if (inPlace) {
    const sd::LongType half = axisLen / 2;
    const sd::LongType work = outer * half;
    reverseRunSpinOrParallel_(work, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType idx = start; idx < stop; ++idx) {
        const sd::LongType o = idx / half;
        const sd::LongType a = idx % half;
        T* p1 = outArr + (o * axisLen + a) * inner;
        T* p2 = outArr + (o * axisLen + (axisLen - 1 - a)) * inner;
        for (sd::LongType k = 0; k < inner; ++k) {
          T tmp = p1[k];
          p1[k] = p2[k];
          p2[k] = tmp;
        }
      }
    });
  } else {
    const sd::LongType work = outer * axisLen;
    reverseRunSpinOrParallel_(work, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType idx = start; idx < stop; ++idx) {
        const sd::LongType o = idx / axisLen;
        const sd::LongType a = idx % axisLen;
        const T* src = inArr + (o * axisLen + a) * inner;
        T* dst = outArr + (o * axisLen + (axisLen - 1 - a)) * inner;
        std::memcpy(dst, src, chunkBytes);
      }
    });
  }
}

}  // namespace

template <typename T>
inline void swap(T* arr, sd::LongType from, sd::LongType to) {
  T tmp = arr[from];
  arr[from] = arr[to];
  arr[to] = tmp;
}

/////////////////////////////////////////////////////////////////////////////////////
// this legacy op is written by raver119@gmail.com

template <typename T>
static void reverseArray(sd::LaunchContext* context, void const* vinArr, sd::LongType const* inShapeBuffer,
                         void* voutArr, sd::LongType const* outShapeBuffer, int numOfElemsToReverse = 0) {
  auto inArr = reinterpret_cast<T const*>(vinArr);
  auto outArr = reinterpret_cast<T*>(voutArr);

  sd::LongType inLength = shape::length(inShapeBuffer);
  if (inLength == 0) return;
  if (numOfElemsToReverse == 0) numOfElemsToReverse = inLength;
  sd::LongType sLength = numOfElemsToReverse - 1;
  const size_t totalBytes = static_cast<size_t>(inLength) * sizeof(T) * 2;

  if (reverseDenseC_(inShapeBuffer) && reverseDenseC_(outShapeBuffer)) {
    if (inArr == outArr) {
      reverseRunSpinOrParallel_(numOfElemsToReverse / 2, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        T* arr = const_cast<T*>(inArr);
        for (sd::LongType e = start; e < stop; ++e) {
          swap(arr, e, sLength - e);
        }
      });
    } else {
      reverseRunSpinOrParallel_(numOfElemsToReverse, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType e = start; e < stop; ++e) {
          outArr[sLength - e] = inArr[e];
        }
      });
      if (inLength != numOfElemsToReverse) {
        std::memcpy(outArr + numOfElemsToReverse, inArr + numOfElemsToReverse,
                    static_cast<size_t>(inLength - numOfElemsToReverse) * sizeof(T));
      }
    }
    return;
  }

  // Cache shape information
  const auto inRank = shape::rank(inShapeBuffer);
  const auto outRank = shape::rank(outShapeBuffer);
  const auto* inShape = shape::shapeOf(inShapeBuffer);
  const auto* outShape = shape::shapeOf(outShapeBuffer);
  const auto* inStride = shape::stride(inShapeBuffer);
  const auto* outStride = shape::stride(outShapeBuffer);

  // two step phase here
  if (inArr == outArr) {
    reverseRunSpinOrParallel_(numOfElemsToReverse / 2, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; e++) {
        LongType inCoords[SD_MAX_RANK];
        LongType outCoords[SD_MAX_RANK];
        LongType inOffset;
        LongType outOffset;
        INDEX2COORDS(e, inRank, inShape, inCoords);
        COORDS2INDEX(inRank, inStride, inCoords, inOffset);
        INDEX2COORDS(sLength - e, inRank, inShape, outCoords);
        COORDS2INDEX(inRank, inStride, outCoords, outOffset);
        swap(const_cast<T*>(inArr), inOffset, outOffset);
      }
    });
  } else {
    // single step phase here
    reverseRunSpinOrParallel_(numOfElemsToReverse, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType e = start; e < stop; e++) {
        LongType inCoords[SD_MAX_RANK];
        LongType outCoords[SD_MAX_RANK];
        LongType inOffset;
        LongType outOffset;
        INDEX2COORDS(e, inRank, inShape, inCoords);
        COORDS2INDEX(inRank, inStride, inCoords, inOffset);
        INDEX2COORDS(sLength - e, outRank, outShape, outCoords);
        COORDS2INDEX(outRank, outStride, outCoords, outOffset);
        outArr[outOffset] = inArr[inOffset];
      }
    });

    if (inLength != numOfElemsToReverse) {
      reverseRunSpinOrParallel_(inLength - numOfElemsToReverse, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType idx = start; idx < stop; idx++) {
          const sd::LongType e = numOfElemsToReverse + idx;
          LongType inCoords[SD_MAX_RANK];
          LongType outCoords[SD_MAX_RANK];
          LongType inOffset;
          LongType outOffset;
          INDEX2COORDS(e, inRank, inShape, inCoords);
          COORDS2INDEX(inRank, inStride, inCoords, inOffset);
          INDEX2COORDS(e, outRank, outShape, outCoords);
          COORDS2INDEX(outRank, outStride, outCoords, outOffset);
          outArr[outOffset] = inArr[inOffset];
        }
      });
    }
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void reverseSequence_(sd::LaunchContext* context, NDArray* input, NDArray* seqLengths,
                             NDArray* output, int seqDim, const int batchDim) {
  NDArray::preparePrimaryUse({output}, {input, seqLengths});
  const sd::LongType totalLen = input->lengthOf();
  if (totalLen == 0) {
    NDArray::registerPrimaryUse({output}, {input, seqLengths});
    return;
  }
  auto inBuf = input->bufferAsT<T>();
  auto outBuf = output->bufferAsT<T>();
  const auto rank = input->rankOf();
  const auto inShape = input->shapeOf();
  const auto inStride = input->stridesOf();
  const auto outStride = output->stridesOf();
  // Read integer metadata once per batch, outside the elementwise loop; e() handles
  // both integer dtypes and offset/stepped length vectors.
  std::vector<sd::LongType> lengths(input->sizeAt(batchDim));
  for (sd::LongType batch = 0; batch < input->sizeAt(batchDim); ++batch)
    lengths[batch] = seqLengths->e<sd::LongType>(batch);

  // In-place reversal must exchange each (seqIdx, mirror) pair exactly once: a plain
  // coordinate-remapped copy over every index races between the two halves of the sequence
  // (the mirror's source can already have been overwritten) and silently drops the exchange.
  const bool inPlace = (inBuf == outBuf);
  const size_t totalBytes = static_cast<size_t>(totalLen) * sizeof(T) * 2;
  const sd::LongType* lenPtr = lengths.data();

  // Dense C-order fast paths for the two dominant layouts: [B, T, inner...] and [T, B, inner...].
  if (reverseDenseC_(input->shapeInfo()) && reverseDenseC_(output->shapeInfo()) &&
      ((batchDim == 0 && seqDim == 1) || (seqDim == 0 && batchDim == 1)) && rank >= 2) {
    const sd::LongType B = inShape[batchDim];
    const sd::LongType S = inShape[seqDim];
    sd::LongType inner = 1;
    for (int d = 2; d < rank; ++d) inner *= inShape[d];
    const size_t innerBytes = static_cast<size_t>(inner) * sizeof(T);

    if (batchDim == 0 && seqDim == 1) {
      reverseRunSpinOrParallel_(B, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType b = start; b < stop; ++b) {
          const sd::LongType len = lenPtr[b] > 0 ? lenPtr[b] : 0;
          const sd::LongType base = b * S * inner;
          if (inPlace) {
            const sd::LongType half = len / 2;
            for (sd::LongType s = 0; s < half; ++s) {
              T* p1 = outBuf + base + s * inner;
              T* p2 = outBuf + base + (len - 1 - s) * inner;
              for (sd::LongType k = 0; k < inner; ++k) {
                T tmp = p1[k];
                p1[k] = p2[k];
                p2[k] = tmp;
              }
            }
          } else {
            for (sd::LongType s = 0; s < len; ++s) {
              std::memcpy(outBuf + base + (len - 1 - s) * inner, inBuf + base + s * inner, innerBytes);
            }
            if (len < S) {
              std::memcpy(outBuf + base + len * inner, inBuf + base + len * inner,
                          static_cast<size_t>(S - len) * innerBytes);
            }
          }
        }
      });
    } else {
      // seqDim == 0, batchDim == 1: layout [S, B, inner]
      const sd::LongType sStride = B * inner;
      reverseRunSpinOrParallel_(B, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType b = start; b < stop; ++b) {
          const sd::LongType len = lenPtr[b] > 0 ? lenPtr[b] : 0;
          const sd::LongType bOff = b * inner;
          if (inPlace) {
            const sd::LongType half = len / 2;
            for (sd::LongType s = 0; s < half; ++s) {
              T* p1 = outBuf + s * sStride + bOff;
              T* p2 = outBuf + (len - 1 - s) * sStride + bOff;
              for (sd::LongType k = 0; k < inner; ++k) {
                T tmp = p1[k];
                p1[k] = p2[k];
                p2[k] = tmp;
              }
            }
          } else {
            for (sd::LongType s = 0; s < len; ++s) {
              std::memcpy(outBuf + (len - 1 - s) * sStride + bOff, inBuf + s * sStride + bOff, innerBytes);
            }
            for (sd::LongType s = len; s < S; ++s) {
              std::memcpy(outBuf + s * sStride + bOff, inBuf + s * sStride + bOff, innerBytes);
            }
          }
        }
      });
    }
    NDArray::registerPrimaryUse({output}, {input, seqLengths});
    return;
  }

  reverseRunSpinOrParallel_(totalLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType linearIndex = start; linearIndex < stop; ++linearIndex) {
      sd::LongType coords[SD_MAX_RANK], inOffset, outOffset;
      // Logical coordinates are common to both operands, regardless of C/F order.
      INDEX2COORDS(linearIndex, rank, inShape, coords);
      const auto length = lenPtr[coords[batchDim]];
      const auto seqIdx = coords[seqDim];
      if (inPlace) {
        // Only the front half drives the swap; the back half is reached as its mirror.
        if (seqIdx >= length / 2) continue;
        COORDS2INDEX(rank, inStride, coords, inOffset);
        coords[seqDim] = length - 1 - seqIdx;
        COORDS2INDEX(rank, inStride, coords, outOffset);
        swap(outBuf, inOffset, outOffset);
      } else {
        COORDS2INDEX(rank, inStride, coords, inOffset);
        if (seqIdx < length) coords[seqDim] = length - 1 - seqIdx;
        // Zero-length batches and the padded tail are copied without reversal.
        COORDS2INDEX(rank, outStride, coords, outOffset);
        outBuf[outOffset] = inBuf[inOffset];
      }
    }
  });
  NDArray::registerPrimaryUse({output}, {input, seqLengths});
}

void reverseSequence(sd::LaunchContext* context, NDArray* input, NDArray* seqLengths, NDArray* output,
                     int seqDim, const int batchDim) {
  BUILD_SINGLE_SELECTOR(input->dataType(), reverseSequence_, (context, input, seqLengths, output, seqDim, batchDim),
                        SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
void reverse(sd::LaunchContext* context, NDArray* input, NDArray* output, const std::vector<LongType>* intArgs) {
  if (input->lengthOf() == 0) return;
  if (intArgs != nullptr && intArgs->size() == 1 && reverseDenseC_(input->shapeInfo()) &&
      reverseDenseC_(output->shapeInfo()) && shape::equalsSoft(input->shapeInfo(), output->shapeInfo())) {
    const int rank = input->rankOf();
    sd::LongType axis = (*intArgs)[0];
    if (axis < 0) axis += rank;
    if (axis >= 0 && axis < rank) {
      const sd::LongType* sh = input->shapeOf();
      sd::LongType outer = 1;
      for (int d = 0; d < axis; ++d) outer *= sh[d];
      const sd::LongType axisLen = sh[axis];
      sd::LongType inner = 1;
      for (int d = static_cast<int>(axis) + 1; d < rank; ++d) inner *= sh[d];
      BUILD_SINGLE_SELECTOR(input->dataType(), reverseSingleAxisDenseC_,
                            (input->buffer(), output->buffer(), outer, axisLen, inner), SD_COMMON_TYPES);
      return;
    }
  }

  auto listOut = output->allTensorsAlongDimension(*intArgs);
  auto listIn = input->allTensorsAlongDimension(*intArgs);

  NDArray *subArrIn, *subArrOut;

  for (int i = 0; i < listIn.size(); ++i) {  // listIn.size() = listOut.size()
    subArrIn = listIn.at(i);
    subArrOut = listOut.at(i);
    BUILD_SINGLE_SELECTOR(
        input->dataType(), helpers::reverseArray,
        (context, subArrIn->buffer(), subArrIn->shapeInfo(), subArrOut->buffer(), subArrOut->shapeInfo()),
        SD_COMMON_TYPES);
  }
}

BUILD_SINGLE_TEMPLATE( void reverseSequence_,
                      (sd::LaunchContext * context, NDArray* input, NDArray* seqLengths, NDArray* output,
                          int seqDim, const int batchDim),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE( void reverseArray,
                      (sd::LaunchContext * context, void const* inArr, sd::LongType const* inShapeBuffer, void* outArr,
                          sd::LongType const* outShapeBuffer, int numOfElemsToReverse),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif