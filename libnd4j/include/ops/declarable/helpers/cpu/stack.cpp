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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <array/DataTypeUtils.h>
#include <array/ResultSet.h>
#include <execution/Threads.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/fp8_storage_views.h>
#include <ops/declarable/helpers/stack.h>
#include <ops/declarable/helpers/string_stack.h>
#include <cstring>

#include <legacy/NativeOpExecutioner.h>
#include <system/Environment.h>

#include <algorithm>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace {

template <typename Fn>
static void stackRunSpinOrParallel_(sd::LongType numTasksWork, size_t totalBytes, Fn&& fn) {
  if (numTasksWork <= 1 || totalBytes <= 65536) {
    if (numTasksWork > 0) fn(0, numTasksWork);
    return;
  }
  const sd::LongType envMax =
      std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  struct SpinCtx {
    Fn* fn;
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
    const int workers = static_cast<int>(std::min<sd::LongType>({numTasksWork, physMax, 8, std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numTasksWork, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int workers = static_cast<int>(std::min<sd::LongType>({numTasksWork, physMax, std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numTasksWork, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, numTasksWork, 1, std::min<sd::LongType>(numTasksWork, physMax));
}

}  // namespace

// Helper to check if array has contiguous (packed) memory layout
static bool isContiguousLayout(const sd::LongType* shapeInfo) {
  const int rank = shape::rank(shapeInfo);
  if (rank == 0) return true;  // Scalar is contiguous

  const sd::LongType* shapePtr = shape::shapeOf(shapeInfo);
  const sd::LongType* stridePtr = shape::stride(shapeInfo);
  const char order = shape::order(shapeInfo);

  if (order == 'c') {
    sd::LongType expectedStride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      if (shapePtr[i] == 1) continue;
      if (stridePtr[i] != expectedStride) return false;
      expectedStride *= shapePtr[i];
    }
  } else {
    sd::LongType expectedStride = 1;
    for (int i = 0; i < rank; ++i) {
      if (shapePtr[i] == 1) continue;
      if (stridePtr[i] != expectedStride) return false;
      expectedStride *= shapePtr[i];
    }
  }
  return true;
}

// Whether a dense `a` and a dense `b` hold their elements in the same memory order, so a memcpy between them copies
// each logical element onto itself: both contiguous, the same non-unit extents in the same sequence, and the same
// order unless at most one extent is non-unit. A dense C-order array and a dense F-order one (a transposed view)
// hold their elements in different orders, so a memcpy between them scrambles every element.
static bool sameDenseLayout(const sd::LongType* a, const sd::LongType* b) {
  if (!isContiguousLayout(a) || !isContiguousLayout(b)) return false;
  const int rankA = shape::rank(a);
  const int rankB = shape::rank(b);
  const sd::LongType* shapeA = shape::shapeOf(a);
  const sd::LongType* shapeB = shape::shapeOf(b);
  int i = 0;
  int j = 0;
  int nonUnit = 0;
  while (true) {
    while (i < rankA && shapeA[i] == 1) ++i;
    while (j < rankB && shapeB[j] == 1) ++j;
    if (i == rankA || j == rankB) break;
    if (shapeA[i] != shapeB[j]) return false;
    ++nonUnit;
    ++i;
    ++j;
  }
  if (i != rankA || j != rankB) return false;
  return nonUnit <= 1 || shape::order(a) == shape::order(b);
}

#if NOT_EXCLUDED(OP_stack)
namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// T is the output's storage type. `stack` is ANY -> ANY (generic/transforms/stack.cpp): an input of the output's
// dtype is a storage copy, read through storageIn[i] into storageOut (the originals, or for an FP8 output the UINT8
// views of fp8_storage_views.h); an input of any other dtype converts numerically, by a TransformAny Assign from its
// own shapeInfo into the output-dtype TAD, never by reading its bytes as T. Decided per input.
template <typename T>
static void stack_(LaunchContext* context, const std::vector<NDArray*>& inArrs, const std::vector<NDArray*>& storageIn,
                   NDArray& output, NDArray& storageOut, const int dim) {
  const int numOfSubArrs = inArrs.size();
  const DataType outputType = output.dataType();

  // Check if ALL inputs are effectively single-element tensors (scalar or [1])
  // This handles the case where some inputs are scalar and others are [1]
  bool allSingleElement = true;
  for (int i = 0; i < numOfSubArrs && allSingleElement; ++i) {
    if (!inArrs[i]->isEmpty() && inArrs[i]->lengthOf() != 1) {
      allSingleElement = false;
    }
  }

  // no op on empty - use scalar path for all single-element tensors
  if (allSingleElement && !inArrs[0]->isEmpty()) {
    T* outBuff = storageOut.bufferAsT<T>();
    if (numOfSubArrs <= 16 && isContiguousLayout(output.shapeInfo())) {
      bool allSameTypeAndNonEmpty = true;
      for (int i = 0; i < numOfSubArrs; ++i) {
        if (inArrs[i]->isEmpty() || inArrs[i]->dataType() != outputType) {
          allSameTypeAndNonEmpty = false;
          break;
        }
      }
      if (allSameTypeAndNonEmpty) {
        for (int i = 0; i < numOfSubArrs; ++i) {
          outBuff[i] = storageIn[i]->bufferAsT<T>()[0];
        }
        return;
      }
    }
    // Element i of the output, at its own strides. A converting input is written by an Assign of its one element
    // into a length-1 shape of the output dtype (its own shape, retyped), built before the parallel loop.
    std::vector<const LongType*> elementShapes(numOfSubArrs, nullptr);
    for (int i = 0; i < numOfSubArrs; ++i) {
      if (!inArrs[i]->isEmpty() && inArrs[i]->dataType() != outputType)
        elementShapes[i] = ConstantShapeHelper::getInstance().castToDataType(inArrs[i]->shapeInfo(), outputType);
    }
    const int zRank = output.rankOf();
    const LongType* zShape = shape::shapeOf(output.shapeInfo());
    const LongType* zStride = shape::stride(output.shapeInfo());
    stackRunSpinOrParallel_(numOfSubArrs, static_cast<size_t>(numOfSubArrs) * sizeof(T), [&](LongType start, LongType stop) {
      LongType zCoords[SD_MAX_RANK];
      LongType zOffset;
      for (auto i = start; i < stop; i++) {
        if (inArrs[i]->isEmpty()) continue;
        INDEX2COORDS(i, zRank, zShape, zCoords);
        COORDS2INDEX(zRank, zStride, zCoords, zOffset);
        if (elementShapes[i] == nullptr) {
          outBuff[zOffset] = storageIn[i]->bufferAsT<T>()[0];
          continue;
        }
        NativeOpExecutioner::execTransformAny(
            inArrs[i]->getContext(), transform::Assign, inArrs[i]->buffer(), inArrs[i]->shapeInfo(),
            nullptr /*input specialBuffer*/, nullptr /*input special*/, outBuff + zOffset, elementShapes[i],
            nullptr /*output specialBuffer*/, nullptr /*output special*/, nullptr, false /*allowParallelism*/);
      }
    });
  } else if (!output.isEmpty()) {
    // Fast path: all inputs and output are dense C-order with matching dtype.
    // Handles every stack axis (including dim == rank - 1 such as RoPE pair stacking) without
    // ConstantTadHelper lookup, heap allocation, or per-element execTransformAny Assign.
    const int outRank = output.rankOf();
    auto isDenseC = [](const sd::LongType* si) -> bool {
      return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(si)) &&
             (shape::rank(si) <= 1 || shape::order(si) == 'c');
    };
    if (dim >= 0 && dim < outRank && isDenseC(storageOut.shapeInfo()) && output.sizeAt(dim) == numOfSubArrs) {
      const sd::LongType* outShape = shape::shapeOf(output.shapeInfo());
      sd::LongType outer = 1;
      for (int d = 0; d < dim; ++d) outer *= outShape[d];
      sd::LongType inner = 1;
      for (int d = dim + 1; d < outRank; ++d) inner *= outShape[d];
      const sd::LongType expectedInLen = outer * inner;

      bool allDenseC = true;
      for (int i = 0; i < numOfSubArrs; ++i) {
        if (inArrs[i]->isEmpty() || inArrs[i]->dataType() != outputType || storageIn[i] == nullptr ||
            storageIn[i]->buffer() == storageOut.buffer() || storageIn[i]->lengthOf() != expectedInLen ||
            !isDenseC(storageIn[i]->shapeInfo())) {
          allDenseC = false;
          break;
        }
      }

      if (allDenseC) {
        const T* stackPtrs[32];
        std::vector<const T*> heapPtrs;
        const T** inPtrs = stackPtrs;
        if (numOfSubArrs > 32) {
          heapPtrs.resize(static_cast<size_t>(numOfSubArrs));
          inPtrs = heapPtrs.data();
        }
        for (int i = 0; i < numOfSubArrs; ++i) inPtrs[i] = storageIn[i]->bufferAsT<T>();

        T* outPtr = storageOut.bufferAsT<T>();
        const size_t totalBytes = static_cast<size_t>(output.lengthOf()) * sizeof(T);

        if (outer == 1) {
          const size_t sliceBytes = static_cast<size_t>(inner) * sizeof(T);
          stackRunSpinOrParallel_(numOfSubArrs, totalBytes, [&](LongType start, LongType stop) {
            for (LongType i = start; i < stop; ++i) {
              std::memcpy(outPtr + i * inner, inPtrs[i], sliceBytes);
            }
          });
          return;
        }
        if (inner == 1) {
          if (numOfSubArrs == 2) {
            const T* p0 = inPtrs[0];
            const T* p1 = inPtrs[1];
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                outPtr[2 * o] = p0[o];
                outPtr[2 * o + 1] = p1[o];
              }
            });
          } else if (numOfSubArrs == 3) {
            const T* p0 = inPtrs[0];
            const T* p1 = inPtrs[1];
            const T* p2 = inPtrs[2];
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                outPtr[3 * o] = p0[o];
                outPtr[3 * o + 1] = p1[o];
                outPtr[3 * o + 2] = p2[o];
              }
            });
          } else if (numOfSubArrs == 4) {
            const T* p0 = inPtrs[0];
            const T* p1 = inPtrs[1];
            const T* p2 = inPtrs[2];
            const T* p3 = inPtrs[3];
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                outPtr[4 * o] = p0[o];
                outPtr[4 * o + 1] = p1[o];
                outPtr[4 * o + 2] = p2[o];
                outPtr[4 * o + 3] = p3[o];
              }
            });
          } else {
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                T* dst = outPtr + o * numOfSubArrs;
                for (int i = 0; i < numOfSubArrs; ++i) dst[i] = inPtrs[i][o];
              }
            });
          }
          return;
        }

        const size_t chunkBytes = static_cast<size_t>(inner) * sizeof(T);
        const sd::LongType rowStride = static_cast<sd::LongType>(numOfSubArrs) * inner;
        stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
          for (LongType o = start; o < stop; ++o) {
            T* dstBase = outPtr + o * rowStride;
            const sd::LongType srcOff = o * inner;
            for (int i = 0; i < numOfSubArrs; ++i) {
              std::memcpy(dstBase + i * inner, inPtrs[i] + srcOff, chunkBytes);
            }
          }
        });
        return;
      }
    }

    std::vector<sd::LongType> dimVec = {dim};
    auto vec = ShapeUtils::evalDimsToExclude(output.rankOf(), 1, dimVec.data());
    auto zTadPack = ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), vec);
    auto storageTadPack =
        &storageOut == &output ? zTadPack : ConstantTadHelper::getInstance().tadForDimensions(storageOut.shapeInfo(), vec);
    auto zTadShapeInfo = zTadPack->primaryShapeInfo();
    auto storageTadShapeInfo = storageTadPack->primaryShapeInfo();
    delete vec;

    const sd::LongType tadLength = shape::length(zTadShapeInfo);
    const size_t bytesToCopy = tadLength * sizeof(T);

    // Cache pointers and offsets for faster access in loop
    auto outBuffer = reinterpret_cast<int8_t*>(storageOut.buffer());
    auto tadOffsets = zTadPack->primaryOffsets();

    // A storage copy memcpys only an input that holds its elements in the TAD's own memory order (sameDenseLayout);
    // every other one (a transposed view, an F-order input into a C-order TAD, a strided slice) is copied by
    // TransformAny Assign over the storage TAD, which maps logical coordinates through each side's own strides. A
    // converting input is always that Assign, into the output-dtype TAD. Decided per input: inputs may differ in
    // layout and dtype.
    stackRunSpinOrParallel_(numOfSubArrs, static_cast<size_t>(numOfSubArrs) * bytesToCopy, [&](LongType start, LongType stop) {
      for (auto i = start; i < stop; i++) {
        void* zBuff = outBuffer + tadOffsets[i] * sizeof(T);
        if (inArrs[i]->dataType() != outputType) {
          NativeOpExecutioner::execTransformAny(
              inArrs[i]->getContext(), transform::Assign, inArrs[i]->buffer(), inArrs[i]->shapeInfo(),
              nullptr /*input specialBuffer*/, nullptr /*input special*/, zBuff, zTadShapeInfo,
              nullptr /*output specialBuffer*/, nullptr /*output special*/, nullptr, false /*allowParallelism*/);
          continue;
        }
        NDArray* source = storageIn[i];
        if (sameDenseLayout(storageTadShapeInfo, source->shapeInfo())) {
          std::memcpy(zBuff, source->buffer(), bytesToCopy);
          continue;
        }
        NativeOpExecutioner::execTransformAny(
            source->getContext(), transform::Assign, source->buffer(), source->shapeInfo(),
            nullptr /*input specialBuffer*/, nullptr /*input special*/, zBuff, storageTadShapeInfo,
            nullptr /*output specialBuffer*/, nullptr /*output special*/, nullptr, false /*allowParallelism*/);
      }
    });
  }
}

////////////////////////////////////////////////////////////////////////
void stack(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int dim) {
  // Strings have their own byte lengths and SD_COMMON_TYPES holds no string type: string_stack.h.
  if (output.isS()) {
    stackStrings(inArrs, output, dim);
    return;
  }
  // A numeric stack converts each input numerically (stack_), and no string <-> number conversion exists (cast
  // requires isS(input) == isS(target); stackStrings refuses a numeric input into a string output).
  for (size_t i = 0; i < inArrs.size(); ++i) {
    if (inArrs[i]->isEmpty() || !inArrs[i]->isS()) continue;
    const std::string message = "helpers::stack: input " + std::to_string(i) + " is a string (" +
                                DataTypeUtils::asString(inArrs[i]->dataType()) + ") and the output is " +
                                DataTypeUtils::asString(output.dataType()) + "; a numeric stack moves numbers only";
    THROW_EXCEPTION(message.c_str());
  }
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(output.dataType())) {
    // An input in the output's FP8 format moves as bytes through its UINT8 view; any other input (the other FP8
    // format, or any common type, UINT8 included) converts numerically into the FP8 output.
    std::vector<NDArray*> sameFormat(inArrs.size(), nullptr);
    for (size_t i = 0; i < inArrs.size(); ++i) {
      if (inArrs[i]->dataType() == output.dataType()) sameFormat[i] = inArrs[i];
    }
    Fp8StorageViews inputs(sameFormat);
    Fp8StorageViews outputs({&output});
    stack_<uint8_t>(context, inArrs, inputs.arrays, output, *outputs.arrays[0], dim);
    return;
  }
#endif
  BUILD_SINGLE_SELECTOR(output.dataType(), stack_, (context, inArrs, inArrs, output, output, dim), SD_COMMON_TYPES);
}
BUILD_SINGLE_TEMPLATE( void stack_,
                      (LaunchContext* context, const std::vector<NDArray*>& inArrs,
                       const std::vector<NDArray*>& storageIn, NDArray& output, NDArray& storageOut, const int dim),
                      SD_COMMON_TYPES);

///////////////////////////////////////////////////////////////////
template <typename T>
static void unstack_(LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim) {
  const int numOfSubArrs = outArrs.size();
  if (numOfSubArrs == 0 || input.isEmpty()) return;

  auto isDenseC = [](const sd::LongType* si) -> bool {
    return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(si)) &&
           (shape::rank(si) <= 1 || shape::order(si) == 'c');
  };

  if (outArrs[0]->rankOf() == 0) {
    if (isDenseC(input.shapeInfo())) {
      const T* inBuff = input.bufferAsT<T>();
      bool allSameType = true;
      for (int i = 0; i < numOfSubArrs; ++i) {
        if (outArrs[i]->dataType() != input.dataType()) {
          allSameType = false;
          break;
        }
      }
      if (allSameType) {
        stackRunSpinOrParallel_(numOfSubArrs, static_cast<size_t>(numOfSubArrs) * sizeof(T), [&](LongType start, LongType stop) {
          for (LongType i = start; i < stop; ++i) outArrs[i]->bufferAsT<T>()[0] = inBuff[i];
        });
        return;
      }
    }
    stackRunSpinOrParallel_(numOfSubArrs, static_cast<size_t>(numOfSubArrs) * sizeof(T), [&](LongType start, LongType stop) {
      for (auto i = start; i < stop; i++) outArrs[i]->p<T>(0, input.t<T>(i));
    });
  } else {
    // Fast path: input and all outputs are dense C-order with matching dtype.
    const int inRank = input.rankOf();
    if (dim >= 0 && dim < inRank && isDenseC(input.shapeInfo()) && input.sizeAt(dim) == numOfSubArrs) {
      const sd::LongType* inShape = shape::shapeOf(input.shapeInfo());
      sd::LongType outer = 1;
      for (int d = 0; d < dim; ++d) outer *= inShape[d];
      sd::LongType inner = 1;
      for (int d = dim + 1; d < inRank; ++d) inner *= inShape[d];
      const sd::LongType expectedOutLen = outer * inner;
      const DataType inputType = input.dataType();

      bool allDenseC = true;
      for (int i = 0; i < numOfSubArrs; ++i) {
        if (outArrs[i]->isEmpty() || outArrs[i]->dataType() != inputType ||
            outArrs[i]->buffer() == input.buffer() || outArrs[i]->lengthOf() != expectedOutLen ||
            !isDenseC(outArrs[i]->shapeInfo())) {
          allDenseC = false;
          break;
        }
      }

      if (allDenseC) {
        T* stackPtrs[32];
        std::vector<T*> heapPtrs;
        T** outPtrs = stackPtrs;
        if (numOfSubArrs > 32) {
          heapPtrs.resize(static_cast<size_t>(numOfSubArrs));
          outPtrs = heapPtrs.data();
        }
        for (int i = 0; i < numOfSubArrs; ++i) outPtrs[i] = outArrs[i]->bufferAsT<T>();

        const T* inPtr = input.bufferAsT<T>();
        const size_t totalBytes = static_cast<size_t>(input.lengthOf()) * sizeof(T);

        if (outer == 1) {
          const size_t sliceBytes = static_cast<size_t>(inner) * sizeof(T);
          stackRunSpinOrParallel_(numOfSubArrs, totalBytes, [&](LongType start, LongType stop) {
            for (LongType i = start; i < stop; ++i) {
              std::memcpy(outPtrs[i], inPtr + i * inner, sliceBytes);
            }
          });
          return;
        }
        if (inner == 1) {
          if (numOfSubArrs == 2) {
            T* p0 = outPtrs[0];
            T* p1 = outPtrs[1];
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                p0[o] = inPtr[2 * o];
                p1[o] = inPtr[2 * o + 1];
              }
            });
          } else if (numOfSubArrs == 3) {
            T* p0 = outPtrs[0];
            T* p1 = outPtrs[1];
            T* p2 = outPtrs[2];
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                p0[o] = inPtr[3 * o];
                p1[o] = inPtr[3 * o + 1];
                p2[o] = inPtr[3 * o + 2];
              }
            });
          } else if (numOfSubArrs == 4) {
            T* p0 = outPtrs[0];
            T* p1 = outPtrs[1];
            T* p2 = outPtrs[2];
            T* p3 = outPtrs[3];
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                p0[o] = inPtr[4 * o];
                p1[o] = inPtr[4 * o + 1];
                p2[o] = inPtr[4 * o + 2];
                p3[o] = inPtr[4 * o + 3];
              }
            });
          } else {
            stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
              for (LongType o = start; o < stop; ++o) {
                const T* src = inPtr + o * numOfSubArrs;
                for (int i = 0; i < numOfSubArrs; ++i) outPtrs[i][o] = src[i];
              }
            });
          }
          return;
        }

        const size_t chunkBytes = static_cast<size_t>(inner) * sizeof(T);
        const sd::LongType rowStride = static_cast<sd::LongType>(numOfSubArrs) * inner;
        stackRunSpinOrParallel_(outer, totalBytes, [&](LongType start, LongType stop) {
          for (LongType o = start; o < stop; ++o) {
            const T* srcBase = inPtr + o * rowStride;
            const sd::LongType dstOff = o * inner;
            for (int i = 0; i < numOfSubArrs; ++i) {
              std::memcpy(outPtrs[i] + dstOff, srcBase + i * inner, chunkBytes);
            }
          }
        });
        return;
      }
    }

    std::vector<sd::LongType> dimVec = {dim};
    auto vec = ShapeUtils::evalDimsToExclude(input.rankOf(), 1,dimVec.data());
    auto xTadPack = ConstantTadHelper::getInstance().tadForDimensions(
        input.shapeInfo(), vec);
    auto xTadShapeInfo = xTadPack->primaryShapeInfo();
    delete vec;

    const sd::LongType tadLength = shape::length(xTadShapeInfo);
    const size_t bytesToCopy = tadLength * sizeof(T);

    // memcpy only into an output that holds its elements in the TAD's own memory order (sameDenseLayout); every other
    // one is written by TransformAny Assign, which maps logical coordinates through each side's own strides. Decided
    // per output: outputs may differ in layout.
    stackRunSpinOrParallel_(numOfSubArrs, static_cast<size_t>(numOfSubArrs) * bytesToCopy, [&](LongType start, LongType stop) {
      for (auto i = start; i < stop; i++) {
        auto xBuff = input.bufferWithOffset(xTadPack->primaryOffsets()[i]);
        if (sameDenseLayout(xTadShapeInfo, outArrs[i]->shapeInfo())) {
          std::memcpy(outArrs[i]->buffer(), xBuff, bytesToCopy);
          continue;
        }
        NativeOpExecutioner::execTransformAny(
            input.getContext(), transform::Assign, xBuff, xTadShapeInfo, nullptr /*input specialBuffer*/,
            nullptr /*input special*/, outArrs[i]->buffer(), outArrs[i]->shapeInfo(), nullptr /*output specialBuffer*/,
            nullptr /*output special*/, nullptr, false /*allowParallelism*/);
      }
    });
  }
}

////////////////////////////////////////////////////////////////////////
void unstack(LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim) {
  // Strings have their own byte lengths and SD_COMMON_TYPES holds no string type: string_stack.h.
  if (input.isS()) {
    unstackStrings(input, outArrs, dim);
    return;
  }
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(input.dataType())) {
    requireFp8Storage("helpers::unstack", outArrs, input.dataType());
    Fp8StorageViews inputs({&input});
    Fp8StorageViews outputs(outArrs);
    unstack_<uint8_t>(context, *inputs.arrays[0], outputs.arrays, dim);
    return;
  }
#endif
  BUILD_SINGLE_SELECTOR(input.dataType(), unstack_, (context, input, outArrs, dim), SD_COMMON_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unstack_,
                      (LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim), 
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif