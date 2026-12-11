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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 07.03.2019
//
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/gather.h>
#include <legacy/NativeOpExecutioner.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstring>

#include <numeric>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace {

template <typename Fn>
static void gatherRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 1 || totalBytes <= 65536) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
  const sd::LongType envMax =
      std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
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
    const int workers = static_cast<int>(
        std::min<sd::LongType>({workItems, physMax, 8, std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int workers = static_cast<int>(
        std::min<sd::LongType>({workItems, physMax, std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

}  // namespace

// Helper to check if TAD is contiguous for memcpy optimization
static bool isTadContiguous(const sd::LongType* tadShapeInfo) {
  const int rank = shape::rank(tadShapeInfo);
  if (rank == 0) return true;

  const sd::LongType* shapePtr = shape::shapeOf(tadShapeInfo);
  const sd::LongType* stridePtr = shape::stride(tadShapeInfo);

  sd::LongType expectedStride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    if (shapePtr[i] == 1) continue;
    if (stridePtr[i] != expectedStride) return false;
    expectedStride *= shapePtr[i];
  }
  return true;
}

static bool gatherPackedCFastPath_(sd::NDArray* input, sd::NDArray* output, sd::LongType axis,
                                   const sd::LongType* indicesPtr, sd::LongType numIndices) {
  if (input->isEmpty() || output->isEmpty() || input->dataType() != output->dataType()) return false;
  if (input->ordering() != 'c' || output->ordering() != 'c') return false;
  if (!isTadContiguous(input->shapeInfo()) || !isTadContiguous(output->shapeInfo())) return false;
  const auto* inBytes = reinterpret_cast<const int8_t*>(input->bufferWithOffset(0));
  auto* outBytes = reinterpret_cast<int8_t*>(output->bufferWithOffset(0));
  if (inBytes == nullptr || outBytes == nullptr || inBytes == outBytes) return false;

  const int inputRank = input->rankOf();
  sd::LongType outerSize = 1;
  for (int d = 0; d < axis; ++d) outerSize *= input->sizeAt(d);
  const sd::LongType axisSize = input->sizeAt(axis);
  sd::LongType innerElems = 1;
  for (int d = axis + 1; d < inputRank; ++d) innerElems *= input->sizeAt(d);
  if (outerSize <= 0 || axisSize <= 0 || innerElems <= 0) return false;
  if (outerSize * axisSize * innerElems != input->lengthOf()) return false;
  if (outerSize * numIndices * innerElems != output->lengthOf()) return false;

  const size_t elementSize = input->sizeOfT();
  const size_t innerBytes = static_cast<size_t>(innerElems) * elementSize;
  const size_t totalOutBytes = static_cast<size_t>(outerSize) * static_cast<size_t>(numIndices) * innerBytes;

  if (outerSize == 1) {
    auto copyRange = [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const sd::LongType idx = indicesPtr[i];
        int8_t* dst = outBytes + static_cast<size_t>(i) * innerBytes;
        if (idx >= 0 && idx < axisSize) {
          std::memcpy(dst, inBytes + static_cast<size_t>(idx) * innerBytes, innerBytes);
        } else {
          std::memset(dst, 0, innerBytes);
        }
      }
    };
    gatherRunSpinOrParallel_(numIndices, totalOutBytes, copyRange);
    return true;
  }

  const size_t inOuterStride = static_cast<size_t>(axisSize) * innerBytes;
  const size_t outOuterStride = static_cast<size_t>(numIndices) * innerBytes;
  if (totalOutBytes <= 65536) {
    for (sd::LongType o = 0; o < outerSize; ++o) {
      const int8_t* inSlice = inBytes + static_cast<size_t>(o) * inOuterStride;
      int8_t* outSlice = outBytes + static_cast<size_t>(o) * outOuterStride;
      for (sd::LongType j = 0; j < numIndices; ++j) {
        const sd::LongType idx = indicesPtr[j];
        int8_t* dst = outSlice + static_cast<size_t>(j) * innerBytes;
        if (idx >= 0 && idx < axisSize) {
          std::memcpy(dst, inSlice + static_cast<size_t>(idx) * innerBytes, innerBytes);
        } else {
          std::memset(dst, 0, innerBytes);
        }
      }
    }
  } else if (outerSize >= 8 || outerSize >= numIndices) {
    gatherRunSpinOrParallel_(outerSize, totalOutBytes, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType o = start; o < stop; ++o) {
        const int8_t* inSlice = inBytes + static_cast<size_t>(o) * inOuterStride;
        int8_t* outSlice = outBytes + static_cast<size_t>(o) * outOuterStride;
        for (sd::LongType j = 0; j < numIndices; ++j) {
          const sd::LongType idx = indicesPtr[j];
          int8_t* dst = outSlice + static_cast<size_t>(j) * innerBytes;
          if (idx >= 0 && idx < axisSize) {
            std::memcpy(dst, inSlice + static_cast<size_t>(idx) * innerBytes, innerBytes);
          } else {
            std::memset(dst, 0, innerBytes);
          }
        }
      }
    });
  } else {
    const sd::LongType totalSlices = outerSize * numIndices;
    gatherRunSpinOrParallel_(totalSlices, totalOutBytes, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType flat = start; flat < stop; ++flat) {
        const sd::LongType o = flat / numIndices;
        const sd::LongType j = flat % numIndices;
        const sd::LongType idx = indicesPtr[j];
        int8_t* dst = outBytes + static_cast<size_t>(o) * outOuterStride + static_cast<size_t>(j) * innerBytes;
        if (idx >= 0 && idx < axisSize) {
          std::memcpy(dst, inBytes + static_cast<size_t>(o) * inOuterStride + static_cast<size_t>(idx) * innerBytes,
                      innerBytes);
        } else {
          std::memset(dst, 0, innerBytes);
        }
      }
    });
  }
  return true;
}
// Helper to check if array is packed F-order (ascending strides 1, d0, d0*d1, ...)
static bool isPackedFOrder_(const sd::LongType* shapeInfo) {
  const int rank = shape::rank(shapeInfo);
  if (rank == 0) return true;
  const sd::LongType* shapePtr = shape::shapeOf(shapeInfo);
  const sd::LongType* stridePtr = shape::stride(shapeInfo);
  sd::LongType expectedStride = 1;
  for (int i = 0; i < rank; ++i) {
    if (shapePtr[i] == 1) continue;
    if (stridePtr[i] != expectedStride) return false;
    expectedStride *= shapePtr[i];
  }
  return true;
}

template <typename ElemT>
static void gatherPackedFAxis0Typed_(const ElemT* src, ElemT* dst, sd::LongType axisSize, sd::LongType innerElems,
                                     const sd::LongType* indicesPtr, sd::LongType numIndices) {
  const size_t totalBytes = static_cast<size_t>(innerElems) * static_cast<size_t>(numIndices) * sizeof(ElemT);
  auto copyCols = [&](sd::LongType cStart, sd::LongType cStop) {
    for (sd::LongType c = cStart; c < cStop; ++c) {
      const ElemT* srcCol = src + c * axisSize;
      ElemT* dstCol = dst + c * numIndices;
      for (sd::LongType i = 0; i < numIndices; ++i) {
        const sd::LongType idx = indicesPtr[i];
        dstCol[i] = (idx >= 0 && idx < axisSize) ? srcCol[idx] : static_cast<ElemT>(0);
      }
    }
  };
  if (innerElems <= 1 || totalBytes <= 65536) {
    copyCols(0, innerElems);
  } else {
    auto func = PRAGMA_THREADS_FOR { copyCols(start, stop); };
    samediff::Threads::parallel_tad(func, 0, innerElems);
  }
}

static bool gatherPackedFFastPath_(sd::NDArray* input, sd::NDArray* output, sd::LongType axis,
                                   const sd::LongType* indicesPtr, sd::LongType numIndices) {
  if (input->isEmpty() || output->isEmpty() || input->dataType() != output->dataType()) return false;
  if (input->ordering() != 'f' || output->ordering() != 'f') return false;
  if (!isPackedFOrder_(input->shapeInfo()) || !isPackedFOrder_(output->shapeInfo())) return false;
  const auto* inBytes = reinterpret_cast<const int8_t*>(input->bufferWithOffset(0));
  auto* outBytes = reinterpret_cast<int8_t*>(output->bufferWithOffset(0));
  if (inBytes == nullptr || outBytes == nullptr || inBytes == outBytes) return false;

  const int inputRank = input->rankOf();
  sd::LongType outerSize = 1;
  for (int d = 0; d < axis; ++d) outerSize *= input->sizeAt(d);
  const sd::LongType axisSize = input->sizeAt(axis);
  sd::LongType innerElems = 1;
  for (int d = axis + 1; d < inputRank; ++d) innerElems *= input->sizeAt(d);
  if (outerSize <= 0 || axisSize <= 0 || innerElems <= 0) return false;
  if (outerSize * axisSize * innerElems != input->lengthOf()) return false;
  if (outerSize * numIndices * innerElems != output->lengthOf()) return false;

  const size_t elementSize = input->sizeOfT();
  if (outerSize == 1) {
    if (elementSize == 4) {
      gatherPackedFAxis0Typed_(reinterpret_cast<const uint32_t*>(inBytes), reinterpret_cast<uint32_t*>(outBytes),
                               axisSize, innerElems, indicesPtr, numIndices);
      return true;
    }
    if (elementSize == 2) {
      gatherPackedFAxis0Typed_(reinterpret_cast<const uint16_t*>(inBytes), reinterpret_cast<uint16_t*>(outBytes),
                               axisSize, innerElems, indicesPtr, numIndices);
      return true;
    }
    if (elementSize == 8) {
      gatherPackedFAxis0Typed_(reinterpret_cast<const uint64_t*>(inBytes), reinterpret_cast<uint64_t*>(outBytes),
                               axisSize, innerElems, indicesPtr, numIndices);
      return true;
    }
    if (elementSize == 1) {
      gatherPackedFAxis0Typed_(reinterpret_cast<const uint8_t*>(inBytes), reinterpret_cast<uint8_t*>(outBytes),
                               axisSize, innerElems, indicesPtr, numIndices);
      return true;
    }
    return false;
  }

  // For axis > 0 in packed F-order, dims [0..axis-1] (outerSize elements) are contiguous!
  const size_t outerBytes = static_cast<size_t>(outerSize) * elementSize;
  const size_t inInnerStride = static_cast<size_t>(axisSize) * outerBytes;
  const size_t outInnerStride = static_cast<size_t>(numIndices) * outerBytes;
  const size_t totalOutBytes = static_cast<size_t>(innerElems) * outInnerStride;
  auto copyInner = [&](sd::LongType cStart, sd::LongType cStop) {
    for (sd::LongType c = cStart; c < cStop; ++c) {
      const int8_t* inSlice = inBytes + static_cast<size_t>(c) * inInnerStride;
      int8_t* outSlice = outBytes + static_cast<size_t>(c) * outInnerStride;
      for (sd::LongType i = 0; i < numIndices; ++i) {
        const sd::LongType idx = indicesPtr[i];
        int8_t* dst = outSlice + static_cast<size_t>(i) * outerBytes;
        if (idx >= 0 && idx < axisSize) {
          std::memcpy(dst, inSlice + static_cast<size_t>(idx) * outerBytes, outerBytes);
        } else {
          std::memset(dst, 0, outerBytes);
        }
      }
    }
  };
  if (innerElems <= 1 || totalOutBytes <= 65536) {
    copyInner(0, innerElems);
  } else {
    auto func = PRAGMA_THREADS_FOR { copyInner(start, stop); };
    samediff::Threads::parallel_tad(func, 0, innerElems);
  }
  return true;
}

template <typename ElemT>
static void gatherCopyStridedSlice_(const ElemT* srcBase, const sd::LongType* inShapeInfo, ElemT* dstBase,
                                    const sd::LongType* outShapeInfo, sd::LongType copyLen) {
  const int inRank = shape::rank(inShapeInfo);
  const int outRank = shape::rank(outShapeInfo);
  if (inRank == 1 && outRank == 1) {
    const sd::LongType inStride = shape::stride(inShapeInfo)[0];
    const sd::LongType outStride = shape::stride(outShapeInfo)[0];
    for (sd::LongType k = 0; k < copyLen; ++k) {
      dstBase[k * outStride] = srcBase[k * inStride];
    }
    return;
  }
  const sd::LongType* inShape = shape::shapeOf(inShapeInfo);
  const sd::LongType* inStride = shape::stride(inShapeInfo);
  const sd::LongType* outShape = shape::shapeOf(outShapeInfo);
  const sd::LongType* outStride = shape::stride(outShapeInfo);
  sd::LongType inCoords[SD_MAX_RANK];
  sd::LongType outCoords[SD_MAX_RANK];
  for (sd::LongType k = 0; k < copyLen; ++k) {
    sd::LongType inOff = 0, outOff = 0;
    INDEX2COORDS(k, inRank, inShape, inCoords);
    COORDS2INDEX(inRank, inStride, inCoords, inOff);
    INDEX2COORDS(k, outRank, outShape, outCoords);
    COORDS2INDEX(outRank, outStride, outCoords, outOff);
    dstBase[outOff] = srcBase[inOff];
  }
}

#if NOT_EXCLUDED(OP_gather)
namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
// Cross-backend gather index contract (ADR 0128; identical in helpers/cuda/gather.cu, gather_nd,
// and embedding_lookup on CPU/CUDA/Vulkan/Triton): an out-of-range index (negative, or >= the size
// of the dimension being gathered) produces ZERO for the whole slice it would have selected -- it
// is never clamped to the nearest valid element. gather_bp is the exact adjoint: it skips (does not
// accumulate into) any contribution whose forward index was out of range. Every output element is
// still written -- the op is a total function, just with a defined-zero branch for bad indices.
////////////////////////////////////////////////////////////////////////
// checkIndices arms the device record (gather.h). CPU indices are always host-actual, so the generic gather op's
// host check is the whole CPU check and there is nothing to arm here.
void gather(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output,
            const std::vector<LongType>& intArgs, const bool /*checkIndices*/) {
  sd::LongType axis = intArgs.size() > 0 ? intArgs[0] : 0;
  const sd::LongType inputRank = input->rankOf();
  if (axis < 0) axis += inputRank;

  const sd::LongType numOfIntArgs = intArgs.size();

  // Special handling for 1D input with axis=0
  // This handles cases like gathering from shape arrays where we want flat indexing
  bool is1DFlatGather = (inputRank == 1 && axis == 0);

  NDArray::preparePrimaryUse({output}, {input, indices});

  if (indices != nullptr) {
    // NOTE: Index validation is done in the main gather op when checkIndices=true
    // We skip redundant validation here for performance

    // Pre-fetch all indices to avoid virtual function calls in hot loop. An index outside the gathered
    // axis gathers zeros, as on CUDA: it used to be clamped to the nearest element in the 1D case (another
    // element's value) and skipped elsewhere (an unwritten output slice).
    const sd::LongType numIndices = indices->lengthOf();
    const sd::LongType limit = input->sizeAt(axis);
    sd::LongType idxStack[64];
    std::vector<sd::LongType> idxHeap;
    sd::LongType* indicesPtr = idxStack;
    if (numIndices > 64) {
      idxHeap.resize(static_cast<size_t>(numIndices));
      indicesPtr = idxHeap.data();
    }
    bool anyOutOfRange = false;
    const bool idxContigC = (indices->ordering() == 'c') && isTadContiguous(indices->shapeInfo());
    if (idxContigC && indices->dataType() == sd::DataType::INT64) {
      const auto* rawIdx = reinterpret_cast<const sd::LongType*>(indices->bufferWithOffset(0));
      for (sd::LongType i = 0; i < numIndices; ++i) {
        const sd::LongType v = rawIdx[i];
        indicesPtr[i] = v;
        if (v < 0 || v >= limit) anyOutOfRange = true;
      }
    } else if (idxContigC && indices->dataType() == sd::DataType::INT32) {
      const auto* rawIdx = reinterpret_cast<const int32_t*>(indices->bufferWithOffset(0));
      for (sd::LongType i = 0; i < numIndices; ++i) {
        const sd::LongType v = static_cast<sd::LongType>(rawIdx[i]);
        indicesPtr[i] = v;
        if (v < 0 || v >= limit) anyOutOfRange = true;
      }
    } else {
      for (sd::LongType i = 0; i < numIndices; ++i) {
        const sd::LongType v = indices->e<sd::LongType>(i);
        indicesPtr[i] = v;
        if (v < 0 || v >= limit) anyOutOfRange = true;
      }
    }

    if (gatherPackedCFastPath_(input, output, axis, indicesPtr, numIndices)) {
      NDArray::registerPrimaryUse({output}, {input, indices});
      return;
    }

    int idxNonUnitDims = 0;
    for (int d = 0; d < indices->rankOf(); ++d) {
      if (indices->sizeAt(d) > 1) ++idxNonUnitDims;
    }
    if (idxNonUnitDims <= 1 && gatherPackedFFastPath_(input, output, axis, indicesPtr, numIndices)) {
      NDArray::registerPrimaryUse({output}, {input, indices});
      return;
    }

    const bool out1DOrContigC =
        output->rankOf() == 1 || (output->ordering() == 'c' && isTadContiguous(output->shapeInfo()));
    if (is1DFlatGather && out1DOrContigC) {
      // Special case: 1D input with axis=0 - honor input/output offsets and strides
      // so strided 1D views (e.g., matrix columns passed to random_shuffle) never read adjacent elements.
      const auto inputType = input->dataType();
      const auto outputType = output->dataType();
      const sd::LongType inStride = input->strideAt(0);
      const sd::LongType outStride = output->rankOf() == 1 ? output->strideAt(0) : 1;

      // Fast path for common type combinations
      if (inputType == outputType && inputType == sd::DataType::FLOAT32) {
        const auto* inBuff = reinterpret_cast<const float*>(input->bufferWithOffset(0));
        auto* outBuff = reinterpret_cast<float*>(output->bufferWithOffset(0));
        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            const auto idx = indicesPtr[i];
            outBuff[i * outStride] = idx >= 0 && idx < limit ? inBuff[idx * inStride] : 0.0f;
          }
        };
        samediff::Threads::parallel_for(func, 0, numIndices);
      } else if (inputType == outputType && inputType == sd::DataType::DOUBLE) {
        const auto* inBuff = reinterpret_cast<const double*>(input->bufferWithOffset(0));
        auto* outBuff = reinterpret_cast<double*>(output->bufferWithOffset(0));
        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            const auto idx = indicesPtr[i];
            outBuff[i * outStride] = idx >= 0 && idx < limit ? inBuff[idx * inStride] : 0.0;
          }
        };
        samediff::Threads::parallel_for(func, 0, numIndices);
      } else if (inputType == outputType && inputType == sd::DataType::INT64) {
        const auto* inBuff = reinterpret_cast<const sd::LongType*>(input->bufferWithOffset(0));
        auto* outBuff = reinterpret_cast<sd::LongType*>(output->bufferWithOffset(0));
        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            const auto idx = indicesPtr[i];
            outBuff[i * outStride] = idx >= 0 && idx < limit ? inBuff[idx * inStride] : 0;
          }
        };
        samediff::Threads::parallel_for(func, 0, numIndices);
      } else {
        // Fallback for other types
        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            const auto idx = indicesPtr[i];
            output->p(i, idx >= 0 && idx < limit ? input->e<double>(idx) : 0.0);
          }
        };
        samediff::Threads::parallel_for(func, 0, numIndices);
      }

    } else {
      // Standard gather implementation using getSubArrShapeAndOffsets
      //
      // For gather with axis=A on input shape [..., dimA, ...] and indices shape [I1, I2, ...]:
      // - Output shape is: input[0:A] + indices_shape + input[A+1:]
      // - We split input along axis into sub-arrays, then copy the indexed ones to output
      //
      // This approach uses getSubArrShapeAndOffsets which correctly handles all rank combinations.

      const sd::LongType indicesRank = indices->rankOf();
      const sd::LongType numGatherOps = indices->lengthOf();
      const sd::LongType numInputSlices = input->sizeAt(axis);

      // Build output dimension list: the indices-shaped dimensions in output
      std::vector<sd::LongType> dimsOut(indicesRank);
      std::iota(dimsOut.begin(), dimsOut.end(), axis);  // axis, axis+1, ... axis+indicesRank-1

      sd::LongType *inSubArrShapeInfo(nullptr), *outSubArrShapeInfo(nullptr);
      sd::LongType *inSubArrOffsets(nullptr), *outSubArrOffsets(nullptr);

      input->getSubArrShapeAndOffsets({axis}, inSubArrShapeInfo, inSubArrOffsets);
      output->getSubArrShapeAndOffsets(dimsOut, outSubArrShapeInfo, outSubArrOffsets);

      auto inSubArrLen = shape::length(inSubArrShapeInfo);
      auto outSubArrLen = shape::length(outSubArrShapeInfo);

      // Both sub-array lengths should match (they represent the same slice shape)
      auto copyLen = std::min(inSubArrLen, outSubArrLen);

      // Check if we can use memcpy (contiguous sub-arrays with same type)
      bool inContiguous = isTadContiguous(inSubArrShapeInfo);
      bool outContiguous = isTadContiguous(outSubArrShapeInfo);
      bool canUseMemcpy = inContiguous && outContiguous &&
                          input->dataType() == output->dataType();
      auto elementSize = input->sizeOfT();
      auto bytesToCopy = copyLen * elementSize;

      auto inputBuffer = input->buffer();
      auto outputBuffer = output->buffer();

      // The loops below skip an index outside the axis; its output slice is zeros.
      if (anyOutOfRange) output->nullify();

      if (canUseMemcpy) {
        // Fast path: memcpy for contiguous sub-arrays
        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            auto idx = indicesPtr[i];
            if (idx < 0 || idx >= numInputSlices) continue;

            auto offsetIn = inSubArrOffsets[idx];
            auto offsetOut = outSubArrOffsets[i];
            std::memcpy(reinterpret_cast<int8_t*>(outputBuffer) + offsetOut * elementSize,
                       reinterpret_cast<const int8_t*>(inputBuffer) + offsetIn * elementSize,
                       bytesToCopy);
          }
        };
        samediff::Threads::parallel_tad(func, 0, numGatherOps);
      } else if (input->dataType() == output->dataType() &&
                 (elementSize == 1 || elementSize == 2 || elementSize == 4 || elementSize == 8)) {
        // Direct strided slice copy without per-slice NativeOpExecutioner dispatch overhead.
        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            const auto idx = indicesPtr[i];
            if (idx < 0 || idx >= numInputSlices) continue;

            const auto offsetIn = inSubArrOffsets[idx];
            const auto offsetOut = outSubArrOffsets[i];
            if (elementSize == 4) {
              gatherCopyStridedSlice_(reinterpret_cast<const uint32_t*>(input->bufferWithOffset(offsetIn)),
                                      inSubArrShapeInfo,
                                      reinterpret_cast<uint32_t*>(output->bufferWithOffset(offsetOut)),
                                      outSubArrShapeInfo, copyLen);
            } else if (elementSize == 2) {
              gatherCopyStridedSlice_(reinterpret_cast<const uint16_t*>(input->bufferWithOffset(offsetIn)),
                                      inSubArrShapeInfo,
                                      reinterpret_cast<uint16_t*>(output->bufferWithOffset(offsetOut)),
                                      outSubArrShapeInfo, copyLen);
            } else if (elementSize == 8) {
              gatherCopyStridedSlice_(reinterpret_cast<const uint64_t*>(input->bufferWithOffset(offsetIn)),
                                      inSubArrShapeInfo,
                                      reinterpret_cast<uint64_t*>(output->bufferWithOffset(offsetOut)),
                                      outSubArrShapeInfo, copyLen);
            } else {
              gatherCopyStridedSlice_(reinterpret_cast<const uint8_t*>(input->bufferWithOffset(offsetIn)),
                                      inSubArrShapeInfo,
                                      reinterpret_cast<uint8_t*>(output->bufferWithOffset(offsetOut)),
                                      outSubArrShapeInfo, copyLen);
            }
          }
        };
        samediff::Threads::parallel_tad(func, 0, numGatherOps);
      } else {
        // Fallback: element-by-element copy using NativeOpExecutioner
        auto inShapeCast = const_cast<sd::LongType*>(inSubArrShapeInfo);
        auto outShapeCast = const_cast<sd::LongType*>(outSubArrShapeInfo);

        auto func = PRAGMA_THREADS_FOR {
          for (auto i = start; i < stop; i++) {
            auto idx = indicesPtr[i];
            if (idx < 0 || idx >= numInputSlices) continue;

            auto offsetIn = inSubArrOffsets[idx];
            auto offsetOut = outSubArrOffsets[i];

            NativeOpExecutioner::execTransformAny(input->getContext(),
                                                  transform::Assign,
                                                  input->bufferWithOffset(offsetIn), inShapeCast,
                                                  nullptr, nullptr,
                                                  output->bufferWithOffset(offsetOut), outShapeCast,
                                                  nullptr, nullptr,
                                                  nullptr, false);
          }
        };
        samediff::Threads::parallel_tad(func, 0, numGatherOps);
      }

      RELEASE(inSubArrShapeInfo, input->getContext()->getWorkspace());
      RELEASE(inSubArrOffsets, input->getContext()->getWorkspace());
      RELEASE(outSubArrShapeInfo, output->getContext()->getWorkspace());
      RELEASE(outSubArrOffsets, output->getContext()->getWorkspace());
    }

  } else {
    // Integer arguments case
    // NOTE: Index validation is done in the main gather op when checkIndices=true
    // We skip redundant validation here for performance
    if (numOfIntArgs >= 2 &&
        gatherPackedCFastPath_(input, output, axis, intArgs.data() + 1, numOfIntArgs - 1)) {
      NDArray::registerPrimaryUse({output}, {input, indices});
      return;
    }

    // As with an indices array, an index outside the gathered axis gathers zeros.
    const sd::LongType limit = input->sizeAt(axis);
    if (numOfIntArgs == 2) {
      if (intArgs[1] < 0 || intArgs[1] >= limit) {
        output->nullify();
      } else if (is1DFlatGather) {
        // For 1D flat gather with single index
        auto value = input->e<double>(intArgs[1]);
        output->assign(value);
      } else {
        // Standard single index gather
        NDArray *copy = (*input)(intArgs[1], {axis});
        output->assign(copy);
        delete copy;
      }
    } else {
      if (is1DFlatGather) {
        // Multiple indices for 1D flat gather
        for (int i = 1; i < numOfIntArgs; ++i) {
          auto idx = intArgs[i];
          output->p(i - 1, idx >= 0 && idx < limit ? input->e<double>(idx) : 0.0);
        }
      } else {
        // Standard multiple indices gather
        // Use the same dimension calculation for input and output TADs
        std::vector<sd::LongType> axesVec = {axis};
        auto dimensions = ShapeUtils::evalDimsToExclude(input->rankOf(), 1, axesVec.data());

        // Get TAD packs - these are cached and should not be deleted
        auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimensions);
        auto tadPackOut = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimensions);

        // Validate TAD packs before use
        if (tadPack == nullptr || tadPackOut == nullptr) {
          if (dimensions) delete dimensions;
          THROW_EXCEPTION("gather: Failed to create TAD packs");
        }

        // Now safe to delete dimensions as TAD helper has made internal copy
        delete dimensions;

        auto tadShapeInfo = tadPack->primaryShapeInfo();
        auto tadOffsets = tadPack->primaryOffsets();
        auto tadShapeInfoOut = tadPackOut->primaryShapeInfo();
        auto tadOffsetsOut = tadPackOut->primaryOffsets();

        // Validate that input and output TAD shapes match
        auto inputTadLength = shape::length(tadShapeInfo);
        auto outputTadLength = shape::length(tadShapeInfoOut);
        if (inputTadLength != outputTadLength) {
          std::string error = "gather: TAD shape mismatch - input TAD length ";
          error += std::to_string(inputTadLength);
          error += " != output TAD length ";
          error += std::to_string(outputTadLength);
          error += ". Input shape: ";
          error += ShapeUtils::shapeAsString(input->shapeInfo());
          error += ", Output shape: ";
          error += ShapeUtils::shapeAsString(output->shapeInfo());
          error += ", axis: ";
          error += std::to_string(axis);
          THROW_EXCEPTION(error.c_str());
        }

        // Number of gather operations (number of indices provided as int args)
        const sd::LongType numGatherOps = numOfIntArgs - 1;

        // Validate bounds before parallel execution
        if (numGatherOps > tadPackOut->numberOfTads()) {
          std::string error = "gather: number of indices ";
          error += std::to_string(numGatherOps);
          error += " exceeds output TAD count ";
          error += std::to_string(tadPackOut->numberOfTads());
          THROW_EXCEPTION(error.c_str());
        }

        auto numInputTads = tadPack->numberOfTads();

        // The loops below skip an index outside the axis; its output TAD is zeros.
        for (sd::LongType i = 1; i < numOfIntArgs; ++i) {
          if (intArgs[i] < 0 || intArgs[i] >= numInputTads) {
            output->nullify();
            break;
          }
        }

        // Check if we can use memcpy (contiguous TADs with same type)
        bool canUseMemcpy = isTadContiguous(tadShapeInfo) &&
                            isTadContiguous(tadShapeInfoOut) &&
                            input->dataType() == output->dataType();
        auto tadLength = shape::length(tadShapeInfo);
        auto bytesToCopy = tadLength * input->sizeOfT();

        if (canUseMemcpy) {
          // Fast path: use memcpy for contiguous TADs
          auto func = PRAGMA_THREADS_FOR {
            for (auto i = start; i < stop; i++) {
              auto idx = intArgs[i + 1];
              if (idx >= numInputTads || idx < 0) continue;

              auto offsetIn = tadOffsets[idx];
              auto offsetOut = tadOffsetsOut[i];
              std::memcpy(output->bufferWithOffset(offsetOut),
                         input->bufferWithOffset(offsetIn),
                         bytesToCopy);
            }
          };
          samediff::Threads::parallel_tad(func, 0, numGatherOps);
        } else {
          // Fallback: use NativeOpExecutioner
          auto func = PRAGMA_THREADS_FOR {
            for (auto i = start; i < stop; i++) {
              auto idx = intArgs[i + 1];
              if (idx >= numInputTads || idx < 0) continue;

              auto offsetIn = tadOffsets[idx];
              auto offsetOut = tadOffsetsOut[i];

              NativeOpExecutioner::execTransformAny(input->getContext(),
                                                    transform::Assign,
                                                    input->bufferWithOffset(offsetIn), const_cast<sd::LongType*>(tadShapeInfo),
                                                    nullptr, nullptr,
                                                    output->bufferWithOffset(offsetOut), const_cast<sd::LongType*>(tadShapeInfoOut),
                                                    nullptr, nullptr,
                                                    nullptr, false);
            }
          };
          samediff::Threads::parallel_tad(func, 0, numGatherOps);
        }
      }
    }
  }

  NDArray::registerPrimaryUse({output}, {input, indices});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
