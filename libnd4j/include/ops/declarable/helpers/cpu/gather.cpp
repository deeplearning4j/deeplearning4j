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
#include <cstring>

#include <numeric>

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
#if NOT_EXCLUDED(OP_gather)
namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
// Cross-backend gather index contract (identical in helpers/cuda/gather.cu and in gather_nd on
// CPU/CUDA/Vulkan): an out-of-range index is CLAMPED to [0, dim - 1], where dim is the size of the
// dimension being indexed (per axis, not the total input length). Negative indices are not
// wrapped (they clamp to 0); framework wrapping happens at import time. Every output element is
// written - nothing is skipped and nothing is zero-filled.
static SD_INLINE sd::LongType clampGatherIndex(const sd::LongType value, const sd::LongType dim) {
  return value < 0 ? 0 : (value >= dim ? dim - 1 : value);
}

////////////////////////////////////////////////////////////////////////
// Rank-1 input: every gathered "slice" is one element. Output shape == indices shape, so output
// logical index i pairs with indicesVec[i]. Input and output may be arbitrary (offset/stepped)
// views: bufferAsT() is already shifted to each view base and offsets are stride-derived.
// Typed copy keeps every dtype exact (no double round trip).
template <typename T>
static void gatherRank1Input_(NDArray* input, NDArray* output, const std::vector<sd::LongType>& indicesVec) {
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const sd::LongType xStride = shape::stride(input->shapeInfo())[0];
  const sd::LongType* gatherIndices = indicesVec.data();
  const sd::LongType numIndices = static_cast<sd::LongType>(indicesVec.size());

  if (isTadContiguous(output->shapeInfo())) {
    // dense C-strided output (rank 0 included): buffer position == logical C index
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        z[i] = x[gatherIndices[i] * xStride];
      }
    };
    samediff::Threads::parallel_for(func, 0, numIndices);
  } else {
    const sd::LongType zRank = output->rankOf();
    const sd::LongType* zShape = shape::shapeOf(output->shapeInfo());
    const sd::LongType* zStride = shape::stride(output->shapeInfo());
    auto func = PRAGMA_THREADS_FOR {
      sd::LongType zCoords[SD_MAX_RANK];
      for (auto i = start; i < stop; i++) {
        sd::LongType zOffset;
        INDEX2COORDS(i, zRank, zShape, zCoords);
        COORDS2INDEX(zRank, zStride, zCoords, zOffset);
        z[zOffset] = x[gatherIndices[i] * xStride];
      }
    };
    samediff::Threads::parallel_for(func, 0, numIndices);
  }
}

////////////////////////////////////////////////////////////////////////
// Index read for every declared integer index dtype (ALL_INTS): logical (C-order) element i of
// the (possibly offset/stepped/F-order) indices view, value = static_cast<LongType>(stored value)
// - the same semantics as the CUDA widening kernel (gather_index_cast.cuh) - clamped per axis.
template <typename Y>
static void gatherReadIndices_(NDArray* indices, const sd::LongType dimSize, std::vector<sd::LongType>& indicesVec) {
  const Y* y = indices->bufferAsT<Y>();
  const sd::LongType rank = indices->rankOf();
  const sd::LongType* yShape = shape::shapeOf(indices->shapeInfo());
  const sd::LongType* yStride = shape::stride(indices->shapeInfo());
  sd::LongType* out = indicesVec.data();
  auto func = PRAGMA_THREADS_FOR {
    sd::LongType yCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      sd::LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      out[i] = clampGatherIndex(static_cast<sd::LongType>(y[yOffset]), dimSize);
    }
  };
  samediff::Threads::parallel_for(func, 0, static_cast<sd::LongType>(indicesVec.size()));
}

////////////////////////////////////////////////////////////////////////
void gather(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output,
            const std::vector<LongType>& intArgs) {
  sd::LongType axis = intArgs.size() > 0 ? intArgs[0] : 0;
  const sd::LongType inputRank = input->rankOf();
  if (axis < 0) axis += inputRank;

  const sd::LongType numOfIntArgs = intArgs.size();
  // Clamp limit: size of the gathered axis (for rank-1 input this equals the length).
  const sd::LongType dimSize = input->sizeAt(axis);

  // NOTE: eager index validation (checkIndices=true) is done in the generic gather op; the
  // kernel itself always clamps so it stays memory-safe when validation is off or skipped.
  //
  // Indices come either from the indices array or from int args (host values). Both are
  // pre-fetched and clamped once here so the copy loops below never branch on bounds.
  NDArray::preparePrimaryUse({output}, {input, indices});

  std::vector<sd::LongType> indicesVec;
  sd::LongType indicesRank = 0;
  if (indices != nullptr) {
    indicesVec.resize(static_cast<size_t>(indices->lengthOf()));
    BUILD_SINGLE_SELECTOR(indices->dataType(), gatherReadIndices_, (indices, dimSize, indicesVec), SD_INTEGER_TYPES);
    indicesRank = indices->rankOf();
  } else {
    // shape function: exactly one int-arg index -> scalar index (axis removed),
    // more than one -> vector index of length numOfIntArgs - 1
    indicesVec.resize(numOfIntArgs - 1);
    for (sd::LongType i = 1; i < numOfIntArgs; i++) {
      indicesVec[i - 1] = clampGatherIndex(intArgs[i], dimSize);
    }
    indicesRank = numOfIntArgs == 2 ? 0 : 1;
  }
  const sd::LongType numGatherOps = static_cast<sd::LongType>(indicesVec.size());

  if (inputRank == 1) {
    // Rank-1 input. getSubArrShapeAndOffsets cannot be used here: when every dimension is
    // excluded it emits sequential (stride-ignoring) scalar offsets, which is wrong for views.
    BUILD_SINGLE_SELECTOR(input->dataType(), gatherRank1Input_, (input, output, indicesVec), SD_COMMON_TYPES);
  } else {
    // For gather with axis=A on input shape [..., dimA, ...] and indices shape [I1, I2, ...]:
    // - output shape is input[0:A] + indices_shape + input[A+1:]
    // - input is split along A into dimA sub-arrays; output sub-array i receives input
    //   sub-array indicesVec[i].
    // inputRank >= 2 guarantees the excluded-dimension lists are strict subsets of each rank,
    // so both calls produce stride-derived offsets relative to the (already shifted) view base.
    // Scalar indices give an empty dimsOut: one output sub-array == whole output, offset 0.
    std::vector<sd::LongType> dimsOut(indicesRank);
    std::iota(dimsOut.begin(), dimsOut.end(), axis);  // axis, axis+1, ... axis+indicesRank-1

    sd::LongType *inSubArrShapeInfo(nullptr), *outSubArrShapeInfo(nullptr);
    sd::LongType *inSubArrOffsets(nullptr), *outSubArrOffsets(nullptr);

    input->getSubArrShapeAndOffsets({axis}, inSubArrShapeInfo, inSubArrOffsets);
    output->getSubArrShapeAndOffsets(dimsOut, outSubArrShapeInfo, outSubArrOffsets);

    const auto inSubArrLen = shape::length(inSubArrShapeInfo);
    const auto outSubArrLen = shape::length(outSubArrShapeInfo);
    if (inSubArrLen != outSubArrLen) {
      std::string error = "gather: sub-array length mismatch - input ";
      error += std::to_string(inSubArrLen);
      error += " != output ";
      error += std::to_string(outSubArrLen);
      error += ". Input shape: ";
      error += ShapeUtils::shapeAsString(input->shapeInfo());
      error += ", Output shape: ";
      error += ShapeUtils::shapeAsString(output->shapeInfo());
      error += ", axis: ";
      error += std::to_string(axis);
      RELEASE(inSubArrShapeInfo, input->getContext()->getWorkspace());
      RELEASE(inSubArrOffsets, input->getContext()->getWorkspace());
      RELEASE(outSubArrShapeInfo, output->getContext()->getWorkspace());
      RELEASE(outSubArrOffsets, output->getContext()->getWorkspace());
      THROW_EXCEPTION(error.c_str());
    }

    // memcpy only with an explicit dense C-stride proof for both sub-arrays (same shape)
    const bool canUseMemcpy = isTadContiguous(inSubArrShapeInfo) && isTadContiguous(outSubArrShapeInfo) &&
                              input->dataType() == output->dataType();
    const auto elementSize = input->sizeOfT();
    const auto bytesToCopy = inSubArrLen * elementSize;

    // buffer() / bufferWithOffset() are already shifted to the view base; sub-array offsets are
    // relative element offsets, so the view offset is applied exactly once.
    auto inputBuffer = input->buffer();
    auto outputBuffer = output->buffer();
    const sd::LongType* gatherIndices = indicesVec.data();

    if (canUseMemcpy) {
      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
          const auto offsetIn = inSubArrOffsets[gatherIndices[i]];
          const auto offsetOut = outSubArrOffsets[i];
          std::memcpy(reinterpret_cast<int8_t*>(outputBuffer) + offsetOut * elementSize,
                      reinterpret_cast<const int8_t*>(inputBuffer) + offsetIn * elementSize, bytesToCopy);
        }
      };
      samediff::Threads::parallel_tad(func, 0, numGatherOps);
    } else {
      // strided / F-order sub-arrays: stride-aware dtype-exact assign per sub-array
      auto inShapeCast = const_cast<sd::LongType*>(inSubArrShapeInfo);
      auto outShapeCast = const_cast<sd::LongType*>(outSubArrShapeInfo);

      auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
          const auto offsetIn = inSubArrOffsets[gatherIndices[i]];
          const auto offsetOut = outSubArrOffsets[i];

          NativeOpExecutioner::execTransformAny(input->getContext(), transform::Assign,
                                                input->bufferWithOffset(offsetIn), inShapeCast, nullptr, nullptr,
                                                output->bufferWithOffset(offsetOut), outShapeCast, nullptr, nullptr,
                                                nullptr, false);
        }
      };
      samediff::Threads::parallel_tad(func, 0, numGatherOps);
    }

    // Free sub-array shape/offset tables (ALLOCATEd by getSubArrShapeAndOffsets on each
    // array's own workspace).
    RELEASE(inSubArrShapeInfo, input->getContext()->getWorkspace());
    RELEASE(inSubArrOffsets, input->getContext()->getWorkspace());
    RELEASE(outSubArrShapeInfo, output->getContext()->getWorkspace());
    RELEASE(outSubArrOffsets, output->getContext()->getWorkspace());
  }

  NDArray::registerPrimaryUse({output}, {input, indices});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
