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
// Created by Yurii Shyrma on 02.01.2018
//
#include <array/DataTypeUtils.h>
#include <array/ResultSet.h>

#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/helpers/fp8_storage_views.h>
#include <ops/declarable/helpers/stack.h>
#include <ops/declarable/helpers/string_stack.h>

#include "execution/cuda/LaunchDims.h"
#include <legacy/NativeOpExecutioner.h>

namespace sd {
class DataBuffer;
bool cudaWriteSmallHostMirrorAsync(DataBuffer* db, const void* srcBytes, size_t numBytes,
                                   const cudaStream_t* streamPtr);

namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void stackScalarsCuda(void* pVx, void* vz, const LongType* zShapeInfo) {
  T* z = reinterpret_cast<T*>(vz);

  // Shared memory for caching shape information of z
  __shared__ LongType shared_zRank;
  __shared__ const LongType* shared_zShape;
  __shared__ const LongType* shared_zStride;

  __shared__ LongType zLen;
  __shared__ LongType totalThreads;

  // Initialize shared memory with shape information and other parameters
  if (threadIdx.x == 0) {
    // Cache the rank of the output tensor
    shared_zRank = shape::rank(zShapeInfo);

    // Cache the shape and stride pointers of the output tensor
    shared_zShape = shape::shapeOf(zShapeInfo);
    shared_zStride = shape::stride(zShapeInfo);

    // Cache the total length of the output tensor
    zLen = shape::length(zShapeInfo);

    // Calculate the total number of threads across all blocks
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
  }
  __syncthreads(); // Ensure all threads have access to the cached values

  // Calculate the global thread ID
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  // Temporary variables for coordinates and offset
  LongType zCoords[SD_MAX_RANK];
  LongType zOffset;

  // Iterate over the elements assigned to this thread
  for (LongType i = tid; i < zLen; i += totalThreads) {
    // Retrieve the pointer to the input scalar; null for an empty input or one of another dtype (stack_ converts that
    // one by an Assign), which this kernel does not write.
    const T* x = reinterpret_cast<const T*>(reinterpret_cast<void**>(pVx)[i]);
    if (x == nullptr) continue;

    // Convert the linear index 'i' to multi-dimensional coordinates using cached shape
    INDEX2COORDS(i, shared_zRank, shared_zShape, zCoords);

    // Convert the multi-dimensional coordinates back to a linear index using cached stride
    COORDS2INDEX(shared_zRank, shared_zStride, zCoords, zOffset);

    // Assign the scalar value to the output tensor at the computed offset
    z[zOffset] = *x;
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void stackScalarsCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                             const cudaStream_t* stream, void* pVx, void* vz,
                                             const LongType* zShapeInfo) {
  stackScalarsCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(pVx, vz, zShapeInfo);
  DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream), "stackScalarsCuda failed");
}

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

  // Eager non-capturing fast path for small scalar stacks (e.g. [batch, seqLen, heads, headDim]
  // shape-control vectors from size_at + constants). Packs values on the host and mirrors them
  // asynchronously to device without PointersManager allocations, stackScalarsCuda launch, or
  // leaving output device-only (which would otherwise force VALUE_SHAPE_PRODUCER_SYNC + D2H in
  // downstream reshape/strided_slice). Returns false immediately during CUDA graph capture.
  if (context != nullptr && numOfSubArrs > 0 && numOfSubArrs <= 16 && !output.isEmpty() && !output.isView() &&
      output.offset() == 0 && output.lengthOf() == numOfSubArrs &&
      (numOfSubArrs == 1 || (output.ews() == 1 && output.ordering() == 'c'))) {
    bool allHostScalarSameType = true;
    for (int i = 0; i < numOfSubArrs; ++i) {
      NDArray* arr = inArrs[i];
      if (arr == nullptr || arr->isEmpty() || arr->lengthOf() != 1 || arr->dataType() != outputType) {
        allHostScalarSameType = false;
        break;
      }
      auto* db = arr->dataBuffer();
      if (db == nullptr || db->isClosed() || !db->isPrimaryActual() || db->primary() == nullptr) {
        allHostScalarSameType = false;
        break;
      }
    }
    if (allHostScalarSameType) {
      T hostVals[16];
      for (int i = 0; i < numOfSubArrs; ++i) {
        auto* db = storageIn[i]->dataBuffer();
        db->waitPrimaryPending();
        hostVals[i] = static_cast<const T*>(db->primary())[storageIn[i]->offset()];
      }
      if (::sd::cudaWriteSmallHostMirrorAsync(output.dataBuffer(), hostVals,
                                              static_cast<size_t>(numOfSubArrs) * sizeof(T),
                                              context->getCudaStream())) {
        return;
      }
    }
  }

  // The storage views share the originals' DataBuffers, so preparing the originals prepares them too.
  NDArray::prepareSpecialUse({&output}, inArrs);

  // Check if ALL inputs are effectively single-element tensors (scalar or [1])
  // This handles the case where some inputs are scalar and others are [1]
  bool allSingleElement = true;
  for (int i = 0; i < numOfSubArrs && allSingleElement; ++i) {
    if (!inArrs[i]->isEmpty() && inArrs[i]->lengthOf() != 1) {
      allSingleElement = false;
    }
  }

  if (allSingleElement && !inArrs[0]->isEmpty()) {
    // stackScalarsCuda copies every storage input as T; an empty input or a converting one gets a null entry, which
    // the kernel skips.
    std::vector<void *> hInBuffers(numOfSubArrs, nullptr);

    for (int i = 0; i < numOfSubArrs; ++i) {
      if (!inArrs[i]->isEmpty() && inArrs[i]->dataType() == outputType) hInBuffers[i] = storageIn[i]->specialBuffer();
    }

    PointersManager manager(context, "helpers::stack cuda");

    void* dInBuffers = manager.replicatePointer(hInBuffers.data(), hInBuffers.size() * sizeof(void*));

    dim3 stackDims2 = stackDims(output.lengthOf());
    stackScalarsCudaLauncher<T>(stackDims2.x, stackDims2.y, stackDims2.z, context->getCudaStream(), dInBuffers,
                                storageOut.specialBuffer(), storageOut.specialShapeInfo());
    // The replicated pointer table is freed stream-ordered by the manager at scope exit.

    // A converting input: an Assign of its one element into element i of the output (at the output's own strides),
    // through a length-1 shape of the output dtype (its own shape, retyped).
    const int zRank = output.rankOf();
    const LongType* zShape = shape::shapeOf(output.shapeInfo());
    const LongType* zStride = shape::stride(output.shapeInfo());
    LongType zCoords[SD_MAX_RANK];
    LongType zOffset;
    for (int i = 0; i < numOfSubArrs; ++i) {
      if (inArrs[i]->isEmpty() || inArrs[i]->dataType() == outputType) continue;
      INDEX2COORDS(i, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      auto element = ConstantShapeHelper::getInstance().bufferForShapeInfo(
          ConstantShapeHelper::getInstance().castToDataType(inArrs[i]->shapeInfo(), outputType));
      NativeOpExecutioner::execTransformAny(context, transform::Assign, nullptr, inArrs[i]->shapeInfo(),
                                            inArrs[i]->specialBuffer(), inArrs[i]->specialShapeInfo(), nullptr,
                                            element->primary(), storageOut.specialBufferWithOffset(zOffset),
                                            element->special(), nullptr, false);
    }
  } else if (!inArrs[0]->isEmpty()) {
    std::vector<LongType> dims = {dim};
    auto dimsToExclude = ShapeUtils::evalDimsToExclude(output.rankOf(), 1, dims.data());
    auto zTadPack = ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), dimsToExclude);
    auto storageTadPack = &storageOut == &output
                              ? zTadPack
                              : ConstantTadHelper::getInstance().tadForDimensions(storageOut.shapeInfo(), dimsToExclude);
    delete dimsToExclude;

    // A storage input is an Assign over the storage TAD (bit-exact over FP8's UINT8 views); a converting input is an
    // Assign from its own shapeInfo into the output-dtype TAD. Both TADs have the same offsets.
    for (LongType i = 0; i < numOfSubArrs; ++i) {
      void* zBuff = storageOut.specialBufferWithOffset(zTadPack->primaryOffsets()[i]);
      const bool converts = inArrs[i]->dataType() != outputType;
      NDArray* source = converts ? inArrs[i] : storageIn[i];
      auto target = converts ? zTadPack : storageTadPack;

      NativeOpExecutioner::execTransformAny(context, transform::Assign, nullptr, source->shapeInfo(),
                                            source->specialBuffer(), source->specialShapeInfo(), nullptr,
                                            target->primaryShapeInfo(), zBuff, target->specialShapeInfo(),
                                            nullptr,
                                            false);
    }
  }

  NDArray::registerSpecialUse({&output}, inArrs);
}

////////////////////////////////////////////////////////////////////////
void stack(LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int dim) {
  // String storage is host-encoded on every chip (no device string kernels): string_stack.h.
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
SD_KERNEL static void unstackScalarsCuda(const void* vx, const LongType* xShapeInfo, void* pVz) {
  const T* x = reinterpret_cast<const T*>(vx);

  // Shared memory for caching shape information
  __shared__ LongType shared_xRank;
  __shared__ const LongType* shared_xShape;
  __shared__ const LongType* shared_xStride;

  __shared__ LongType xLen;
  __shared__ LongType totalThreads;

  // Initialize shared memory with shape information and other parameters
  if (threadIdx.x == 0) {
    // Cache the rank of the input tensor
    shared_xRank = shape::rank(xShapeInfo);

    // Cache the shape and stride pointers
    shared_xShape = shape::shapeOf(xShapeInfo);
    shared_xStride = shape::stride(xShapeInfo);

    // Cache the total length of the input tensor
    xLen = shape::length(xShapeInfo);

    // Calculate the total number of threads across all blocks
    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
  }
  __syncthreads(); // Ensure all threads have access to the cached values

  // Calculate the global thread ID
  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  // Temporary variables for coordinates and offset
  LongType xCoords[SD_MAX_RANK];
  LongType xOffset;

  // Iterate over the elements assigned to this thread
  for (LongType i = tid; i < xLen; i += totalThreads) {
    // Retrieve the pointer to the output location
    T* z = reinterpret_cast<T*>(reinterpret_cast<void**>(pVz)[i]);

    // Convert the linear index to multi-dimensional coordinates using cached shape
    INDEX2COORDS(i, shared_xRank, shared_xShape, xCoords);

    // Convert the multi-dimensional coordinates back to a linear index using cached stride
    COORDS2INDEX(shared_xRank, shared_xStride, xCoords, xOffset);

    // Assign the value from the input tensor to the output location
    *z = x[xOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void unstackScalarsCudaLauncher(const int blocksPerGrid, const int threadsPerBlock,
                                               const int sharedMem, const cudaStream_t* stream, const void* vx,
                                               const LongType* xShapeInfo, void* pVz) {
  unstackScalarsCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, pVz);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "unstackScalarsCudaLauncher failed");

}

///////////////////////////////////////////////////////////////////
template <typename T>
static void unstack_(LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs,
                     const int dim) {
  const int numOfSubArrs = outArrs.size();

  // Registry key "unstack_scalars" (rank-0 outputs only): GRID = cap on the blocks (the kernel grid-strides), BLOCK = threads
  // per block, SHARED = dynamic shared bytes. Validated before the bracket below opens.
  dim3 scalarDims(0, 0, 0);
  if (outArrs[0]->rankOf() == 0) scalarDims = getGridStrideLaunchDims("unstack_scalars", input.lengthOf());

  // Upload the input if its host copy is newer and allocate the outputs' device buffers.
  NDArray::prepareSpecialUse(outArrs, {&input});

  if (outArrs[0]->rankOf() == 0) {
    std::vector<void*> hOutBuffers(numOfSubArrs);

    for (int i = 0; i < numOfSubArrs; ++i) hOutBuffers[i] = outArrs[i]->specialBuffer();

    PointersManager manager(context, "helpers::unstack cuda");

    void* dOutBuffers = manager.replicatePointer(hOutBuffers.data(), hOutBuffers.size() * sizeof(void*));

    const int threadsPerBlock = static_cast<int>(scalarDims.y);
    const int blocksPerGrid = static_cast<int>(scalarDims.x);

    unstackScalarsCudaLauncher<T>(blocksPerGrid, threadsPerBlock, static_cast<int>(scalarDims.z), context->getCudaStream(),
                                  input.specialBuffer(), input.specialShapeInfo(), dOutBuffers);
    // The replicated pointer table is freed stream-ordered by the manager at scope exit.
  } else {
    std::vector<LongType> dims = {dim};
    auto dimsToExclude = ShapeUtils::evalDimsToExclude(input.rankOf(), 1, dims.data());
    auto xTadPack = ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), dimsToExclude);
    delete dimsToExclude;
    auto xTadShapeInfo = xTadPack->primaryShapeInfo();

    for (LongType i = 0; i < numOfSubArrs; ++i) {
      auto xBuff = input.specialBufferWithOffset(xTadPack->primaryOffsets()[i]);

      NativeOpExecutioner::execTransformAny(input.getContext(), transform::Assign, nullptr, xTadShapeInfo, xBuff,
                                            xTadPack->specialShapeInfo(), nullptr, outArrs[i]->shapeInfo(),
                                            outArrs[i]->specialBuffer(), outArrs[i]->specialShapeInfo(), nullptr,
                                            false);
    }
  }

  NDArray::registerSpecialUse(outArrs, {&input});
}

////////////////////////////////////////////////////////////////////////
void unstack(LaunchContext* context, NDArray& input, const std::vector<NDArray*>& outArrs, const int dim) {
  // String storage is host-encoded on every chip (no device string kernels): string_stack.h.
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
                      (LaunchContext * context, NDArray& input, const std::vector<NDArray*>& outArrs,
                          const int dim),
                      SD_COMMON_TYPES);



}  // namespace helpers
}  // namespace ops
}  // namespace sd
