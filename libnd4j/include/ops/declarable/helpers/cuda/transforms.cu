/*
*  ******************************************************************************
*  *
*  *
*  * This program and the accompanying materials are made available under the
*  * terms of the Apache License, Version 2.0 which is available at
*  * https://www.apache.org/licenses/LICENSE-2.0.
*  *
*  * See the NOTICE file distributed with this work for additional
*  * information regarding copyright ownership.
*  * Unless required by applicable law or agreed to in writing, software
*  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
*  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
*  * License for the specific language governing permissions and limitations
*  * under the License.
*  *
*  * SPDX-License-Identifier: Apache-2.0
*  *****************************************************************************
*/

//
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>

#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/helpers/transforms.h>
#include <ops/op_types.h>

#include <numeric>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void invertPermutationCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                           const LongType* zShapeInfo) {
 const T* x = reinterpret_cast<const T*>(vx);
 T* z = reinterpret_cast<T*>(vz);

 __shared__ LongType len, totalThreads;

 if (threadIdx.x == 0) {
   len = shape::length(xShapeInfo);
   totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
 }

 __syncthreads();

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 LongType xCoords[SD_MAX_RANK];
 LongType zCoords[SD_MAX_RANK];
 LongType xOffset;
 LongType zOffset;

 for (LongType i = tid; i < len; i += totalThreads) {
   INDEX2COORDS(i, shape::rank(xShapeInfo), shape::shapeOf(xShapeInfo), xCoords);
   COORDS2INDEX(shape::rank(xShapeInfo), shape::stride(xShapeInfo), xCoords, xOffset);
   const LongType index = x[xOffset];
   INDEX2COORDS(index, shape::rank(zShapeInfo), shape::shapeOf(zShapeInfo), zCoords);
   COORDS2INDEX(shape::rank(zShapeInfo), shape::stride(zShapeInfo), zCoords, zOffset);
   z[zOffset] = i;
 }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void invertPermutationCudaLauncher(const int blocksPerGrid, const int threadsPerBlock,
                                                 const int sharedMemory, const cudaStream_t* stream, const void* vx,
                                                 const LongType* xShapeInfo, void* vz,
                                                 const LongType* zShapeInfo) {
 invertPermutationCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMemory, *stream>>>(vx, xShapeInfo, vz, zShapeInfo);
 sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "invertPermutationCuda failed");

}

////////////////////////////////////////////////////////////////////////
void invertPermutation(LaunchContext* context, NDArray& input, NDArray& output) {
 dim3 invertPermuteDims = invertPermutationDims(input.lengthOf());

 NDArray::prepareSpecialUse({&output}, {&input});
 BUILD_SINGLE_SELECTOR(input.dataType(), invertPermutationCudaLauncher,
                       (invertPermuteDims.x, invertPermuteDims.y, invertPermuteDims.z,context->getCudaStream(), input.specialBuffer(),
                        input.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo()),
                       SD_COMMON_TYPES);
 NDArray::registerSpecialUse({&output}, {&input});
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
SD_KERNEL static void traceCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                const LongType* zShapeInfo, const LongType diagLen) {
 // x and z are read and written in their own types: the op takes any float output, as CPU's output.p(i, double) does.
 const auto x = reinterpret_cast<const X*>(vx);
 auto z = reinterpret_cast<Z*>(vz);

 // The diagonal is accumulated in double, the accumulator CPU's NDArray::getTrace sums in; Z is written once, at the store.
 __shared__ double sharedMem[SD_CUDA_BLOCK_SIZE];

 // Shared variables for ranks, shapes, and strides
 __shared__ sd::LongType xRank, zRank;
 __shared__ const sd::LongType* xShapePtr;
 __shared__ const sd::LongType* xStridePtr;
 __shared__ const sd::LongType* zShapePtr;
 __shared__ const sd::LongType* zStridePtr;
 __shared__ LongType xLen, zLen;

 // Cache all shape-related values in thread 0
 if (threadIdx.x == 0) {
   xRank = shape::rank(xShapeInfo);
   zRank = shape::rank(zShapeInfo);
   xShapePtr = shape::shapeOf(xShapeInfo);
   xStridePtr = shape::stride(xShapeInfo);
   zShapePtr = shape::shapeOf(zShapeInfo);
   zStridePtr = shape::stride(zShapeInfo);
   xLen = shape::length(xShapeInfo);
   zLen = shape::length(zShapeInfo);  // corresponds to number of matrices
 }
 __syncthreads();

 LongType coords[SD_MAX_RANK];

 // One block per each element of z, that is per each matrix
 for (LongType m = blockIdx.x; m < zLen; m += gridDim.x) {
   INDEX2COORDS(m, zRank, zShapePtr, coords);
   LongType zOffset;
   COORDS2INDEX(zRank, zStridePtr, coords, zOffset);

   sharedMem[threadIdx.x] = 0.0;

   for (LongType i = threadIdx.x; i < diagLen; i += blockDim.x) {
     coords[zRank] = coords[zRank + 1] = i;
     LongType xOffset;
     COORDS2INDEX(xRank, xStridePtr, coords, xOffset);
     sharedMem[threadIdx.x] += static_cast<double>(x[xOffset]);
   }

   __syncthreads();

   // Aggregate sum
   for (LongType n = blockDim.x; n > 1;) {
     // the upper half folds onto the lower (rounded up): any block size sums every partial
     const LongType half = (n + 1) / 2;
     if (threadIdx.x + half < n) sharedMem[threadIdx.x] += sharedMem[threadIdx.x + half];
     __syncthreads();
     n = half;
   }

   if (threadIdx.x == 0) {
     z[zOffset] = static_cast<Z>(*sharedMem);
   }
   __syncthreads();
 }
}
///////////////////////////////////////////////////////////////////
template <typename T>
static void traceSameTypeCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                      const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo, void* vz,
                                      const LongType* zShapeInfo, const LongType diagLen) {
 traceCuda<T, T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, diagLen);
 sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "traceCuda failed");
}

template <typename Z>
static void traceFromDoubleCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                        const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                        void* vz, const LongType* zShapeInfo, const LongType diagLen) {
 traceCuda<double, Z><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, diagLen);
 sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "traceCuda failed");
}

///////////////////////////////////////////////////////////////////
void trace(LaunchContext* context, NDArray& input, NDArray& output) {
 const LongType diagLen = input.sizeAt(-1) < input.sizeAt(-2) ? input.sizeAt(-1) : input.sizeAt(-2);

 dim3 traceDims2 = traceDims(output.lengthOf());
 // the kernel sums a matrix's diagonal in a static array of SD_CUDA_BLOCK_SIZE partials
 if (traceDims2.y > SD_CUDA_BLOCK_SIZE) traceDims2.y = SD_CUDA_BLOCK_SIZE;

 // traceCuda already widens every element to double; keep zero-copy same-dtype (13) and
 // pre-cast mixed-dtype inputs to DOUBLE (13) instead of 169 double-template instantiations.
 if (input.dataType() == output.dataType()) {
   NDArray::prepareSpecialUse({&output}, {&input});
   BUILD_SINGLE_SELECTOR(output.dataType(), traceSameTypeCudaLauncher,
                         (traceDims2.x, traceDims2.y, traceDims2.z, context->getCudaStream(), input.specialBuffer(),
                          input.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), diagLen),
                         SD_COMMON_TYPES);
   NDArray::registerSpecialUse({&output}, {&input});
 } else {
   std::unique_ptr<NDArray> casted;
   NDArray* src = &input;
   if (input.dataType() != DataType::DOUBLE) {
     casted.reset(input.cast(DataType::DOUBLE));
     src = casted.get();
   }
   NDArray::prepareSpecialUse({&output}, {src});
   BUILD_SINGLE_SELECTOR(output.dataType(), traceFromDoubleCudaLauncher,
                         (traceDims2.x, traceDims2.y, traceDims2.z, context->getCudaStream(), src->specialBuffer(),
                          src->specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), diagLen),
                         SD_COMMON_TYPES);
   NDArray::registerSpecialUse({&output}, {src});
 }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void triuBPCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                 const LongType* zShapeInfo, const LongType diag, const bool xIsScalar) {
 const auto x = reinterpret_cast<const T*>(vx);  // gradO (or gradI already holding it)
 auto z = reinterpret_cast<T*>(vz);              // gradI

 __shared__ int rank, areSameOffsets;
 __shared__ LongType len, totalThreads;  // xLen = zLen unless x is a scalar

 // Cache shape information
 __shared__ const sd::LongType* xShapePtr;
 __shared__ const sd::LongType* zShapePtr;
 __shared__ const sd::LongType* xStridePtr;
 __shared__ const sd::LongType* zStridePtr;
 __shared__ int xRank, zRank;

 if (threadIdx.x == 0) {
   areSameOffsets = !xIsScalar && shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo);
   rank = shape::rank(zShapeInfo);
   len = shape::length(zShapeInfo);
   totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

   // Cache shape information
   xRank = shape::rank(xShapeInfo);
   zRank = shape::rank(zShapeInfo);
   xShapePtr = shape::shapeOf(xShapeInfo);
   zShapePtr = shape::shapeOf(zShapeInfo);
   xStridePtr = shape::stride(xShapeInfo);
   zStridePtr = shape::stride(zShapeInfo);
 }
 __syncthreads();

 LongType coords[SD_MAX_RANK];
 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 for (LongType i = tid; i < len; i += totalThreads) {
   INDEX2COORDS(i, zRank, zShapePtr, coords);

   sd::LongType zOffset;
   COORDS2INDEX(zRank, zStridePtr, coords, zOffset);

   // Match NDArray::fillAsTriangular: a vector is one row, not coords[-1].
   const LongType row = rank >= 2 ? coords[rank - 2] : 0;
   const LongType col = rank >= 1 ? coords[rank - 1] : 0;
   if (row + diag > col)
     z[zOffset] = 0;
   else {
     if (xIsScalar) {
       // Scalar gradO broadcast over gradI, read from device memory by the kernel.
       z[zOffset] = x[0];
     } else if (areSameOffsets) {
       z[zOffset] = x[zOffset];
     } else {
       sd::LongType xOffset;
       COORDS2INDEX(xRank, xStridePtr, coords, xOffset);
       z[zOffset] = x[xOffset];
     }
   }
 }
}
///////////////////////////////////////////////////////////////////
template <typename T>
static void triuBPCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                              const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo, void* vz,
                              const LongType* zShapeInfo, const LongType diag, const bool xIsScalar) {
 triuBPCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, diag,
                                                                        xIsScalar);
 sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "triuBP failed");

}

///////////////////////////////////////////////////////////////////
void triuBP(LaunchContext* context, NDArray& input, NDArray& gradO, NDArray& gradI,
           const LongType diagonal) {
 // A scalar gradO is broadcast by the kernel itself, which reads it from device memory on the
 // launch stream: no host readback of a value a preceding kernel may still be producing (and none
 // to bake into a captured graph). A dtype mismatch is resolved by a device-side cast first.
 const bool scalarGradO = gradO.isScalar();
 NDArray* castGradO = nullptr;
 if (scalarGradO) {
   if (gradO.dataType() != gradI.dataType()) castGradO = gradO.cast(gradI.dataType());
 } else {
   gradI.assign(&gradO);
 }
 NDArray* source = scalarGradO ? (castGradO != nullptr ? castGradO : &gradO) : &gradI;

 dim3 triuDims2 = triuDims(gradI.lengthOf(),gradI.rankOf());

 NDArray* readArray = scalarGradO ? source : &gradO;
 NDArray::prepareSpecialUse({&gradI}, {readArray});
 BUILD_SINGLE_SELECTOR(gradI.dataType(), triuBPCudaLauncher,
                       (triuDims2.y, triuDims2.x, triuDims2.z, context->getCudaStream(), source->specialBuffer(),
                        source->specialShapeInfo(), gradI.specialBuffer(), gradI.specialShapeInfo(), diagonal,
                        scalarGradO),
                       SD_COMMON_TYPES);
 NDArray::registerSpecialUse({&gradI}, {readArray});
 // The cast temp's free is stream-ordered after the kernel use registered above.
 delete castGradO;
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void tileBPCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                 const LongType* zShapeInfo,
                                 LongType* globMem) {
 using AccT = typename simdOps::AggregateType<T>::type;
 const auto x = reinterpret_cast<const T*>(vx);  // gradO
 auto z = reinterpret_cast<T*>(vz);              // gradI

 __shared__ int xRank, zRank;
 __shared__ LongType numOfXOffsets, zLen, totalThreads;

 // Cache shape information
 __shared__ const sd::LongType* zShapePtr;
 __shared__ const sd::LongType* zStridePtr;

 if (threadIdx.x == 0) {
   xRank = shape::rank(zShapeInfo);
   zRank = shape::rank(zShapeInfo);
   zLen = shape::length(zShapeInfo);
   numOfXOffsets = shape::length(xShapeInfo) / zLen;
   totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;

   // Cache shape information
   zShapePtr = shape::shapeOf(zShapeInfo);
   zStridePtr = shape::stride(zShapeInfo);
 }
 __syncthreads();

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 LongType memBuff[SD_MAX_RANK * 2];
 auto xOffsets = globMem + tid * numOfXOffsets;

 for (LongType i = tid; i < zLen; i += totalThreads) {
   LongType zCoords[SD_MAX_RANK];
   LongType zOffset;

   INDEX2COORDS(i, zRank, zShapePtr, zCoords);
   COORDS2INDEX(zRank, zStridePtr, zCoords, zOffset);

   shape::outerArrayOffsets(xOffsets, i, xShapeInfo, zShapeInfo, memBuff, nullptr);

   // the sum of the entries of gradO this entry was tiled into, in the aggregation type
   AccT sum = static_cast<AccT>(x[xOffsets[0]]);     // first offset
   for (LongType j = 1; j < numOfXOffsets; ++j)      // rest offsets
     sum += static_cast<AccT>(x[xOffsets[j]]);
   z[zOffset] = static_cast<T>(sum);
 }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void tileBPCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                              const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo, void* vz,
                              const LongType* zShapeInfo, LongType* globMem) {
 tileBPCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, globMem);
 sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "tileBPCudaLauncher failed");

}

//////////////////////////////////////////////////////////////////////////
void tileBP(LaunchContext* context, NDArray gradO /*input*/, NDArray& gradI /*output*/,
           const std::vector<LongType> reps) {
 auto grad0ShapePtr = gradO.getShapeAsVector();
 std::vector<LongType> grad0Shape(*grad0ShapePtr);
 delete grad0ShapePtr;
 NDArray memBuff(
     'c', grad0Shape, INT64,
     context);  // empty auxiliary array for storing device memory which will be used in kernel calculations

 dim3 tileDims2 = tileDims(gradI.lengthOf(),gradI.rankOf());

 NDArray::prepareSpecialUse({&gradI}, {&gradO, &memBuff});
 BUILD_SINGLE_SELECTOR(gradI.dataType(), tileBPCudaLauncher,
                       (tileDims2.y, tileDims2.x, tileDims2.z, context->getCudaStream(), gradO.specialBuffer(),
                        gradO.specialShapeInfo(), gradI.specialBuffer(), gradI.specialShapeInfo(),
                        reinterpret_cast<sd::LongType*>(memBuff.specialBuffer())),
                       SD_FLOAT_TYPES);
 NDArray::registerSpecialUse({&gradI}, {&gradO, &memBuff});
}

//////////////////////////////////////////////////////////////////////////
void eye(LaunchContext* context, NDArray& output) { output.setIdentity(); }

}  // namespace helpers
}  // namespace ops
}  // namespace sd
