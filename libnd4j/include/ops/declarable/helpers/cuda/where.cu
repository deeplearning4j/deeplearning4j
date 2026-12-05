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
// CUDA implementation of Where op
// @author Adam Gibson
//

#include <array/NDArrayFactory.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/where.h>
#include <ops/declarable/helpers/prefix.h>
#include <system/op_boilerplate.h>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_where_np) || NOT_EXCLUDED(OP_select)

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// Kernel to count non-zero elements in condition array
template <typename T>
SD_KERNEL static void countTrueElementsKernel(const void* vx, const LongType* xShapeInfo,
                                               LongType* count) {
    const auto x = reinterpret_cast<const T*>(vx);

    __shared__ LongType xLen;
    __shared__ LongType xRank;
    __shared__ const LongType* xShape;
    __shared__ const LongType* xStride;
    __shared__ LongType localCount;

    if (threadIdx.x == 0) {
        xLen = shape::length(xShapeInfo);
        xRank = shape::rank(xShapeInfo);
        xShape = shape::shapeOf(xShapeInfo);
        xStride = shape::stride(xShapeInfo);
        localCount = 0;
    }
    __syncthreads();

    // Each thread counts its portion
    LongType threadCount = 0;

    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < xLen;
         i += static_cast<LongType>(blockDim.x) * gridDim.x) {
        LongType coords[SD_MAX_RANK];
        LongType xOffset;

        INDEX2COORDS(i, xRank, xShape, coords);
        COORDS2INDEX(xRank, xStride, coords, xOffset);

        // Check if value is non-zero (true)
        if (x[xOffset] != static_cast<T>(0)) {
            threadCount++;
        }
    }

    // Reduce within block using atomics
    if (threadCount > 0) {
        sd::math::atomics::sd_atomicAdd(&localCount, threadCount);
    }
    __syncthreads();

    // First thread adds block count to global count
    if (threadIdx.x == 0 && localCount > 0) {
        sd::math::atomics::sd_atomicAdd(count, localCount);
    }
}

//////////////////////////////////////////////////////////////////////////
// Kernel to compute boolean flags: flags[i] = 1 if condition[i] != 0, else 0
template <typename T>
SD_KERNEL static void computeFlagsKernel(const void* vx, const LongType* xShapeInfo,
                                          LongType* flags) {
    const auto x = reinterpret_cast<const T*>(vx);

    __shared__ LongType xLen;
    __shared__ LongType xRank;
    __shared__ const LongType* xShape;
    __shared__ const LongType* xStride;

    if (threadIdx.x == 0) {
        xLen = shape::length(xShapeInfo);
        xRank = shape::rank(xShapeInfo);
        xShape = shape::shapeOf(xShapeInfo);
        xStride = shape::stride(xShapeInfo);
    }
    __syncthreads();

    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < xLen;
         i += static_cast<LongType>(blockDim.x) * gridDim.x) {
        LongType coords[SD_MAX_RANK];
        LongType xOffset;

        INDEX2COORDS(i, xRank, xShape, coords);
        COORDS2INDEX(xRank, xStride, coords, xOffset);

        flags[i] = (x[xOffset] != static_cast<T>(0)) ? 1 : 0;
    }
}

//////////////////////////////////////////////////////////////////////////
// Kernel to write coordinates using pre-computed positions from prefix sum.
// positions[i] gives the output row index for element i (if it's a true element).
template <typename T, typename Z>
SD_KERNEL static void writeOrderedCoordinatesKernel(const void* vx, const LongType* xShapeInfo,
                                                     void* vz, const LongType* zShapeInfo,
                                                     const LongType* positions,
                                                     const LongType* flags, int axis) {
    const auto x = reinterpret_cast<const T*>(vx);
    auto z = reinterpret_cast<Z*>(vz);

    __shared__ LongType xLen;
    __shared__ LongType xRank;
    __shared__ LongType zRank;
    __shared__ LongType zNumRows;
    __shared__ const LongType* xShape;
    __shared__ const LongType* xStride;
    __shared__ const LongType* zShape;
    __shared__ const LongType* zStride;

    if (threadIdx.x == 0) {
        xLen = shape::length(xShapeInfo);
        xRank = shape::rank(xShapeInfo);
        zRank = shape::rank(zShapeInfo);
        xShape = shape::shapeOf(xShapeInfo);
        xStride = shape::stride(xShapeInfo);
        zShape = shape::shapeOf(zShapeInfo);
        zStride = shape::stride(zShapeInfo);
        zNumRows = shape::length(zShapeInfo) / (axis < 0 ? xRank : 1);
    }
    __syncthreads();

    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < xLen;
         i += static_cast<LongType>(blockDim.x) * gridDim.x) {
        // Only process true elements
        if (flags[i] == 0) continue;

        LongType rowIdx = positions[i];
        if (rowIdx >= zNumRows) continue;

        LongType coords[SD_MAX_RANK];
        INDEX2COORDS(i, xRank, xShape, coords);

        if (axis >= 0) {
            z[rowIdx * zStride[0]] = static_cast<Z>(coords[axis]);
            continue;
        }
        // Write coordinates to output row
        for (LongType d = 0; d < xRank; d++) {
            LongType zCoords[2] = {rowIdx, d};
            LongType zOffset;
            COORDS2INDEX(zRank, zStride, zCoords, zOffset);
            z[zOffset] = static_cast<Z>(coords[d]);
        }
    }
}

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
//////////////////////////////////////////////////////////////////////////
// Kernel for 3-input where: condition ? x : y (element-wise)
template <typename T, typename X>
SD_KERNEL static void whereElementWiseKernel(const void* vcond, const LongType* condShapeInfo,
                                              const void* vx, const LongType* xShapeInfo,
                                              const void* vy, const LongType* yShapeInfo,
                                              void* vz, const LongType* zShapeInfo, bool selectSlices) {
    const auto cond = reinterpret_cast<const T*>(vcond);
    const auto x = reinterpret_cast<const X*>(vx);
    const auto y = reinterpret_cast<const X*>(vy);
    auto z = reinterpret_cast<X*>(vz);

    __shared__ LongType zLen;
    __shared__ LongType condRank, xRank, yRank, zRank;
    __shared__ const LongType* condShape;
    __shared__ const LongType* condStride;
    __shared__ const LongType* xShape;
    __shared__ const LongType* xStride;
    __shared__ const LongType* yShape;
    __shared__ const LongType* yStride;
    __shared__ const LongType* zShape;
    __shared__ const LongType* zStride;
    __shared__ bool sameShapes;

    if (threadIdx.x == 0) {
        zLen = shape::length(zShapeInfo);
        condRank = shape::rank(condShapeInfo);
        xRank = shape::rank(xShapeInfo);
        yRank = shape::rank(yShapeInfo);
        zRank = shape::rank(zShapeInfo);

        condShape = shape::shapeOf(condShapeInfo);
        condStride = shape::stride(condShapeInfo);
        xShape = shape::shapeOf(xShapeInfo);
        xStride = shape::stride(xShapeInfo);
        yShape = shape::shapeOf(yShapeInfo);
        yStride = shape::stride(yShapeInfo);
        zShape = shape::shapeOf(zShapeInfo);
        zStride = shape::stride(zShapeInfo);

        // Check if all shapes are the same for fast path
        sameShapes = shape::equalsSoft(condShapeInfo, xShapeInfo) &&
                     shape::equalsSoft(xShapeInfo, yShapeInfo) &&
                     shape::equalsSoft(xShapeInfo, zShapeInfo);
    }
    __syncthreads();

    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < zLen; i += static_cast<LongType>(blockDim.x) * gridDim.x) {
        LongType zCoords[SD_MAX_RANK];
        LongType zOffset, condOffset, xOffset, yOffset;

        INDEX2COORDS(i, zRank, zShape, zCoords);
        COORDS2INDEX(zRank, zStride, zCoords, zOffset);

        if (selectSlices) {
            // select permits any condition shape holding one flag per dim-0
            // slice. Decode its logical C index through its own strides.
            LongType condCoords[SD_MAX_RANK];
            const LongType slice = zRank == 0 ? 0 : zCoords[0];
            INDEX2COORDS(slice, condRank, condShape, condCoords);
            COORDS2INDEX(condRank, condStride, condCoords, condOffset);
            COORDS2INDEX(xRank, xStride, zCoords, xOffset);
            COORDS2INDEX(yRank, yStride, zCoords, yOffset);
        } else if (sameShapes) {
            // Fast path: all arrays have same shape
            COORDS2INDEX(condRank, condStride, zCoords, condOffset);
            COORDS2INDEX(xRank, xStride, zCoords, xOffset);
            COORDS2INDEX(yRank, yStride, zCoords, yOffset);
        } else {
            // Slow path: handle broadcasting
            LongType condCoords[SD_MAX_RANK];
            LongType xCoords[SD_MAX_RANK];
            LongType yCoords[SD_MAX_RANK];

            // Map z coordinates to each input with broadcasting
            for (LongType d = 0; d < zRank; d++) {
                LongType condDim = d - (zRank - condRank);
                LongType xDim = d - (zRank - xRank);
                LongType yDim = d - (zRank - yRank);

                if (condDim >= 0 && condDim < condRank) {
                    condCoords[condDim] = (condShape[condDim] == 1) ? 0 : zCoords[d];
                }
                if (xDim >= 0 && xDim < xRank) {
                    xCoords[xDim] = (xShape[xDim] == 1) ? 0 : zCoords[d];
                }
                if (yDim >= 0 && yDim < yRank) {
                    yCoords[yDim] = (yShape[yDim] == 1) ? 0 : zCoords[d];
                }
            }

            COORDS2INDEX(condRank, condStride, condCoords, condOffset);
            COORDS2INDEX(xRank, xStride, xCoords, xOffset);
            COORDS2INDEX(yRank, yStride, yCoords, yOffset);
        }

        // Select x or y based on condition
        z[zOffset] = (cond[condOffset] != static_cast<T>(0)) ? x[xOffset] : y[yOffset];
    }
}

//////////////////////////////////////////////////////////////////////////
// Kernel for TAD-based where (condition is 1D, selecting entire TADs)
template <typename T, typename X>
SD_KERNEL static void whereTadKernel(const void* vcond, const LongType* condShapeInfo,
                                      const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                      const void* vy, const LongType* yTadShapeInfo, const LongType* yTadOffsets,
                                      void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
                                      LongType numTads, LongType tadLen) {
    const auto cond = reinterpret_cast<const T*>(vcond);
    const auto x = reinterpret_cast<const X*>(vx);
    const auto y = reinterpret_cast<const X*>(vy);
    auto z = reinterpret_cast<X*>(vz);

    __shared__ LongType condRank;
    __shared__ const LongType* condStride;
    __shared__ LongType xTadRank, zTadRank;
    __shared__ const LongType* xTadShape;
    __shared__ const LongType* xTadStride;
    __shared__ const LongType* zTadShape;
    __shared__ const LongType* zTadStride;

    if (threadIdx.x == 0) {
        condRank = shape::rank(condShapeInfo);
        condStride = shape::stride(condShapeInfo);
        xTadRank = shape::rank(xTadShapeInfo);
        xTadShape = shape::shapeOf(xTadShapeInfo);
        xTadStride = shape::stride(xTadShapeInfo);
        zTadRank = shape::rank(zTadShapeInfo);
        zTadShape = shape::shapeOf(zTadShapeInfo);
        zTadStride = shape::stride(zTadShapeInfo);
    }
    __syncthreads();

    for (LongType tadIdx = blockIdx.x; tadIdx < numTads; tadIdx += gridDim.x) {
        // Get condition value for this TAD
        LongType condOffset = tadIdx * condStride[0];
        bool useTadX = (cond[condOffset] != static_cast<T>(0));

        const X* srcTad = useTadX ? (x + xTadOffsets[tadIdx]) : (y + yTadOffsets[tadIdx]);
        X* dstTad = z + zTadOffsets[tadIdx];

        // Copy TAD elements
        for (LongType e = threadIdx.x; e < tadLen; e += blockDim.x) {
            LongType coords[SD_MAX_RANK];
            LongType srcOffset, dstOffset;

            INDEX2COORDS(e, xTadRank, xTadShape, coords);
            COORDS2INDEX(xTadRank, xTadStride, coords, srcOffset);
            COORDS2INDEX(zTadRank, zTadStride, coords, dstOffset);

            dstTad[dstOffset] = srcTad[srcOffset];
        }
    }
}

#endif  // OP_Where

//////////////////////////////////////////////////////////////////////////
// Host launcher for counting true elements
template <typename T>
static void countTrueElementsLauncher(const cudaStream_t* stream, const void* vx,
                                       const LongType* xShapeInfo, LongType* count,
                                       LongType length) {
    dim3 whereDims = getLaunchDims("where");
    countTrueElementsKernel<T><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        vx, xShapeInfo, count);
    DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream), "countTrueElementsKernel failed");
}

//////////////////////////////////////////////////////////////////////////
// Host launcher for computing flags
template <typename T>
static void computeFlagsLauncher(const cudaStream_t* stream, const void* vx,
                                  const LongType* xShapeInfo, LongType* flags,
                                  LongType length) {
    dim3 whereDims = getLaunchDims("where");
    computeFlagsKernel<T><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        vx, xShapeInfo, flags);
    if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
        DebugHelper::checkGlobalErrorCode("computeFlagsKernel failed");
}

//////////////////////////////////////////////////////////////////////////
// Host launcher for writing ordered coordinates
template <typename T, typename Z>
static void writeOrderedCoordinatesLauncher(const cudaStream_t* stream, const void* vx,
                                             const LongType* xShapeInfo, void* vz,
                                             const LongType* zShapeInfo,
                                             const LongType* positions,
                                             const LongType* flags,
                                             LongType length, int axis) {
    dim3 whereDims = getLaunchDims("where");
    writeOrderedCoordinatesKernel<T, Z><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        vx, xShapeInfo, vz, zShapeInfo, positions, flags, axis);
    if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
        DebugHelper::checkGlobalErrorCode("writeOrderedCoordinatesKernel failed");
}

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
//////////////////////////////////////////////////////////////////////////
// Host launcher for element-wise where
template <typename T, typename X>
static void whereElementWiseLauncher(const cudaStream_t* stream,
                                      const void* vcond, const LongType* condShapeInfo,
                                      const void* vx, const LongType* xShapeInfo,
                                      const void* vy, const LongType* yShapeInfo,
                                      void* vz, const LongType* zShapeInfo,
                                      LongType length, bool selectSlices) {
    dim3 whereDims = getLaunchDims("where");
    if (whereDims.x == 0 || whereDims.y == 0 || whereDims.y > SD_MAX_NUM_THREADS)
        THROW_EXCEPTION("where/select: invalid where launch dimensions");
    whereElementWiseKernel<T, X><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        vcond, condShapeInfo, vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, selectSlices);
    if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
        DebugHelper::checkGlobalErrorCode("whereElementWiseKernel failed");
}

//////////////////////////////////////////////////////////////////////////
// Host launcher for TAD-based where
template <typename T, typename X>
static void whereTadLauncher(const cudaStream_t* stream,
                              const void* vcond, const LongType* condShapeInfo,
                              const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                              const void* vy, const LongType* yTadShapeInfo, const LongType* yTadOffsets,
                              void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
                              LongType numTads, LongType tadLen) {
    dim3 whereDims = getLaunchDims("where");
    whereTadKernel<T, X><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        vcond, condShapeInfo, vx, xTadShapeInfo, xTadOffsets,
        vy, yTadShapeInfo, yTadOffsets, vz, zTadShapeInfo, zTadOffsets,
        numTads, tadLen);
    if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
        DebugHelper::checkGlobalErrorCode("whereTadKernel failed");
}

#endif  // OP_Where

// Reuse the device flag writer and framework exclusive scan. No tensor values or flags
// are copied to the host; LongType is the storage and accumulator type of the scan.
static void wherePositions(LaunchContext* context, NDArray& condition, NDArray& flags, NDArray& positions) {
    NDArray::prepareSpecialUse({&flags}, {&condition});
    BUILD_SINGLE_SELECTOR(condition.dataType(), computeFlagsLauncher,
                          (context->getCudaStream(), condition.specialBuffer(), condition.specialShapeInfo(),
                           reinterpret_cast<LongType*>(flags.specialBuffer()), condition.lengthOf()), SD_COMMON_TYPES);
    NDArray::registerSpecialUse({&flags}, {&condition});
    prefix(context, scalar::Add, &flags, &positions, true, false);
}

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
//////////////////////////////////////////////////////////////////////////
// Main helper function - single input case (return coordinates of true elements)
// Uses prefix-sum approach to guarantee deterministic output ordering
// matching numpy.nonzero behavior (C-contiguous iteration order).
void _where(LaunchContext* context, NDArray& condition, NDArray& output, memory::Workspace* workspace) {
    // Early return if output is empty
    if (output.isEmpty() || output.lengthOf() == 0) {
        return;
    }

    // Early return if condition is empty
    if (condition.isEmpty() || condition.lengthOf() == 0) {
        return;
    }

    // Fully device-resident: wherePositions() computes the exclusive prefix sum on-device via the
    // cumsum/cumprod prefix-scan primitive (helpers/prefix.h), so unlike countTrue() above this
    // never reads device memory back to the host and has no CUDA-graph-capture restriction. The
    // flags/positions scratch needs no barrier: DataBuffer frees are stream-ordered after the last
    // use, and under capture the scratch comes from the capture workspace.
    auto stream = context->getCudaStream();
    const LongType xLen = condition.lengthOf();
    std::vector<LongType> tempShape = {xLen};
    NDArray flags('c', tempShape, INT64, context);
    NDArray positions('c', tempShape, INT64, context);
    wherePositions(context, condition, flags, positions);
    NDArray::prepareSpecialUse({&output}, {&condition, &flags, &positions});
    BUILD_DOUBLE_SELECTOR(condition.dataType(), output.dataType(), writeOrderedCoordinatesLauncher,
                          (stream, condition.specialBuffer(), condition.specialShapeInfo(),
                           output.specialBuffer(), output.specialShapeInfo(),
                           reinterpret_cast<const LongType*>(positions.specialBuffer()),
                           reinterpret_cast<const LongType*>(flags.specialBuffer()), xLen, -1),
                          SD_COMMON_TYPES, SD_NUMERIC_TYPES);
    NDArray::registerSpecialUse({&output}, {&condition, &flags, &positions});
}

//////////////////////////////////////////////////////////////////////////
// Helper for 3-input where (condition, x, y)
void _whereElementWise(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                        NDArray& output, bool selectSlices) {
    // Early return if output is empty
    if (output.isEmpty() || output.lengthOf() == 0) {
        return;
    }

    NDArray::prepareSpecialUse({&output}, {&condition, &x, &y});

    auto condType = condition.dataType();
    auto xType = x.dataType();

    BUILD_DOUBLE_SELECTOR(condType, xType, whereElementWiseLauncher,
                          (context->getCudaStream(),
                           condition.specialBuffer(), condition.specialShapeInfo(),
                           x.specialBuffer(), x.specialShapeInfo(),
                           y.specialBuffer(), y.specialShapeInfo(),
                           output.specialBuffer(), output.specialShapeInfo(),
                           output.lengthOf(), selectSlices),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);

    NDArray::registerSpecialUse({&output}, {&condition, &x, &y});
}

//////////////////////////////////////////////////////////////////////////
// Helper for TAD-based where
void _whereTad(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
               NDArray& output, const std::vector<LongType>& axis) {
    // Early return if output is empty
    if (output.isEmpty() || output.lengthOf() == 0) {
        return;
    }

    // The condition indexes `axis` (dim 0 for generic where); each TAD spans the
    // remaining dimensions, one TAD per condition element, as on CPU.
    std::vector<LongType> tadDims;
    for (LongType d = 0; d < x.rankOf(); ++d) {
        if (std::find(axis.begin(), axis.end(), d) == axis.end()) tadDims.push_back(d);
    }
    auto packX = ConstantTadHelper::getInstance().tadForDimensions(x.shapeInfo(), &tadDims);
    auto packY = ConstantTadHelper::getInstance().tadForDimensions(y.shapeInfo(), &tadDims);
    auto packZ = ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), &tadDims);

    LongType numTads = packX->numberOfTads();
    LongType tadLen = shape::length(packX->primaryShapeInfo());
    if (numTads != condition.lengthOf()) {
        THROW_EXCEPTION("where TAD selection: one condition element per TAD is required");
    }

    NDArray::prepareSpecialUse({&output}, {&condition, &x, &y});

    auto condType = condition.dataType();
    auto xType = x.dataType();

    // Launch TAD kernel using launcher
    BUILD_DOUBLE_SELECTOR(condType, xType, whereTadLauncher,
                          (context->getCudaStream(),
                           condition.specialBuffer(), condition.specialShapeInfo(),
                           x.specialBuffer(), packX->specialShapeInfo(), packX->specialOffsets(),
                           y.specialBuffer(), packY->specialShapeInfo(), packY->specialOffsets(),
                           output.specialBuffer(), packZ->specialShapeInfo(), packZ->specialOffsets(),
                           numTads, tadLen),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);

    NDArray::registerSpecialUse({&output}, {&condition, &x, &y});
}

#endif  // OP_Where

//////////////////////////////////////////////////////////////////////////
// Count true elements on GPU (for shape function)
LongType countTrue(LaunchContext* context, NDArray& condition) {
    if (condition.isEmpty() || condition.lengthOf() == 0) {
        return 0;
    }

    // The count is returned to the host, so this cannot run under CUDA graph capture (the
    // recorded kernel would not have executed when the host reads the result).
    if (DebugHelper::streamIsBeingCaptured(context->getCudaStream())) {
        THROW_EXCEPTION("where countTrue: host read of the true-element count cannot run under CUDA graph capture");
    }

    // Allocate and initialize counter on device
    // Not assign(0): a literal 0 binds to assign(NDArray*) as a null source (see gather_bp.cpp).
    NDArray countArr(INT64, context, true);  // scalar
    countArr.nullify();

    NDArray::prepareSpecialUse({&countArr}, {&condition});

    auto xType = condition.dataType();

    BUILD_SINGLE_SELECTOR(xType, countTrueElementsLauncher,
                          (context->getCudaStream(), condition.specialBuffer(), condition.specialShapeInfo(),
                           reinterpret_cast<LongType*>(countArr.specialBuffer()), condition.lengthOf()),
                          SD_COMMON_TYPES);

    // countArr is registered device-newer above, so e<>() reads it back through
    // DataBuffer::syncToPrimary (stream-scoped sync + D2H); no separate barrier is needed.
    NDArray::registerSpecialUse({&countArr}, {&condition});

    return countArr.e<LongType>(0);
}

#if NOT_EXCLUDED(OP_where_np)
// A fixed BOOL mask and output dtype X leave exactly two independent storage types.
template <typename X, typename Y>
SD_KERNEL static void whereNpSelectKernel(const bool* condition, const LongType* cShape,
                                          const X* x, const LongType* xShape,
                                          const Y* y, const LongType* yShape,
                                          X* z, const LongType* zShape,
                                          const LongType* positions, bool rowMask, bool scalarY) {
    const auto rank = shape::rank(xShape);
    const auto dims = shape::shapeOf(xShape);
    const auto cs = shape::stride(cShape);
    const auto xs = shape::stride(xShape);
    const auto ys = shape::stride(yShape);
    const auto zs = shape::stride(zShape);
    const auto cr = shape::rank(cShape);
    const auto cd = shape::shapeOf(cShape);
    const auto yr = shape::rank(yShape);
    const auto yd = shape::shapeOf(yShape);
    const LongType length = shape::length(xShape);
    for (LongType e = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; e < length;
         e += static_cast<LongType>(gridDim.x) * blockDim.x) {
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
        const bool useY = rowMask ? !condition[co] : condition[co];
        if (useY) {
            LongType yo = 0;
            if (rowMask) {
                COORDS2INDEX(rank, ys, coords, yo);
            } else if (!scalarY) {
                LongType yc[SD_MAX_RANK];
                const LongType replacement = positions[e];
                INDEX2COORDS(replacement, yr, yd, yc);
                COORDS2INDEX(yr, ys, yc, yo);
            }
            z[zo] = static_cast<X>(y[yo]);
        } else {
            z[zo] = x[xo];
        }
    }
}

template <typename X, typename Y>
static void whereNpSelectLauncher(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                                   NDArray& output, const LongType* positions, bool rowMask) {
    const auto dims = getLaunchDims("where");
    if (dims.x == 0 || dims.y == 0 || dims.y > SD_MAX_NUM_THREADS)
        THROW_EXCEPTION("where_np: invalid where launch dimensions");
    auto stream = context->getCudaStream();
    whereNpSelectKernel<X, Y><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const bool*>(condition.specialBuffer()), condition.specialShapeInfo(),
        reinterpret_cast<const X*>(x.specialBuffer()), x.specialShapeInfo(),
        y.isEmpty() ? nullptr : reinterpret_cast<const Y*>(y.specialBuffer()), y.specialShapeInfo(),
        reinterpret_cast<X*>(output.specialBuffer()), output.specialShapeInfo(), positions, rowMask, y.isScalar());
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("where_np selection failed");
}
BUILD_DOUBLE_TEMPLATE(void whereNpSelectLauncher,
                      (LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output,
                       const LongType* positions, bool rowMask), SD_COMMON_TYPES, SD_COMMON_TYPES);

static void whereNpSelect(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                           NDArray& output, const LongType* positions, bool rowMask) {
    NDArray::prepareSpecialUse({&output}, {&condition, &x, &y});
    BUILD_DOUBLE_SELECTOR(x.dataType(), y.dataType(), whereNpSelectLauncher,
                          (context, condition, x, y, output, positions, rowMask), SD_COMMON_TYPES, SD_COMMON_TYPES);
    NDArray::registerSpecialUse({&output}, {&condition, &x, &y});
}

void _whereNpScalarBroadcast(LaunchContext* context, NDArray& condition, NDArray& x,
                              NDArray& scalarY, NDArray& output) {
    if (output.isEmpty()) return;
    whereNpSelect(context, condition, x, scalarY, output, nullptr, false);
}

void _whereNpGather(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
    if (output.isEmpty()) return;
    // Scratch frees are stream-ordered after their last use (capture workspace under capture).
    std::vector<LongType> tempShape = {condition.lengthOf()};
    NDArray flags('c', tempShape, INT64, context);
    NDArray positions('c', tempShape, INT64, context);
    wherePositions(context, condition, flags, positions);
    NDArray::prepareSpecialUse({}, {&positions});
    whereNpSelect(context, condition, x, y, output,
                  reinterpret_cast<const LongType*>(positions.specialBuffer()), false);
    NDArray::registerSpecialUse({}, {&positions});
}

void _whereNpRows(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y, NDArray& output) {
    if (output.isEmpty()) return;
    whereNpSelect(context, condition, x, y, output, nullptr, true);
}

void _whereNpCoordinates(LaunchContext* context, NDArray& condition, const std::vector<NDArray*>& outputs) {
    if (outputs.empty() || outputs[0]->isEmpty()) return;
    // Scratch frees are stream-ordered after their last use (capture workspace under capture).
    std::vector<LongType> tempShape = {condition.lengthOf()};
    NDArray flags('c', tempShape, INT64, context);
    NDArray positions('c', tempShape, INT64, context);
    wherePositions(context, condition, flags, positions);
    NDArray::prepareSpecialUse(outputs, {&condition, &flags, &positions});
    for (int axis = 0; axis < condition.rankOf(); ++axis) {
        writeOrderedCoordinatesLauncher<bool, LongType>(context->getCudaStream(), condition.specialBuffer(),
            condition.specialShapeInfo(), outputs[axis]->specialBuffer(), outputs[axis]->specialShapeInfo(),
            reinterpret_cast<const LongType*>(positions.specialBuffer()),
            reinterpret_cast<const LongType*>(flags.specialBuffer()), condition.lengthOf(), axis);
    }
    NDArray::registerSpecialUse(outputs, {&condition, &flags, &positions});
}
#endif  // OP_where_np

// Template instantiations
BUILD_SINGLE_TEMPLATE(void computeFlagsLauncher,
                      (const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                       LongType* flags, LongType length),
                      SD_COMMON_TYPES);

BUILD_DOUBLE_TEMPLATE(void writeOrderedCoordinatesLauncher,
                      (const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                       void* vz, const LongType* zShapeInfo, const LongType* positions,
                       const LongType* flags, LongType length, int axis),
                      SD_COMMON_TYPES, SD_NUMERIC_TYPES);

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
BUILD_DOUBLE_TEMPLATE(void whereElementWiseLauncher,
                      (const cudaStream_t* stream, const void* vcond, const LongType* condShapeInfo,
                       const void* vx, const LongType* xShapeInfo, const void* vy, const LongType* yShapeInfo,
                       void* vz, const LongType* zShapeInfo, LongType length, bool selectSlices),
                      SD_COMMON_TYPES, SD_COMMON_TYPES);

#endif

BUILD_SINGLE_TEMPLATE(void countTrueElementsLauncher,
                      (const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                       LongType* count, LongType length),
                      SD_COMMON_TYPES);

#if NOT_EXCLUDED(OP_Where)
BUILD_DOUBLE_TEMPLATE(void whereTadLauncher,
                      (const cudaStream_t* stream,
                       const void* vcond, const LongType* condShapeInfo,
                       const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                       const void* vy, const LongType* yTadShapeInfo, const LongType* yTadOffsets,
                       void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
                       LongType numTads, LongType tadLen),
                      SD_COMMON_TYPES, SD_COMMON_TYPES);

#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
