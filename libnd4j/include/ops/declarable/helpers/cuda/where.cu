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
#include <memory>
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
    __shared__ int xRank;
    __shared__ bool xDenseC;
    __shared__ LongType shXShape[SD_MAX_RANK];
    __shared__ LongType shXStride[SD_MAX_RANK];
    __shared__ LongType warpSums[32];

    if (threadIdx.x == 0) {
        xLen = shape::length(xShapeInfo);
        xRank = static_cast<int>(shape::rank(xShapeInfo));
        xDenseC = shape::isDenseRowMajor(xShapeInfo);
        const LongType* xShape = shape::shapeOf(xShapeInfo);
        const LongType* xStride = shape::stride(xShapeInfo);
        for (int d = 0; d < xRank; ++d) {
            shXShape[d] = xShape[d];
            shXStride[d] = xStride[d];
        }
    }
    __syncthreads();

    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
    const T zero = static_cast<T>(0);
    LongType threadCount = 0;

    if (xDenseC) {
        for (LongType i = tid; i < xLen; i += step) {
            if (x[i] != zero) {
                ++threadCount;
            }
        }
    } else if (xLen <= 0xFFFFFFFFLL) {
        for (LongType i = tid; i < xLen; i += step) {
            uint32_t rem = static_cast<uint32_t>(i);
            LongType xOffset = 0;
            for (int d = xRank - 1; d >= 0; --d) {
                const uint32_t dim = static_cast<uint32_t>(shXShape[d]);
                const uint32_t c = rem % dim;
                rem /= dim;
                xOffset += static_cast<LongType>(c) * shXStride[d];
            }
            if (x[xOffset] != zero) {
                ++threadCount;
            }
        }
    } else {
        for (LongType i = tid; i < xLen; i += step) {
            LongType rem = i;
            LongType xOffset = 0;
            for (int d = xRank - 1; d >= 0; --d) {
                const LongType dim = shXShape[d];
                const LongType c = rem % dim;
                rem /= dim;
                xOffset += c * shXStride[d];
            }
            if (x[xOffset] != zero) {
                ++threadCount;
            }
        }
    }

    // Warp shuffle + single-warp block reduction (zero shared atomics, 1 global atomic per block).
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warpId = static_cast<int>(threadIdx.x >> 5);
    const int warpActive = ((static_cast<int>(blockDim.x) - (warpId << 5)) < 32)
                               ? (static_cast<int>(blockDim.x) - (warpId << 5))
                               : 32;
    const unsigned mask = __activemask();
    for (int offset = 16; offset > 0; offset >>= 1) {
        const LongType other = __shfl_down_sync(mask, threadCount, offset);
        if (lane + offset < warpActive) {
            threadCount += other;
        }
    }
    if (lane == 0) {
        warpSums[warpId] = threadCount;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int numWarps = static_cast<int>((blockDim.x + 31) >> 5);
        LongType blockSum = 0;
        for (int w = 0; w < numWarps; ++w) {
            blockSum += warpSums[w];
        }
        if (blockSum > 0) {
            sd::math::atomics::sd_atomicAdd(count, blockSum);
        }
    }
}

//////////////////////////////////////////////////////////////////////////
// Kernel to compute boolean flags: flags[i] = 1 if condition[i] != 0, else 0
template <typename T>
SD_KERNEL static void computeFlagsKernel(const void* vx, const LongType* xShapeInfo,
                                          LongType* flags) {
    const auto x = reinterpret_cast<const T*>(vx);

    __shared__ LongType xLen;
    __shared__ int xRank;
    __shared__ bool xDenseC;
    __shared__ LongType shXShape[SD_MAX_RANK];
    __shared__ LongType shXStride[SD_MAX_RANK];

    if (threadIdx.x == 0) {
        xLen = shape::length(xShapeInfo);
        xRank = static_cast<int>(shape::rank(xShapeInfo));
        xDenseC = shape::isDenseRowMajor(xShapeInfo);
        const LongType* xShape = shape::shapeOf(xShapeInfo);
        const LongType* xStride = shape::stride(xShapeInfo);
        for (int d = 0; d < xRank; ++d) {
            shXShape[d] = xShape[d];
            shXStride[d] = xStride[d];
        }
    }
    __syncthreads();

    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
    const T zero = static_cast<T>(0);

    if (xDenseC) {
        for (LongType i = tid; i < xLen; i += step) {
            flags[i] = (x[i] != zero) ? 1 : 0;
        }
    } else if (xLen <= 0xFFFFFFFFLL) {
        for (LongType i = tid; i < xLen; i += step) {
            uint32_t rem = static_cast<uint32_t>(i);
            LongType xOffset = 0;
            for (int d = xRank - 1; d >= 0; --d) {
                const uint32_t dim = static_cast<uint32_t>(shXShape[d]);
                const uint32_t c = rem % dim;
                rem /= dim;
                xOffset += static_cast<LongType>(c) * shXStride[d];
            }
            flags[i] = (x[xOffset] != zero) ? 1 : 0;
        }
    } else {
        for (LongType i = tid; i < xLen; i += step) {
            LongType rem = i;
            LongType xOffset = 0;
            for (int d = xRank - 1; d >= 0; --d) {
                const LongType dim = shXShape[d];
                const LongType c = rem % dim;
                rem /= dim;
                xOffset += c * shXStride[d];
            }
            flags[i] = (x[xOffset] != zero) ? 1 : 0;
        }
    }
}

//////////////////////////////////////////////////////////////////////////
// Kernel to write coordinates using pre-computed positions from prefix sum.
// positions[i] gives the output row index for element i (if it's a true element).
template <typename Z>
SD_KERNEL static void writeOrderedCoordinatesKernel(const LongType* xShapeInfo,
                                                     void* vz, const LongType* zShapeInfo,
                                                     const LongType* positions,
                                                     const LongType* flags, int axis) {
    auto z = reinterpret_cast<Z*>(vz);

    __shared__ LongType xLen;
    __shared__ int xRank;
    __shared__ LongType zNumRows;
    __shared__ LongType shZStride0;
    __shared__ LongType shZStride1;
    __shared__ LongType shAxisDiv;
    __shared__ LongType shAxisSize;
    __shared__ LongType shXShape[SD_MAX_RANK];

    if (threadIdx.x == 0) {
        xLen = shape::length(xShapeInfo);
        xRank = static_cast<int>(shape::rank(xShapeInfo));
        const int zRank = static_cast<int>(shape::rank(zShapeInfo));
        const LongType* xShape = shape::shapeOf(xShapeInfo);
        const LongType* zStride = shape::stride(zShapeInfo);
        for (int d = 0; d < xRank; ++d) {
            shXShape[d] = xShape[d];
        }
        shZStride0 = (zRank > 0) ? zStride[0] : 0;
        shZStride1 = (zRank > 1) ? zStride[1] : 0;
        zNumRows = shape::length(zShapeInfo) / (axis < 0 ? static_cast<LongType>(xRank) : 1);
        shAxisDiv = 1;
        shAxisSize = 1;
        if (axis >= 0 && axis < xRank) {
            shAxisSize = xShape[axis];
            for (int d = axis + 1; d < xRank; ++d) {
                shAxisDiv *= xShape[d];
            }
        }
    }
    __syncthreads();

    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;

    if (axis >= 0) {
        for (LongType i = tid; i < xLen; i += step) {
            if (flags[i] == 0) continue;
            const LongType rowIdx = positions[i];
            if (rowIdx >= zNumRows) continue;
            const LongType coord = (i / shAxisDiv) % shAxisSize;
            z[rowIdx * shZStride0] = static_cast<Z>(coord);
        }
    } else if (xLen <= 0xFFFFFFFFLL) {
        for (LongType i = tid; i < xLen; i += step) {
            if (flags[i] == 0) continue;
            const LongType rowIdx = positions[i];
            if (rowIdx >= zNumRows) continue;
            const LongType rowBase = rowIdx * shZStride0;
            uint32_t rem = static_cast<uint32_t>(i);
            for (int d = xRank - 1; d >= 0; --d) {
                const uint32_t dim = static_cast<uint32_t>(shXShape[d]);
                const uint32_t c = rem % dim;
                rem /= dim;
                z[rowBase + static_cast<LongType>(d) * shZStride1] = static_cast<Z>(c);
            }
        }
    } else {
        for (LongType i = tid; i < xLen; i += step) {
            if (flags[i] == 0) continue;
            const LongType rowIdx = positions[i];
            if (rowIdx >= zNumRows) continue;
            const LongType rowBase = rowIdx * shZStride0;
            LongType rem = i;
            for (int d = xRank - 1; d >= 0; --d) {
                const LongType dim = shXShape[d];
                const LongType c = rem % dim;
                rem /= dim;
                z[rowBase + static_cast<LongType>(d) * shZStride1] = static_cast<Z>(c);
            }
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
    __shared__ LongType sliceSize;
    __shared__ int zRank, condRank;
    __shared__ bool allFastDenseC;
    __shared__ bool selectSlicesFastDenseC;
    __shared__ bool condIsScalar, xIsScalar, yIsScalar;
    __shared__ bool condDenseC;
    __shared__ LongType shZShape[SD_MAX_RANK];
    __shared__ LongType shZStride[SD_MAX_RANK];
    __shared__ LongType shCondShape[SD_MAX_RANK];
    __shared__ LongType shCondStride[SD_MAX_RANK];
    __shared__ LongType shCondStrideAligned[SD_MAX_RANK];
    __shared__ LongType shXStrideAligned[SD_MAX_RANK];
    __shared__ LongType shYStrideAligned[SD_MAX_RANK];

    if (threadIdx.x == 0) {
        zLen = shape::length(zShapeInfo);
        zRank = static_cast<int>(shape::rank(zShapeInfo));
        condRank = static_cast<int>(shape::rank(condShapeInfo));
        const int xRank = static_cast<int>(shape::rank(xShapeInfo));
        const int yRank = static_cast<int>(shape::rank(yShapeInfo));

        const LongType* condShape = shape::shapeOf(condShapeInfo);
        const LongType* condStride = shape::stride(condShapeInfo);
        const LongType* xShape = shape::shapeOf(xShapeInfo);
        const LongType* xStride = shape::stride(xShapeInfo);
        const LongType* yShape = shape::shapeOf(yShapeInfo);
        const LongType* yStride = shape::stride(yShapeInfo);
        const LongType* zShape = shape::shapeOf(zShapeInfo);
        const LongType* zStride = shape::stride(zShapeInfo);

        for (int d = 0; d < zRank; ++d) {
            shZShape[d] = zShape[d];
            shZStride[d] = zStride[d];
            const int cDim = d - (zRank - condRank);
            const int xDim = d - (zRank - xRank);
            const int yDim = d - (zRank - yRank);
            shCondStrideAligned[d] =
                (cDim >= 0 && cDim < condRank && condShape[cDim] != 1) ? condStride[cDim] : 0;
            shXStrideAligned[d] =
                (xDim >= 0 && xDim < xRank && xShape[xDim] != 1) ? xStride[xDim] : 0;
            shYStrideAligned[d] =
                (yDim >= 0 && yDim < yRank && yShape[yDim] != 1) ? yStride[yDim] : 0;
        }
        for (int d = 0; d < condRank; ++d) {
            shCondShape[d] = condShape[d];
            shCondStride[d] = condStride[d];
        }

        const bool zDense = shape::isDenseRowMajor(zShapeInfo);
        const bool xDense = shape::isDenseRowMajor(xShapeInfo);
        const bool yDense = shape::isDenseRowMajor(yShapeInfo);
        condDenseC = shape::isDenseRowMajor(condShapeInfo);

        condIsScalar = (shape::length(condShapeInfo) == 1);
        xIsScalar = (shape::length(xShapeInfo) == 1);
        yIsScalar = (shape::length(yShapeInfo) == 1);

        const bool condSameDense = condDenseC && shape::equalsSoft(condShapeInfo, zShapeInfo);
        const bool xSameDense = xDense && shape::equalsSoft(xShapeInfo, zShapeInfo);
        const bool ySameDense = yDense && shape::equalsSoft(yShapeInfo, zShapeInfo);

        allFastDenseC = !selectSlices && zDense &&
                        (condSameDense || condIsScalar) &&
                        (xSameDense || xIsScalar) &&
                        (ySameDense || yIsScalar);
        selectSlicesFastDenseC = selectSlices && zDense && xDense && yDense && condDenseC;
        sliceSize = (zRank > 0 && zShape[0] > 0) ? (zLen / zShape[0]) : 1;
    }
    __syncthreads();

    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
    const T zero = static_cast<T>(0);

    if (allFastDenseC) {
        if (!condIsScalar && !xIsScalar && !yIsScalar) {
            for (LongType i = tid; i < zLen; i += step) {
                z[i] = (cond[i] != zero) ? x[i] : y[i];
            }
        } else {
            const bool cScalarVal = condIsScalar ? (cond[0] != zero) : false;
            const X xScalarVal = xIsScalar ? x[0] : static_cast<X>(0);
            const X yScalarVal = yIsScalar ? y[0] : static_cast<X>(0);
            for (LongType i = tid; i < zLen; i += step) {
                const bool takeX = condIsScalar ? cScalarVal : (cond[i] != zero);
                z[i] = takeX ? (xIsScalar ? xScalarVal : x[i]) : (yIsScalar ? yScalarVal : y[i]);
            }
        }
        return;
    }

    if (selectSlicesFastDenseC) {
        if (zRank == 0) {
            if (tid == 0 && zLen > 0) {
                z[0] = (cond[0] != zero) ? x[0] : y[0];
            }
        } else {
            for (LongType i = tid; i < zLen; i += step) {
                const LongType slice = i / sliceSize;
                z[i] = (cond[slice] != zero) ? x[i] : y[i];
            }
        }
        return;
    }

    if (selectSlices) {
        if (zLen <= 0xFFFFFFFFLL) {
            for (LongType i = tid; i < zLen; i += step) {
                uint32_t rem = static_cast<uint32_t>(i);
                LongType zOffset = 0, xOffset = 0, yOffset = 0;
                LongType slice = 0;
                for (int d = zRank - 1; d >= 0; --d) {
                    const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
                    const uint32_t c = rem % dim;
                    rem /= dim;
                    const LongType cl = static_cast<LongType>(c);
                    zOffset += cl * shZStride[d];
                    xOffset += cl * shXStrideAligned[d];
                    yOffset += cl * shYStrideAligned[d];
                    if (d == 0) slice = cl;
                }
                LongType condOffset = 0;
                if (condDenseC) {
                    condOffset = slice;
                } else {
                    uint32_t crem = static_cast<uint32_t>(slice);
                    for (int d = condRank - 1; d >= 0; --d) {
                        const uint32_t dim = static_cast<uint32_t>(shCondShape[d]);
                        const uint32_t c = crem % dim;
                        crem /= dim;
                        condOffset += static_cast<LongType>(c) * shCondStride[d];
                    }
                }
                z[zOffset] = (cond[condOffset] != zero) ? x[xOffset] : y[yOffset];
            }
        } else {
            for (LongType i = tid; i < zLen; i += step) {
                LongType rem = i;
                LongType zOffset = 0, xOffset = 0, yOffset = 0;
                LongType slice = 0;
                for (int d = zRank - 1; d >= 0; --d) {
                    const LongType dim = shZShape[d];
                    const LongType c = rem % dim;
                    rem /= dim;
                    zOffset += c * shZStride[d];
                    xOffset += c * shXStrideAligned[d];
                    yOffset += c * shYStrideAligned[d];
                    if (d == 0) slice = c;
                }
                LongType condOffset = 0;
                if (condDenseC) {
                    condOffset = slice;
                } else {
                    LongType crem = slice;
                    for (int d = condRank - 1; d >= 0; --d) {
                        const LongType dim = shCondShape[d];
                        const LongType c = crem % dim;
                        crem /= dim;
                        condOffset += c * shCondStride[d];
                    }
                }
                z[zOffset] = (cond[condOffset] != zero) ? x[xOffset] : y[yOffset];
            }
        }
        return;
    }

    if (zLen <= 0xFFFFFFFFLL) {
        for (LongType i = tid; i < zLen; i += step) {
            uint32_t rem = static_cast<uint32_t>(i);
            LongType zOffset = 0, condOffset = 0, xOffset = 0, yOffset = 0;
            for (int d = zRank - 1; d >= 0; --d) {
                const uint32_t dim = static_cast<uint32_t>(shZShape[d]);
                const uint32_t c = rem % dim;
                rem /= dim;
                const LongType cl = static_cast<LongType>(c);
                zOffset += cl * shZStride[d];
                condOffset += cl * shCondStrideAligned[d];
                xOffset += cl * shXStrideAligned[d];
                yOffset += cl * shYStrideAligned[d];
            }
            z[zOffset] = (cond[condOffset] != zero) ? x[xOffset] : y[yOffset];
        }
    } else {
        for (LongType i = tid; i < zLen; i += step) {
            LongType rem = i;
            LongType zOffset = 0, condOffset = 0, xOffset = 0, yOffset = 0;
            for (int d = zRank - 1; d >= 0; --d) {
                const LongType dim = shZShape[d];
                const LongType c = rem % dim;
                rem /= dim;
                zOffset += c * shZStride[d];
                condOffset += c * shCondStrideAligned[d];
                xOffset += c * shXStrideAligned[d];
                yOffset += c * shYStrideAligned[d];
            }
            z[zOffset] = (cond[condOffset] != zero) ? x[xOffset] : y[yOffset];
        }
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

    __shared__ LongType shCondStride0;
    __shared__ int xTadRank;
    __shared__ bool allTadsDenseC;
    __shared__ LongType shXTadShape[SD_MAX_RANK];
    __shared__ LongType shXTadStride[SD_MAX_RANK];
    __shared__ LongType shYTadStride[SD_MAX_RANK];
    __shared__ LongType shZTadStride[SD_MAX_RANK];
    __shared__ const X* shSrcTad;
    __shared__ X* shDstTad;
    __shared__ bool shUseTadX;

    if (threadIdx.x == 0) {
        shCondStride0 = (shape::rank(condShapeInfo) > 0) ? shape::stride(condShapeInfo)[0] : 0;
        xTadRank = static_cast<int>(shape::rank(xTadShapeInfo));
        const LongType* xTadShape = shape::shapeOf(xTadShapeInfo);
        const LongType* xTadStride = shape::stride(xTadShapeInfo);
        const LongType* yTadStride = shape::stride(yTadShapeInfo);
        const LongType* zTadStride = shape::stride(zTadShapeInfo);
        for (int d = 0; d < xTadRank; ++d) {
            shXTadShape[d] = xTadShape[d];
            shXTadStride[d] = xTadStride[d];
            shYTadStride[d] = yTadStride[d];
            shZTadStride[d] = zTadStride[d];
        }
        allTadsDenseC = shape::isDenseRowMajor(xTadShapeInfo) &&
                        shape::isDenseRowMajor(yTadShapeInfo) &&
                        shape::isDenseRowMajor(zTadShapeInfo);
    }
    __syncthreads();

    const T zero = static_cast<T>(0);

    for (LongType tadIdx = blockIdx.x; tadIdx < numTads; tadIdx += gridDim.x) {
        if (threadIdx.x == 0) {
            const bool useTadX = (cond[tadIdx * shCondStride0] != zero);
            shUseTadX = useTadX;
            shSrcTad = useTadX ? (x + xTadOffsets[tadIdx]) : (y + yTadOffsets[tadIdx]);
            shDstTad = z + zTadOffsets[tadIdx];
        }
        __syncthreads();

        const X* srcTad = shSrcTad;
        X* dstTad = shDstTad;

        if (allTadsDenseC) {
            for (LongType e = threadIdx.x; e < tadLen; e += blockDim.x) {
                dstTad[e] = srcTad[e];
            }
        } else {
            const LongType* srcStride = shUseTadX ? shXTadStride : shYTadStride;
            if (tadLen <= 0xFFFFFFFFLL) {
                for (LongType e = threadIdx.x; e < tadLen; e += blockDim.x) {
                    uint32_t rem = static_cast<uint32_t>(e);
                    LongType srcOffset = 0, dstOffset = 0;
                    for (int d = xTadRank - 1; d >= 0; --d) {
                        const uint32_t dim = static_cast<uint32_t>(shXTadShape[d]);
                        const uint32_t c = rem % dim;
                        rem /= dim;
                        const LongType cl = static_cast<LongType>(c);
                        srcOffset += cl * srcStride[d];
                        dstOffset += cl * shZTadStride[d];
                    }
                    dstTad[dstOffset] = srcTad[srcOffset];
                }
            } else {
                for (LongType e = threadIdx.x; e < tadLen; e += blockDim.x) {
                    LongType rem = e;
                    LongType srcOffset = 0, dstOffset = 0;
                    for (int d = xTadRank - 1; d >= 0; --d) {
                        const LongType dim = shXTadShape[d];
                        const LongType c = rem % dim;
                        rem /= dim;
                        srcOffset += c * srcStride[d];
                        dstOffset += c * shZTadStride[d];
                    }
                    dstTad[dstOffset] = srcTad[srcOffset];
                }
            }
        }
        __syncthreads();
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
template <typename Z>
static void writeOrderedCoordinatesLauncher(const cudaStream_t* stream,
                                             const LongType* xShapeInfo, void* vz,
                                             const LongType* zShapeInfo,
                                             const LongType* positions,
                                             const LongType* flags,
                                             LongType length, int axis) {
    dim3 whereDims = getLaunchDims("where");
    writeOrderedCoordinatesKernel<Z><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        xShapeInfo, vz, zShapeInfo, positions, flags, axis);
    if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
        DebugHelper::checkGlobalErrorCode("writeOrderedCoordinatesKernel failed");
}

#if NOT_EXCLUDED(OP_Where) || NOT_EXCLUDED(OP_select)
//////////////////////////////////////////////////////////////////////////
// Host launcher for element-wise where (condition normalized to BOOL)
template <typename X>
static void whereElementWiseLauncher(const cudaStream_t* stream,
                                      const void* vcond, const LongType* condShapeInfo,
                                      const void* vx, const LongType* xShapeInfo,
                                      const void* vy, const LongType* yShapeInfo,
                                      void* vz, const LongType* zShapeInfo,
                                      LongType length, bool selectSlices) {
    dim3 whereDims = getLaunchDims("where");
    if (whereDims.x == 0 || whereDims.y == 0 || whereDims.y > SD_MAX_NUM_THREADS)
        THROW_EXCEPTION("where/select: invalid where launch dimensions");
    whereElementWiseKernel<bool, X><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
        vcond, condShapeInfo, vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, selectSlices);
    if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream)))
        DebugHelper::checkGlobalErrorCode("whereElementWiseKernel failed");
}

//////////////////////////////////////////////////////////////////////////
// Host launcher for TAD-based where (condition normalized to BOOL)
template <typename X>
static void whereTadLauncher(const cudaStream_t* stream,
                              const void* vcond, const LongType* condShapeInfo,
                              const void* vx, const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                              const void* vy, const LongType* yTadShapeInfo, const LongType* yTadOffsets,
                              void* vz, const LongType* zTadShapeInfo, const LongType* zTadOffsets,
                              LongType numTads, LongType tadLen) {
    dim3 whereDims = getLaunchDims("where");
    whereTadKernel<bool, X><<<whereDims.x, whereDims.y, whereDims.z, *stream>>>(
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
    BUILD_SINGLE_SELECTOR(output.dataType(), writeOrderedCoordinatesLauncher,
                          (stream, condition.specialShapeInfo(),
                           output.specialBuffer(), output.specialShapeInfo(),
                           reinterpret_cast<const LongType*>(positions.specialBuffer()),
                           reinterpret_cast<const LongType*>(flags.specialBuffer()), xLen, -1),
                          SD_NUMERIC_TYPES);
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

    std::unique_ptr<NDArray> boolCond;
    NDArray* condSrc = &condition;
    if (condition.dataType() != DataType::BOOL) {
        boolCond.reset(condition.cast(DataType::BOOL));
        condSrc = boolCond.get();
    }

    NDArray::prepareSpecialUse({&output}, {condSrc, &x, &y});

    auto xType = x.dataType();

    BUILD_SINGLE_SELECTOR(xType, whereElementWiseLauncher,
                          (context->getCudaStream(),
                           condSrc->specialBuffer(), condSrc->specialShapeInfo(),
                           x.specialBuffer(), x.specialShapeInfo(),
                           y.specialBuffer(), y.specialShapeInfo(),
                           output.specialBuffer(), output.specialShapeInfo(),
                           output.lengthOf(), selectSlices),
                          SD_COMMON_TYPES);

    NDArray::registerSpecialUse({&output}, {condSrc, &x, &y});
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

    std::unique_ptr<NDArray> boolCond;
    NDArray* condSrc = &condition;
    if (condition.dataType() != DataType::BOOL) {
        boolCond.reset(condition.cast(DataType::BOOL));
        condSrc = boolCond.get();
    }

    NDArray::prepareSpecialUse({&output}, {condSrc, &x, &y});

    auto xType = x.dataType();

    // Launch TAD kernel using launcher
    BUILD_SINGLE_SELECTOR(xType, whereTadLauncher,
                          (context->getCudaStream(),
                           condSrc->specialBuffer(), condSrc->specialShapeInfo(),
                           x.specialBuffer(), packX->specialShapeInfo(), packX->specialOffsets(),
                           y.specialBuffer(), packY->specialShapeInfo(), packY->specialOffsets(),
                           output.specialBuffer(), packZ->specialShapeInfo(), packZ->specialOffsets(),
                           numTads, tadLen),
                          SD_COMMON_TYPES);

    NDArray::registerSpecialUse({&output}, {condSrc, &x, &y});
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
    __shared__ int rank, cr, yr;
    __shared__ LongType length, rowSize;
    __shared__ bool allDenseC, cDenseC, yDenseC;
    __shared__ LongType shDims[SD_MAX_RANK];
    __shared__ LongType shXs[SD_MAX_RANK];
    __shared__ LongType shZs[SD_MAX_RANK];
    __shared__ LongType shCs[SD_MAX_RANK];
    __shared__ LongType shCd[SD_MAX_RANK];
    __shared__ LongType shYs[SD_MAX_RANK];
    __shared__ LongType shYd[SD_MAX_RANK];

    if (threadIdx.x == 0) {
        rank = static_cast<int>(shape::rank(xShape));
        cr = static_cast<int>(shape::rank(cShape));
        yr = static_cast<int>(shape::rank(yShape));
        length = shape::length(xShape);

        const LongType* dims = shape::shapeOf(xShape);
        const LongType* xs = shape::stride(xShape);
        const LongType* zs = shape::stride(zShape);
        const LongType* cs = shape::stride(cShape);
        const LongType* cd = shape::shapeOf(cShape);
        const LongType* ys = shape::stride(yShape);
        const LongType* yd = shape::shapeOf(yShape);

        for (int d = 0; d < rank; ++d) {
            shDims[d] = dims[d];
            shXs[d] = xs[d];
            shZs[d] = zs[d];
        }
        for (int d = 0; d < cr; ++d) {
            shCd[d] = cd[d];
            shCs[d] = cs[d];
        }
        for (int d = 0; d < yr; ++d) {
            shYd[d] = yd[d];
            shYs[d] = ys[d];
        }

        cDenseC = shape::isDenseRowMajor(cShape);
        yDenseC = (y == nullptr) || scalarY || shape::isDenseRowMajor(yShape);
        allDenseC = shape::isDenseRowMajor(xShape) && shape::isDenseRowMajor(zShape) && cDenseC && yDenseC;
        rowSize = (rank > 0 && dims[0] > 0) ? (length / dims[0]) : 1;
    }
    __syncthreads();

    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

    if (allDenseC) {
        if (!rowMask) {
            if (scalarY && y != nullptr) {
                const X yVal = static_cast<X>(y[0]);
                for (LongType e = tid; e < length; e += step) {
                    z[e] = condition[e] ? yVal : x[e];
                }
            } else {
                for (LongType e = tid; e < length; e += step) {
                    z[e] = condition[e] ? static_cast<X>(y[positions[e]]) : x[e];
                }
            }
        } else {
            for (LongType e = tid; e < length; e += step) {
                const LongType row = (rank > 0) ? (e / rowSize) : 0;
                z[e] = (!condition[row]) ? static_cast<X>(y[e]) : x[e];
            }
        }
        return;
    }

    for (LongType e = tid; e < length; e += step) {
        LongType rem = e;
        LongType xo = 0, zo = 0, co = 0, yo = 0;
        LongType row = 0;
        for (int d = rank - 1; d >= 0; --d) {
            const LongType dim = shDims[d];
            const LongType c = rem % dim;
            rem /= dim;
            xo += c * shXs[d];
            zo += c * shZs[d];
            if (!rowMask) {
                co += c * shCs[d];
            } else {
                yo += c * shYs[d];
                if (d == 0) row = c;
            }
        }
        if (rowMask) {
            if (cDenseC) {
                co = row;
            } else {
                LongType crem = row;
                for (int d = cr - 1; d >= 0; --d) {
                    const LongType dim = shCd[d];
                    const LongType c = crem % dim;
                    crem /= dim;
                    co += c * shCs[d];
                }
            }
        }
        const bool useY = rowMask ? !condition[co] : condition[co];
        if (useY) {
            if (!rowMask && !scalarY) {
                const LongType replacement = positions[e];
                if (yDenseC) {
                    yo = replacement;
                } else {
                    LongType yrem = replacement;
                    for (int d = yr - 1; d >= 0; --d) {
                        const LongType dim = shYd[d];
                        const LongType c = yrem % dim;
                        yrem /= dim;
                        yo += c * shYs[d];
                    }
                }
            }
            z[zo] = static_cast<X>(y[yo]);
        } else {
            z[zo] = x[xo];
        }
    }
}

template <typename X>
static void whereNpSelectLauncher(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                                   NDArray& output, const LongType* positions, bool rowMask) {
    const auto dims = getLaunchDims("where");
    if (dims.x == 0 || dims.y == 0 || dims.y > SD_MAX_NUM_THREADS)
        THROW_EXCEPTION("where_np: invalid where launch dimensions");
    auto stream = context->getCudaStream();
    whereNpSelectKernel<X, X><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const bool*>(condition.specialBuffer()), condition.specialShapeInfo(),
        reinterpret_cast<const X*>(x.specialBuffer()), x.specialShapeInfo(),
        y.isEmpty() ? nullptr : reinterpret_cast<const X*>(y.specialBuffer()), y.specialShapeInfo(),
        reinterpret_cast<X*>(output.specialBuffer()), output.specialShapeInfo(), positions, rowMask, y.isScalar());
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("where_np selection failed");
}

static void whereNpSelect(LaunchContext* context, NDArray& condition, NDArray& x, NDArray& y,
                           NDArray& output, const LongType* positions, bool rowMask) {
    std::unique_ptr<NDArray> typedY;
    NDArray* ySrc = &y;
    if (!y.isEmpty() && y.dataType() != x.dataType()) {
        typedY.reset(y.cast(x.dataType()));
        ySrc = typedY.get();
    }
    NDArray::prepareSpecialUse({&output}, {&condition, &x, ySrc});
    BUILD_SINGLE_SELECTOR(x.dataType(), whereNpSelectLauncher,
                          (context, condition, x, *ySrc, output, positions, rowMask), SD_COMMON_TYPES);
    NDArray::registerSpecialUse({&output}, {&condition, &x, ySrc});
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
        writeOrderedCoordinatesLauncher<LongType>(context->getCudaStream(),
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

BUILD_SINGLE_TEMPLATE(void countTrueElementsLauncher,
                      (const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                       LongType* count, LongType length),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
