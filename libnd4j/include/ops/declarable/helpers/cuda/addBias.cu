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

#include <helpers/PointersManager.h>
#include <math/MaterializedArithmetic.h>
#include <memory>
#include <ops/declarable/helpers/addBias.h>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////
template <typename X>
SD_KERNEL static void addBiasCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                  const LongType* yShapeInfo, void* vz, const LongType* zShapeInfo,
                                  const bool isNCHW) {
  // bias [oC]

  // if(input_rank == 4)
  // input and output have same shapes: [bS, oH, oW, oC] (NHWC) or [bS, oC, oH, oW] (NCHW)
  // if(input_rank == 5)
  // input and output have same shapes: [bS, oD, oH, oW, oC] (NHWC) or [bS, oD, oC, oH, oW] (NCHW)

  const X* x = reinterpret_cast<const X*>(vx);
  const X* y = reinterpret_cast<const X*>(vy);
  X* z = reinterpret_cast<X*>(vz);

  __shared__ LongType rank, channelPosition, posOfNonUnityDim, yStrideC;
  __shared__ LongType len, *sharedMem;
  __shared__ bool xzSameOffsets, xzAreSame;
  __shared__ const LongType *xShape;
  __shared__ const LongType *xStride;
  __shared__ const LongType *zStride;
  __shared__ const LongType *yStride;

  if (threadIdx.x == 0) {
    extern __shared__ unsigned char shmem[];
    sharedMem = reinterpret_cast<LongType*>(shmem);

    rank = shape::rank(xShapeInfo);  // xRank == zRank
    xzSameOffsets = shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo);
    len = shape::length(xShapeInfo);
    channelPosition = isNCHW ? 1 : rank - 1;  // second or last
    xzAreSame = x == z;

    // Cache shapes and strides
    xShape = shape::shapeOf(xShapeInfo);
    xStride = shape::stride(xShapeInfo);
    zStride = shape::stride(zShapeInfo);
    yStride = shape::stride(yShapeInfo);

    // A one-element bias (rank 0, or every extent 1) is one channel's bias, read at offset 0: isCommonVector leaves
    // posOfNonUnityDim unset for rank 0 and -1 otherwise, and a rank-0 shape info has no stride to read.
    posOfNonUnityDim = 0;
    yStrideC = 0;
    if (shape::length(yShapeInfo) > 1) {
      shape::isCommonVector(yShapeInfo, posOfNonUnityDim);
      yStrideC = yStride[posOfNonUnityDim];
    }
  }
  __syncthreads();

  auto coords = sharedMem + threadIdx.x * rank;

  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < len;
       i += static_cast<LongType>(blockDim.x) * gridDim.x) {
    INDEX2COORDS(i, rank, xShape, coords);

    LongType xOffsets;
    COORDS2INDEX(rank, xStride, coords, xOffsets);
    LongType zOffsets;
    COORDS2INDEX(rank, zStride, coords, zOffsets);
    LongType yOffsets = coords[channelPosition] * yStrideC;

    // sd_wrapping_add, as the CPU helper: an integer X wraps modulo 2^bits, a float X is the plain sum.
    if (xzAreSame && xzSameOffsets)
      z[zOffsets] = static_cast<X>(sd::math::sd_wrapping_add(z[zOffsets], static_cast<X>(y[yOffsets])));
    else
      z[zOffsets] = static_cast<X>(sd::math::sd_wrapping_add(static_cast<X>(x[xOffsets]), static_cast<X>(y[yOffsets])));
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename X>
static void addBiasCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                const void* vy, const LongType* yShapeInfo, void* vz,
                                const LongType* zShapeInfo, const bool isNCHW) {
  addBiasCuda<X>
  <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vy, yShapeInfo, vz, zShapeInfo, isNCHW);
  sd::DebugHelper::checkGlobalErrorCode("addbias  failed");

}

template <typename X>
SD_KERNEL static void addBias2DCuda(const void* vx, const void* vy, void* vz, LongType blocks, LongType length) {
  auto y = reinterpret_cast<const X*>(vy);

  for (LongType b = blockIdx.x; b < blocks; b += gridDim.x) {
    auto x = reinterpret_cast<const X*>(vx) + length * b;
    auto z = reinterpret_cast<X*>(vz) + length * b;

    // Same as addBiasCuda and the CPU helper: the bias is rounded to X before the add.
    for (LongType e = threadIdx.x; e < length; e += blockDim.x) {
      z[e] = static_cast<X>(sd::math::sd_wrapping_add(x[e], y[e]));
    }
  }
}

template <typename X>
static void addBias2DCudaLauncher(const cudaStream_t* stream, const void* vx, const void* vy, void* vz, LongType blocks,
                                  LongType length) {
  dim3 dims = getAddBiasDims(2, 2);

  addBias2DCuda<X><<<dims.x, dims.y, dims.z, *stream>>>(vx, vy, vz, blocks, length);
  sd::DebugHelper::checkGlobalErrorCode("addbias 2d  failed");

}

//////////////////////////////////////////////////////////////////////////
void addBias(graph::Context& block, NDArray& input, NDArray& bias, NDArray& output, const bool isNCHW) {
  PointersManager manager(block.launchContext(), "addBias");
  // A one-element bias (rank 0, or every extent 1) is one channel's bias, as on the CPU (cpu/addBias.cpp).
  if (bias.lengthOf() == 1 && input.rankOf() > 0 && input.sizeAt(isNCHW ? 1 : input.rankOf() - 1) != 1)
    THROW_EXCEPTION("addBias: a one-element bias is one channel's bias, but the input has more than one channel");

  // Matches cpu/addBias.cpp: cast the small 1D bias once for mixed dtypes (zero-copy when same dtype)
  // so both kernels instantiate 12 instead of 144 type pairs (prevents MSVC C1060 on 16 GiB CI runners).
  std::unique_ptr<NDArray> castedBias;
  NDArray* biasSrc = &bias;
  if (bias.dataType() != input.dataType()) {
    castedBias.reset(bias.cast(input.dataType()));
    biasSrc = castedBias.get();
  }

  NDArray::prepareSpecialUse({&output}, {&input, biasSrc});

  if (input.rankOf() == 2 && biasSrc->rankOf() == 1 && input.ordering() == 'c' && output.ordering() == 'c' &&
      shape::strideDescendingCAscendingF(input.shapeInfo()) &&
      shape::strideDescendingCAscendingF(output.shapeInfo()) && biasSrc->stridesOf()[0] == 1 &&
      input.sizeAt(1) == biasSrc->sizeAt(0)) {
    BUILD_SINGLE_SELECTOR(input.dataType(), addBias2DCudaLauncher,
                          (block.launchContext()->getCudaStream(), input.specialBuffer(), biasSrc->specialBuffer(),
                              output.specialBuffer(), input.sizeAt(0), biasSrc->sizeAt(0)),
                          SD_NUMERIC_TYPES);
  } else {
    // default case
    dim3 dims = getAddBiasDims(input.rankOf(), input.rankOf());
    BUILD_SINGLE_SELECTOR(input.dataType(), addBiasCudaLauncher,
                          (dims.x, dims.y, dims.z, block.launchContext()->getCudaStream(),
                              input.specialBuffer(), input.specialShapeInfo(), biasSrc->specialBuffer(),
                              biasSrc->specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), isNCHW),
                          SD_NUMERIC_TYPES);
  }
  NDArray::registerSpecialUse({&output}, {&input, biasSrc});
  // Don't sync - let CUDA operations run asynchronously
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
