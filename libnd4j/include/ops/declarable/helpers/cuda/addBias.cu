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

  __shared__ int rank, channelPosition;
  __shared__ LongType yStrideC, len, cDim, cInner;
  __shared__ LongType shXShape[SD_MAX_RANK], shXStride[SD_MAX_RANK], shZStride[SD_MAX_RANK];
  __shared__ bool xDenseC, zDenseC;

  if (threadIdx.x == 0) {
    rank = shape::rank(xShapeInfo);  // xRank == zRank
    len = shape::length(xShapeInfo);
    channelPosition = isNCHW ? 1 : rank - 1;  // second or last

    const LongType* xShape = shape::shapeOf(xShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);
    const LongType* yStride = shape::stride(yShapeInfo);

    LongType expected = 1;
    bool xd = true, zd = true;
    for (int d = rank - 1; d >= 0; --d) {
      shXShape[d] = xShape[d];
      shXStride[d] = xStride[d];
      shZStride[d] = zStride[d];
      if (xShape[d] > 1) {
        if (xStride[d] != expected) xd = false;
        if (zStride[d] != expected) zd = false;
      }
      expected *= xShape[d];
    }
    xDenseC = xd;
    zDenseC = zd;

    cDim = (channelPosition >= 0 && channelPosition < rank) ? shXShape[channelPosition] : 1;
    LongType inner = 1;
    for (int d = channelPosition + 1; d < rank; ++d) inner *= shXShape[d];
    cInner = inner;

    // A one-element bias (rank 0, or every extent 1) is one channel's bias, read at offset 0.
    LongType posOfNonUnityDim = 0;
    yStrideC = 0;
    if (shape::length(yShapeInfo) > 1) {
      shape::isCommonVector(yShapeInfo, posOfNonUnityDim);
      yStrideC = yStride[posOfNonUnityDim];
    }
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(blockDim.x) * gridDim.x;
  const bool useU32 = (len <= 0xFFFFFFFFLL);

  if (xDenseC && zDenseC) {
    const bool unitInner = (cInner == 1);
    const uint32_t uDim = static_cast<uint32_t>(cDim);
    const uint32_t uInner = static_cast<uint32_t>(cInner);

    for (LongType i = tid; i < len; i += step) {
      LongType ch;
      if (useU32) {
        const uint32_t ui = static_cast<uint32_t>(i);
        ch = static_cast<LongType>(unitInner ? (ui % uDim) : ((ui / uInner) % uDim));
      } else {
        ch = unitInner ? (i % cDim) : ((i / cInner) % cDim);
      }
      z[i] = static_cast<X>(sd::math::sd_wrapping_add(x[i], y[ch * yStrideC]));
    }
    return;
  }

  for (LongType i = tid; i < len; i += step) {
    LongType xOffset = xDenseC ? i : 0;
    LongType zOffset = zDenseC ? i : 0;
    LongType ch = 0;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      for (int d = rank - 1; d >= 0; --d) {
        const uint32_t dim = static_cast<uint32_t>(shXShape[d]);
        const uint32_t next = q / dim;
        const LongType c = static_cast<LongType>(q - next * dim);
        q = next;
        if (!xDenseC) xOffset += c * shXStride[d];
        if (!zDenseC) zOffset += c * shZStride[d];
        if (d == channelPosition) ch = c;
      }
    } else {
      LongType q = i;
      for (int d = rank - 1; d >= 0; --d) {
        const LongType dim = shXShape[d];
        const LongType next = q / dim;
        const LongType c = q - next * dim;
        q = next;
        if (!xDenseC) xOffset += c * shXStride[d];
        if (!zDenseC) zOffset += c * shZStride[d];
        if (d == channelPosition) ch = c;
      }
    }

    z[zOffset] = static_cast<X>(sd::math::sd_wrapping_add(x[xOffset], y[ch * yStrideC]));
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
