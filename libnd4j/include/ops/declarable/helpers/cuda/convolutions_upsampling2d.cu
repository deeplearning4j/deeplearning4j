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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/convolutions.h>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void upsampling2dCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                       const LongType* zShapeInfo, const LongType factorH, const LongType factorW,
                                       const bool isNCHW) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ LongType z1, z2, z3, zLen;
  __shared__ LongType xs0, xs1, xs2, xs3;
  __shared__ LongType zs0, zs1, zs2, zs3;
  __shared__ bool zDenseC;

  if (threadIdx.x == 0) {
    zLen = shape::length(zShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);

    z1 = zShape[1];
    z2 = zShape[2];
    z3 = zShape[3];

    xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3];
    zs0 = zStride[0]; zs1 = zStride[1]; zs2 = zStride[2]; zs3 = zStride[3];
    zDenseC = (zs3 == 1 && zs2 == z3 && zs1 == z2 * z3 && zs0 == z1 * z2 * z3);
  }
  __syncthreads();

  const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (zInd >= zLen) return;

  LongType c0, c1, c2, c3;
  if (zLen <= 0xFFFFFFFFLL) {
    uint32_t q = static_cast<uint32_t>(zInd);
    const uint32_t uz3 = static_cast<uint32_t>(z3);
    const uint32_t uz2 = static_cast<uint32_t>(z2);
    const uint32_t uz1 = static_cast<uint32_t>(z1);
    uint32_t next = q / uz3; c3 = q - next * uz3; q = next;
    next = q / uz2; c2 = q - next * uz2; q = next;
    next = q / uz1; c1 = q - next * uz1; c0 = next;
  } else {
    LongType q = zInd;
    LongType next = q / z3; c3 = q - next * z3; q = next;
    next = q / z2; c2 = q - next * z2; q = next;
    next = q / z1; c1 = q - next * z1; c0 = next;
  }

  const LongType zOffset = zDenseC ? zInd : (c0 * zs0 + c1 * zs1 + c2 * zs2 + c3 * zs3);

  LongType xOffset;
  if (isNCHW) {
    const LongType ih = (factorH == 2) ? (c2 >> 1) : (c2 / factorH);
    const LongType iw = (factorW == 2) ? (c3 >> 1) : (c3 / factorW);
    xOffset = c0 * xs0 + c1 * xs1 + ih * xs2 + iw * xs3;
  } else {
    const LongType ih = (factorH == 2) ? (c1 >> 1) : (c1 / factorH);
    const LongType iw = (factorW == 2) ? (c2 >> 1) : (c2 / factorW);
    xOffset = c0 * xs0 + ih * xs1 + iw * xs2 + c3 * xs3;
  }

  z[zOffset] = x[xOffset];
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
static void upsampling2dCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                     const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                     void* vz, const LongType* zShapeInfo, const LongType factorH, const LongType factorW,
                                     const bool isNCHW) {
  upsampling2dCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, factorH,
                                                                              factorW, isNCHW);
  DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream),"upsampling2dCudaLauncher failed");

}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::upsampling2d(graph::Context& block, NDArray& input, NDArray& output, const LongType factorH,
                                    const LongType factorW, const bool isNCHW) {
  dim3 getUpSampling = getUpsamplingDims(output.lengthOf(),output.rankOf());
  NDArray::prepareSpecialUse({&output}, {&input});
  BUILD_SINGLE_SELECTOR(
      input.dataType(), upsampling2dCudaLauncher,
      (getUpSampling.x, getUpSampling.y, getUpSampling.z, block.launchContext()->getCudaStream(), input.specialBuffer(),
       input.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), factorH, factorW, isNCHW),
      SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&output}, {&input});
}

}  // namespace ops
}  // namespace sd
