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
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/op_types.h>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
SD_KERNEL static void upsampling2dBPCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                         const LongType* zShapeInfo, const bool isNCHW) {
  // gradO is read in its own type X and gradI written in its own Z (DECLARE_TYPES: ANY in, ALL_FLOATS out).
  const X* x = reinterpret_cast<const X*>(vx);
  Z* z = reinterpret_cast<Z*>(vz);

  __shared__ LongType z1, z2, z3, factorH, factorW, zLen;
  __shared__ LongType xs0, xs1, xs2, xs3;
  __shared__ LongType zs0, zs1, zs2, zs3;
  __shared__ bool zDenseC;

  if (threadIdx.x == 0) {
    const int dimIH = isNCHW ? 2 : 1;
    zLen = shape::length(zShapeInfo);
    const LongType* xShape = shape::shapeOf(xShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);

    factorH = xShape[dimIH] / zShape[dimIH];
    factorW = xShape[dimIH + 1] / zShape[dimIH + 1];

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

  using AccT = kernelspec::ExactDoubleOrFloat32AccT<X, Z>;
  AccT sum = static_cast<AccT>(0);

  if (isNCHW) {
    const LongType baseOff = c0 * xs0 + c1 * xs1;
    const LongType h0 = c2 * factorH;
    const LongType w0 = c3 * factorW;
    for (LongType h = h0; h < h0 + factorH; ++h) {
      const X* xRow = x + baseOff + h * xs2;
      for (LongType w = w0; w < w0 + factorW; ++w) {
        sum += static_cast<AccT>(xRow[w * xs3]);
      }
    }
  } else {
    const LongType baseOff = c0 * xs0 + c3 * xs3;
    const LongType h0 = c1 * factorH;
    const LongType w0 = c2 * factorW;
    for (LongType h = h0; h < h0 + factorH; ++h) {
      const X* xRow = x + baseOff + h * xs1;
      for (LongType w = w0; w < w0 + factorW; ++w) {
        sum += static_cast<AccT>(xRow[w * xs2]);
      }
    }
  }
  z[zOffset] = static_cast<Z>(sum);
}
//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void upsampling2dBPCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                       void* vz, const LongType* zShapeInfo, const bool isNCHW) {
  upsampling2dBPCuda<X, Z>
      <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, isNCHW);
  DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream),"upsampling2dBPCuda failed");

}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::upsampling2dBP(graph::Context& block, NDArray& gradO, NDArray& gradI,
                                      const bool isNCHW) {
  dim3 getUpSampling = getUpsamplingDims(gradI.lengthOf(),gradI.rankOf());

  NDArray::prepareSpecialUse({&gradI}, {&gradO});
  BUILD_DOUBLE_SELECTOR(
      gradO.dataType(), gradI.dataType(), upsampling2dBPCudaLauncher,
      (getUpSampling.x, getUpSampling.y, getUpSampling.z, block.launchContext()->getCudaStream(), gradO.specialBuffer(),
       gradO.specialShapeInfo(), gradI.specialBuffer(), gradI.specialShapeInfo(), isNCHW),
      SD_COMMON_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({&gradI}, {&gradO});
}

}  // namespace ops
}  // namespace sd
