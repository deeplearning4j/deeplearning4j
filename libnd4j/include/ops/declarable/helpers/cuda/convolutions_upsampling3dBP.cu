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
SD_KERNEL static void upsampling3dBPCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                         const LongType* zShapeInfo, const bool isNCDHW) {
  // x (gradO) has shape [bS, iC, factorD*iD, factorH*iH, factorW*iW] (NCDHW) or [bS, factorD*iD, factorH*iH,
  // factorW*iW, iC] (NDHWC)
  // z (gradI) has shape [bS, iC, iD, iH, iW] (NCDHW) or [bS, iD, iH, iW, iC] (NDHWC)

  // gradO is read in its own type X and gradI written in its own Z (DECLARE_TYPES: ANY in, ALL_FLOATS out).
  const X* x = reinterpret_cast<const X*>(vx);
  Z* z = reinterpret_cast<Z*>(vz);

  __shared__ LongType z1, z2, z3, z4, factorD, factorH, factorW, zLen;
  __shared__ LongType xs0, xs1, xs2, xs3, xs4;
  __shared__ LongType zs0, zs1, zs2, zs3, zs4;
  __shared__ bool zDenseC;

  if (threadIdx.x == 0) {
    const int dimID = isNCDHW ? 2 : 1;
    zLen = shape::length(zShapeInfo);
    const LongType* xShape = shape::shapeOf(xShapeInfo);
    const LongType* zShape = shape::shapeOf(zShapeInfo);
    const LongType* xStride = shape::stride(xShapeInfo);
    const LongType* zStride = shape::stride(zShapeInfo);

    factorD = xShape[dimID]     / zShape[dimID];
    factorH = xShape[dimID + 1] / zShape[dimID + 1];
    factorW = xShape[dimID + 2] / zShape[dimID + 2];

    z1 = zShape[1]; z2 = zShape[2]; z3 = zShape[3]; z4 = zShape[4];
    xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3]; xs4 = xStride[4];
    zs0 = zStride[0]; zs1 = zStride[1]; zs2 = zStride[2]; zs3 = zStride[3]; zs4 = zStride[4];

    const LongType s3 = z4;
    const LongType s2 = z3 * s3;
    const LongType s1 = z2 * s2;
    const LongType s0 = z1 * s1;
    zDenseC = (zs4 == 1 && zs3 == s3 && zs2 == s2 && zs1 == s1 && zs0 == s0);
  }
  __syncthreads();

  const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (zInd >= zLen) return;

  LongType c0, c1, c2, c3, c4;
  if (zLen <= 0xFFFFFFFFLL) {
    uint32_t q = static_cast<uint32_t>(zInd);
    const uint32_t uz4 = static_cast<uint32_t>(z4);
    const uint32_t uz3 = static_cast<uint32_t>(z3);
    const uint32_t uz2 = static_cast<uint32_t>(z2);
    const uint32_t uz1 = static_cast<uint32_t>(z1);
    uint32_t next = q / uz4; c4 = q - next * uz4; q = next;
    next = q / uz3; c3 = q - next * uz3; q = next;
    next = q / uz2; c2 = q - next * uz2; q = next;
    next = q / uz1; c1 = q - next * uz1; c0 = next;
  } else {
    LongType q = zInd;
    LongType next = q / z4; c4 = q - next * z4; q = next;
    next = q / z3; c3 = q - next * z3; q = next;
    next = q / z2; c2 = q - next * z2; q = next;
    next = q / z1; c1 = q - next * z1; c0 = next;
  }

  const LongType zOffset = zDenseC ? zInd : (c0 * zs0 + c1 * zs1 + c2 * zs2 + c3 * zs3 + c4 * zs4);

  using AccT = kernelspec::ExactDoubleOrFloat32AccT<X, Z>;
  AccT sum = static_cast<AccT>(0);

  if (isNCDHW) {
    const LongType baseOff = c0 * xs0 + c1 * xs1;
    const LongType d0 = c2 * factorD;
    const LongType h0 = c3 * factorH;
    const LongType w0 = c4 * factorW;
    for (LongType d = d0; d < d0 + factorD; ++d) {
      const LongType dOff = baseOff + d * xs2;
      for (LongType h = h0; h < h0 + factorH; ++h) {
        const X* xRow = x + dOff + h * xs3;
        for (LongType w = w0; w < w0 + factorW; ++w) {
          sum += static_cast<AccT>(xRow[w * xs4]);
        }
      }
    }
  } else {
    const LongType baseOff = c0 * xs0 + c4 * xs4;
    const LongType d0 = c1 * factorD;
    const LongType h0 = c2 * factorH;
    const LongType w0 = c3 * factorW;
    for (LongType d = d0; d < d0 + factorD; ++d) {
      const LongType dOff = baseOff + d * xs1;
      for (LongType h = h0; h < h0 + factorH; ++h) {
        const X* xRow = x + dOff + h * xs2;
        for (LongType w = w0; w < w0 + factorW; ++w) {
          sum += static_cast<AccT>(xRow[w * xs3]);
        }
      }
    }
  }
  z[zOffset] = static_cast<Z>(sum);
}
//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void upsampling3dBPCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                       void* vz, const LongType* zShapeInfo, const bool isNCDHW) {
  upsampling3dBPCuda<X, Z>
      <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, isNCDHW);
  DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream),"upsampling3dBPCudaLauncher failed");


}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::upsampling3dBP(graph::Context& block, NDArray& gradO, NDArray& gradI,
                                      const bool isNCDHW) {
  dim3 getUpSampling = getUpsamplingDims(gradI.lengthOf(),gradI.rankOf());

  NDArray::prepareSpecialUse({&gradI}, {&gradO});
  BUILD_DOUBLE_SELECTOR(
      gradO.dataType(), gradI.dataType(), upsampling3dBPCudaLauncher,
      (getUpSampling.x, getUpSampling.y, getUpSampling.z, block.launchContext()->getCudaStream(), gradO.specialBuffer(),
       gradO.specialShapeInfo(), gradI.specialBuffer(), gradI.specialShapeInfo(), isNCDHW),
      SD_COMMON_TYPES, SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({&gradI}, {&gradO});
}

}  // namespace ops
}  // namespace sd
