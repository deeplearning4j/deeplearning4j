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

  __shared__ int rank, dimID;
  __shared__ LongType factorD, factorH, factorW;
  __shared__ LongType zLen;
  __shared__ LongType *sharedMem;
  __shared__ LongType *xShape, *zShape;
  __shared__ LongType *xStride, *zStride;

  if (threadIdx.x == 0) {
    extern __shared__ unsigned char shmem[];
    sharedMem = reinterpret_cast<LongType*>(shmem);

    // Cache shape and stride pointers
    xShape = shape::shapeOf(xShapeInfo);
    zShape = shape::shapeOf(zShapeInfo);
    xStride = shape::stride(xShapeInfo);
    zStride = shape::stride(zShapeInfo);

    dimID = isNCDHW ? 2 : 1;
    zLen = shape::length(zShapeInfo);
    rank = 5;

    factorD = xShape[dimID]     / zShape[dimID];
    factorH = xShape[dimID + 1] / zShape[dimID + 1];
    factorW = xShape[dimID + 2] / zShape[dimID + 2];
  }
  __syncthreads();

  const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (zInd >= zLen) return;

  auto coords = sharedMem + threadIdx.x * rank;

  INDEX2COORDS(zInd, rank, zShape, coords);

  LongType zOffset;
  COORDS2INDEX(rank, zStride, coords, zOffset);

  // The window sum accumulates in EXACT_DOUBLE_OR_FLOAT32 over both storages (kernelspec/AccumulatorPolicyTypes.h) and
  // rounds to gradI's storage once, in the CPU helper's order and accumulator.
  using AccT = kernelspec::ExactDoubleOrFloat32AccT<X, Z>;
  AccT sum = static_cast<AccT>(0);

  const LongType zCoord2 = coords[dimID] * factorD;
  const LongType zCoord3 = coords[dimID + 1] * factorH;
  const LongType zCoord4 = coords[dimID + 2] * factorW;

  for (coords[dimID] = zCoord2; coords[dimID] < zCoord2 + factorD; ++coords[dimID])
    for (coords[dimID + 1] = zCoord3; coords[dimID + 1] < zCoord3 + factorH; ++coords[dimID + 1])
      for (coords[dimID + 2] = zCoord4; coords[dimID + 2] < zCoord4 + factorW; ++coords[dimID + 2]) {
        LongType xOffset;
        COORDS2INDEX(rank, xStride, coords, xOffset);
        sum += static_cast<AccT>(x[xOffset]);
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
