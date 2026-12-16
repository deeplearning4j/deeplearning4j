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
// vol [bS, iC, iD, iH, iW] is convoluted to col [bS, iC, kD, kH, kW, oD, oH, oW]
template <typename T>
static SD_KERNEL void vol2colCuda(const void* volume, const LongType* volShapeInfo, void* columns,
                                  const LongType* colShapeInfo, const LongType sD, const LongType sH, const LongType sW,
                                  const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH, const LongType dW) {
  const T* vol = reinterpret_cast<const T*>(volume);
  T* col = reinterpret_cast<T*>(columns);

  __shared__ LongType iC, kD, kH, kW, oD, oH, oW, iD, iH, iW, colLen;
  __shared__ LongType cs0, cs1, cs2, cs3, cs4, cs5, cs6, cs7;
  __shared__ LongType vs0, vs1, vs2, vs3, vs4;
  __shared__ bool colDenseC;

  if (threadIdx.x == 0) {
    const LongType* volShape = shape::shapeOf(volShapeInfo);
    const LongType* volStride = shape::stride(volShapeInfo);
    const LongType* colShape = shape::shapeOf(colShapeInfo);
    const LongType* colStride = shape::stride(colShapeInfo);

    colLen = shape::length(colShapeInfo);
    iC = colShape[1];
    kD = colShape[2];
    kH = colShape[3];
    kW = colShape[4];
    oD = colShape[5];
    oH = colShape[6];
    oW = colShape[7];

    iD = volShape[2];
    iH = volShape[3];
    iW = volShape[4];

    cs0 = colStride[0]; cs1 = colStride[1]; cs2 = colStride[2]; cs3 = colStride[3];
    cs4 = colStride[4]; cs5 = colStride[5]; cs6 = colStride[6]; cs7 = colStride[7];

    vs0 = volStride[0]; vs1 = volStride[1]; vs2 = volStride[2]; vs3 = volStride[3]; vs4 = volStride[4];

    const LongType s6 = oW;
    const LongType s5 = oH * s6;
    const LongType s4 = oD * s5;
    const LongType s3 = kW * s4;
    const LongType s2 = kH * s3;
    const LongType s1 = kD * s2;
    const LongType s0 = iC * s1;
    colDenseC = (cs7 == 1 && cs6 == s6 && cs5 == s5 && cs4 == s4 &&
                 cs3 == s3 && cs2 == s2 && cs1 == s1 && cs0 == s0);
  }
  __syncthreads();

  const LongType colInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (colInd >= colLen) return;

  LongType b, c, kd, kh, kw, od, oh, ow;
  if (colLen <= 0xFFFFFFFFLL) {
    uint32_t q = static_cast<uint32_t>(colInd);
    const uint32_t uoW = static_cast<uint32_t>(oW);
    const uint32_t uoH = static_cast<uint32_t>(oH);
    const uint32_t uoD = static_cast<uint32_t>(oD);
    const uint32_t ukW = static_cast<uint32_t>(kW);
    const uint32_t ukH = static_cast<uint32_t>(kH);
    const uint32_t ukD = static_cast<uint32_t>(kD);
    const uint32_t uiC = static_cast<uint32_t>(iC);
    uint32_t next = q / uoW; ow = q - next * uoW; q = next;
    next = q / uoH; oh = q - next * uoH; q = next;
    next = q / uoD; od = q - next * uoD; q = next;
    next = q / ukW; kw = q - next * ukW; q = next;
    next = q / ukH; kh = q - next * ukH; q = next;
    next = q / ukD; kd = q - next * ukD; q = next;
    next = q / uiC; c  = q - next * uiC; b = next;
  } else {
    LongType q = colInd;
    LongType next = q / oW; ow = q - next * oW; q = next;
    next = q / oH; oh = q - next * oH; q = next;
    next = q / oD; od = q - next * oD; q = next;
    next = q / kW; kw = q - next * kW; q = next;
    next = q / kH; kh = q - next * kH; q = next;
    next = q / kD; kd = q - next * kD; q = next;
    next = q / iC; c  = q - next * iC; b = next;
  }

  const LongType colOffset =
      colDenseC ? colInd : (b * cs0 + c * cs1 + kd * cs2 + kh * cs3 + kw * cs4 + od * cs5 + oh * cs6 + ow * cs7);

  const LongType volDep = -pD + kd * dD + od * sD;
  const LongType volRow = -pH + kh * dH + oh * sH;
  const LongType volCol = -pW + kw * dW + ow * sW;

  if (static_cast<uint64_t>(volDep) >= static_cast<uint64_t>(iD) ||
      static_cast<uint64_t>(volRow) >= static_cast<uint64_t>(iH) ||
      static_cast<uint64_t>(volCol) >= static_cast<uint64_t>(iW)) {
    col[colOffset] = static_cast<T>(0.);
  } else {
    col[colOffset] = vol[b * vs0 + c * vs1 + volDep * vs2 + volRow * vs3 + volCol * vs4];
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void vol2colCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                const cudaStream_t* stream, const void* volume, const LongType* volShapeInfo,
                                void* columns, const LongType* colShapeInfo, const int sD, const LongType sH,
                                const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                                const LongType dW) {
  vol2colCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(volume, volShapeInfo, columns, colShapeInfo,
                                                                         sD, sH, sW, pD, pH, pW, dD, dH, dW);
  DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream),"vol2colCudaLauncher failed");

}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::vol2col(graph::Context& block, NDArray* vol, NDArray* col, const LongType sD, const LongType sH,
                               const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                               const LongType dW) {
  dim3 vol2ColDims = getVol2ColDims(col->lengthOf(),col->rankOf());

  NDArray::prepareSpecialUse({col}, {vol});
  // col is always allocated with vol's own dtype (conv3dnew/conv3dnew_bp create it that way), so an integer
  // input needs vol2colCuda<int> too: the kernel only copies/zero-pads elements, no arithmetic that would need
  // widening. The float cast for the convolution product happens later, in MmulHelper's mixed-type GEMM/tensorDot.
  // Mirrors im2col.cu's identical copy/zero-pad kernel, which dispatches over SD_COMMON_TYPES for the same reason.
  BUILD_SINGLE_SELECTOR(
      vol->dataType(), vol2colCudaLauncher,
      (vol2ColDims.x, vol2ColDims.y, vol2ColDims.z, block.launchContext()->getCudaStream(), vol->specialBuffer(),
       vol->specialShapeInfo(), col->specialBuffer(), col->specialShapeInfo(), sD, sH, sW, pD, pH, pW, dD, dH, dW),
      SD_COMMON_TYPES);
  NDArray::registerSpecialUse({col}, {vol});
}

}  // namespace ops
}  // namespace sd
