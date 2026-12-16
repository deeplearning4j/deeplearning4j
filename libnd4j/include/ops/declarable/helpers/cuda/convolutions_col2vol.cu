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
#include <math/templatemath.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/op_types.h>

#include "execution/cuda/LaunchDims.h"
#include <helpers/DebugHelper.h>
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// columns [bS, iC, kD, kH, kW, oD, oH, oW] to be de-convoluted to volume [bS, iC, iD, iH, iW]
template <typename T>
static SD_KERNEL void col2volCuda(const void* columns, const LongType* colShapeInfo, void* volume,
                                  const LongType* volShapeInfo, const int sD, const int sH, const int sW,
                                  const int pD, const int pH, const int pW, const int dD, const int dH, const int dW) {
  // AggregateType<T> in its wrapping twin, as the CPU helper: an integer sum wraps modulo 2^bits.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  const T* col = reinterpret_cast<const T*>(columns);
  T* vol = reinterpret_cast<T*>(volume);

  __shared__ LongType kD, kH, kW, oD, oH, oW, iC, iD, iH, iW, volLen;
  __shared__ LongType vs0, vs1, vs2, vs3, vs4;
  __shared__ LongType cs0, cs1, cs2, cs3, cs4, cs5, cs6, cs7;
  __shared__ bool volDenseC;

  if (threadIdx.x == 0) {
    oD = colShapeInfo[6];
    oH = colShapeInfo[7];
    oW = colShapeInfo[8];

    kD = dD * (colShapeInfo[3] - 1) + 1;
    kH = dH * (colShapeInfo[4] - 1) + 1;
    kW = dW * (colShapeInfo[5] - 1) + 1;

    volLen = shape::length(volShapeInfo);

    const LongType* volShape = shape::shapeOf(volShapeInfo);
    const LongType* volStride = shape::stride(volShapeInfo);
    const LongType* colStride = shape::stride(colShapeInfo);

    iC = volShape[1];
    iD = volShape[2];
    iH = volShape[3];
    iW = volShape[4];

    vs0 = volStride[0]; vs1 = volStride[1]; vs2 = volStride[2]; vs3 = volStride[3]; vs4 = volStride[4];
    cs0 = colStride[0]; cs1 = colStride[1]; cs2 = colStride[2]; cs3 = colStride[3];
    cs4 = colStride[4]; cs5 = colStride[5]; cs6 = colStride[6]; cs7 = colStride[7];

    const LongType s3 = iW;
    const LongType s2 = iH * s3;
    const LongType s1 = iD * s2;
    const LongType s0 = iC * s1;
    volDenseC = (vs4 == 1 && vs3 == s3 && vs2 == s2 && vs1 == s1 && vs0 == s0);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const bool useU32 = (volLen <= 0xFFFFFFFFLL);
  const bool unitDilation = (dD == 1 && dH == 1 && dW == 1);

  for (LongType i = tid; i < volLen; i += step) {
    LongType b, c, id, ih, iw;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      const uint32_t uiW = static_cast<uint32_t>(iW);
      const uint32_t uiH = static_cast<uint32_t>(iH);
      const uint32_t uiD = static_cast<uint32_t>(iD);
      const uint32_t uiC = static_cast<uint32_t>(iC);
      uint32_t next = q / uiW; iw = q - next * uiW; q = next;
      next = q / uiH; ih = q - next * uiH; q = next;
      next = q / uiD; id = q - next * uiD; q = next;
      next = q / uiC; c  = q - next * uiC; b = next;
    } else {
      LongType q = i;
      LongType next = q / iW; iw = q - next * iW; q = next;
      next = q / iH; ih = q - next * iH; q = next;
      next = q / iD; id = q - next * iD; q = next;
      next = q / iC; c  = q - next * iC; b = next;
    }

    const LongType volOffset = volDenseC ? i : (b * vs0 + c * vs1 + id * vs2 + ih * vs3 + iw * vs4);
    const LongType bSiCoffset = b * cs0 + c * cs1;

    const LongType imD = id + pD;
    const LongType imH = ih + pH;
    const LongType imW = iw + pW;

    const LongType colDstart = (imD < kD) ? 0 : (imD - kD) / sD + 1;
    const LongType colHstart = (imH < kH) ? 0 : (imH - kH) / sH + 1;
    const LongType colWstart = (imW < kW) ? 0 : (imW - kW) / sW + 1;

    const LongType colDend = sd::math::sd_min<LongType>(imD / sD + 1, oD);
    const LongType colHend = sd::math::sd_min<LongType>(imH / sH + 1, oH);
    const LongType colWend = sd::math::sd_min<LongType>(imW / sW + 1, oW);

    // The gather accumulates in the type's aggregate type (float for the 16-bit floats, a 32-bit
    // integer for the 8/16-bit integers) and rounds to T once, as col2im does.
    AccT val = static_cast<AccT>(0);

    if (unitDilation) {
      for (LongType colD = colDstart; colD < colDend; ++colD) {
        const LongType dOff = bSiCoffset + (imD - colD * sD) * cs2 + colD * cs5;
        for (LongType colH = colHstart; colH < colHend; ++colH) {
          const LongType hOff = dOff + (imH - colH * sH) * cs3 + colH * cs6;
          for (LongType colW = colWstart; colW < colWend; ++colW) {
            val += static_cast<AccT>(col[hOff + (imW - colW * sW) * cs4 + colW * cs7]);
          }
        }
      }
    } else {
      for (LongType colD = colDstart; colD < colDend; ++colD) {
        const LongType kdRem = imD - colD * sD;
        if (kdRem % dD != 0) continue;
        const LongType dOff = bSiCoffset + (kdRem / dD) * cs2 + colD * cs5;
        for (LongType colH = colHstart; colH < colHend; ++colH) {
          const LongType khRem = imH - colH * sH;
          if (khRem % dH != 0) continue;
          const LongType hOff = dOff + (khRem / dH) * cs3 + colH * cs6;
          for (LongType colW = colWstart; colW < colWend; ++colW) {
            const LongType kwRem = imW - colW * sW;
            if (kwRem % dW != 0) continue;
            val += static_cast<AccT>(col[hOff + (kwRem / dW) * cs4 + colW * cs7]);
          }
        }
      }
    }

    vol[volOffset] = static_cast<T>(val);
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void col2volCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                const cudaStream_t* stream, const void* columns, const LongType* colShapeInfo,
                                void* volume, const LongType* volShapeInfo, const LongType sD, const LongType sH,
                                const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                                const LongType dW) {
  col2volCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(columns, colShapeInfo, volume, volShapeInfo,
                                                                         sD, sH, sW, pD, pH, pW, dD, dH, dW);
  DebugHelper::checkGlobalErrorCode( "col2vol(...) failed");

}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::col2vol(graph::Context& block, NDArray& col, NDArray& vol, const LongType sD, const LongType sH,
                               const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                               const LongType dW) {
  dim3 col2VolDims = getCol2VolDims(vol.lengthOf(), col.rankOf());

  NDArray::prepareSpecialUse({&vol}, {&col});
  BUILD_SINGLE_SELECTOR(
      vol.dataType(), col2volCudaLauncher,
      (col2VolDims.x, col2VolDims.y, col2VolDims.z, block.launchContext()->getCudaStream(), col.specialBuffer(),
       col.specialShapeInfo(), vol.specialBuffer(), vol.specialShapeInfo(), sD, sH, sW, pD, pH, pW, dD, dH, dW),
      SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&vol}, {&col});
  DebugHelper::checkGlobalErrorCode( "col2vol(...) failed");
}

}  // namespace ops
}  // namespace sd
