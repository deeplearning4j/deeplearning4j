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
// Created by raver119 on 30.11.17.
//
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/im2col.h>

#include <execution/cuda/LaunchDims.h>


namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// input [bS, iC, iH, iW] is convoluted to output [bS, iC, kH, kW, oH, oW]
template <typename T>
SD_KERNEL static void im2colCuda(const void *image, void *columns, const LongType *imShapeInfo,
                                 const LongType *colShapeInfo, const LongType sH, const LongType sW, const LongType pH,
                                 const LongType pW, const LongType dH, const LongType dW, const double zeroPadValD) {
  // image [bS, iC, iH, iW] is convoluted to columns [bS, iC, kH, kW, oH, oW]
  const T zeroPadVal = static_cast<T>(zeroPadValD);
  const auto im = reinterpret_cast<const T *>(image);
  auto col = reinterpret_cast<T *>(columns);

  __shared__ LongType iC, kH, kW, oH, oW, iH, iW, colLen;
  __shared__ LongType cs0, cs1, cs2, cs3, cs4, cs5;
  __shared__ LongType is0, is1, is2, is3;
  __shared__ bool colDenseC;

  if (threadIdx.x == 0) {
    const LongType *colShape = shape::shapeOf(colShapeInfo);
    const LongType *colStride = shape::stride(colShapeInfo);
    const LongType *imShape = shape::shapeOf(imShapeInfo);
    const LongType *imStride = shape::stride(imShapeInfo);

    colLen = shape::length(colShapeInfo);
    iC = colShape[1];
    kH = colShape[2];
    kW = colShape[3];
    oH = colShape[4];
    oW = colShape[5];
    iH = imShape[2];
    iW = imShape[3];

    cs0 = colStride[0];
    cs1 = colStride[1];
    cs2 = colStride[2];
    cs3 = colStride[3];
    cs4 = colStride[4];
    cs5 = colStride[5];

    is0 = imStride[0];
    is1 = imStride[1];
    is2 = imStride[2];
    is3 = imStride[3];

    const LongType s4 = oW;
    const LongType s3 = oH * s4;
    const LongType s2 = kW * s3;
    const LongType s1 = kH * s2;
    const LongType s0 = iC * s1;
    colDenseC = (cs5 == 1 && cs4 == s4 && cs3 == s3 && cs2 == s2 && cs1 == s1 && cs0 == s0);
  }
  __syncthreads();

  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const bool useU32 = (colLen <= 0xFFFFFFFFLL);

  for (LongType colInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; colInd < colLen;
       colInd += step) {
    LongType b, c, kh, kw, oh, ow;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(colInd);
      const uint32_t uoW = static_cast<uint32_t>(oW);
      const uint32_t uoH = static_cast<uint32_t>(oH);
      const uint32_t ukW = static_cast<uint32_t>(kW);
      const uint32_t ukH = static_cast<uint32_t>(kH);
      const uint32_t uiC = static_cast<uint32_t>(iC);
      uint32_t next = q / uoW; ow = q - next * uoW; q = next;
      next = q / uoH; oh = q - next * uoH; q = next;
      next = q / ukW; kw = q - next * ukW; q = next;
      next = q / ukH; kh = q - next * ukH; q = next;
      next = q / uiC; c  = q - next * uiC; b = next;
    } else {
      LongType q = colInd;
      LongType next = q / oW; ow = q - next * oW; q = next;
      next = q / oH; oh = q - next * oH; q = next;
      next = q / kW; kw = q - next * kW; q = next;
      next = q / kH; kh = q - next * kH; q = next;
      next = q / iC; c  = q - next * iC; b = next;
    }

    const LongType colOffset =
        colDenseC ? colInd : (b * cs0 + c * cs1 + kh * cs2 + kw * cs3 + oh * cs4 + ow * cs5);

    const LongType imH = (-pH + kh * dH) + oh * sH;
    const LongType imW = (-pW + kw * dW) + ow * sW;

    if (static_cast<uint64_t>(imH) >= static_cast<uint64_t>(iH) ||
        static_cast<uint64_t>(imW) >= static_cast<uint64_t>(iW)) {
      col[colOffset] = zeroPadVal;
    } else {
      col[colOffset] = im[b * is0 + c * is1 + imH * is2 + imW * is3];
    }
  }
}

template <typename T>
static void im2colCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMemory,
                               LaunchContext &context, const void *image, void *columns,
                               const LongType *imShapeInfo, const LongType *colShapeInfo, LongType sH,
                               LongType sW, LongType pH, LongType pW, LongType dH, LongType dW, double zeroPadVal) {
  auto stream = context.getCudaStream();
  im2colCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMemory, *stream>>>(
      image, columns, imShapeInfo, colShapeInfo, sH, sW, pH, pW, dH, dW, zeroPadVal);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("im2colCuda(...) failed");
  }
}

void im2col(LaunchContext &context, NDArray&image, NDArray &columns, const LongType kH, const LongType kW,
            const LongType sH, const LongType sW, const LongType pH, const LongType pW, const LongType dH, const LongType dW,
            NDArray&arrZeroPadVal) {
  if (columns.lengthOf() == 0) return;
  PointersManager manager(&context, "im2col");

  dim3 im2colDevs = getim2ColLaunchParams(columns);
  NDArray::prepareSpecialUse({&columns}, {&image});
  // columns is always allocated with image's own dtype (conv2d_/depthwiseConv2d_ create it that way),
  // so an integer input needs im2colCuda<int> too: the kernel only copies/zero-pads elements, no
  // arithmetic that would need widening. The float cast for the convolution product happens later, in
  // MmulHelper's mixed-type GEMM/tensorDot.
  BUILD_SINGLE_SELECTOR(
      columns.dataType(), im2colCudaLauncher,
      (im2colDevs.x, im2colDevs.y,im2colDevs.z, context, image.specialBuffer(), columns.specialBuffer(),
          image.specialShapeInfo(), columns.specialShapeInfo(), sH, sW, pH, pW, dH, dW, arrZeroPadVal.e<double>(0)),
      SD_COMMON_TYPES);
  NDArray::registerSpecialUse({&columns}, {&image});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
