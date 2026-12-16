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
// @author raver119@gmail.com, created on 30.11.17.
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/PointersManager.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/op_types.h>

#include <execution/cuda/LaunchDims.h>


namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// columns [bS, iC, kH, kW, oH, oW] to be de-convoluted to image [bS, iC, iH, iW]. Every image element is written with
// the sum, in AggregateType<T>, of the column entries im2col reads from it; the CPU helper sums in the same order.
template <typename T>
static SD_KERNEL void col2imCuda(const void* columns, const LongType* colShapeInfo, void* image,
                                 const LongType* imShapeInfo, const LongType sH, const LongType sW, const LongType pH,
                                 const LongType pW, const LongType dH, const LongType dW) {
  // AggregateType<T> in its wrapping twin, as the CPU helper: an integer sum wraps modulo 2^bits.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  const T* col = reinterpret_cast<const T*>(columns);
  T* im = reinterpret_cast<T*>(image);

  __shared__ LongType kH, kW, oH, oW, iC, iH, iW, imLen;
  __shared__ LongType is0, is1, is2, is3;
  __shared__ LongType cs0, cs1, cs2, cs3, cs4, cs5;
  __shared__ bool imDenseC;

  if (threadIdx.x == 0) {
    kH = dH * (colShapeInfo[3] - 1) + 1;
    kW = dW * (colShapeInfo[4] - 1) + 1;
    oH = colShapeInfo[5];
    oW = colShapeInfo[6];
    imLen = shape::length(imShapeInfo);

    const LongType* imShape = shape::shapeOf(imShapeInfo);
    const LongType* imStride = shape::stride(imShapeInfo);
    const LongType* colStride = shape::stride(colShapeInfo);

    iC = imShape[1];
    iH = imShape[2];
    iW = imShape[3];

    is0 = imStride[0];
    is1 = imStride[1];
    is2 = imStride[2];
    is3 = imStride[3];

    cs0 = colStride[0];
    cs1 = colStride[1];
    cs2 = colStride[2];
    cs3 = colStride[3];
    cs4 = colStride[4];
    cs5 = colStride[5];

    imDenseC = (is3 == 1 && is2 == iW && is1 == iH * iW && is0 == iC * iH * iW);
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  const bool useU32 = (imLen <= 0xFFFFFFFFLL);
  const bool unitDilation = (dH == 1 && dW == 1);

  for (LongType i = tid; i < imLen; i += step) {
    LongType b, c, ih, iw;
    if (useU32) {
      uint32_t q = static_cast<uint32_t>(i);
      const uint32_t uiW = static_cast<uint32_t>(iW);
      const uint32_t uiH = static_cast<uint32_t>(iH);
      const uint32_t uiC = static_cast<uint32_t>(iC);
      uint32_t next = q / uiW; iw = q - next * uiW; q = next;
      next = q / uiH; ih = q - next * uiH; q = next;
      next = q / uiC; c  = q - next * uiC; b = next;
    } else {
      LongType q = i;
      LongType next = q / iW; iw = q - next * iW; q = next;
      next = q / iH; ih = q - next * iH; q = next;
      next = q / iC; c  = q - next * iC; b = next;
    }

    const LongType imOffset = imDenseC ? i : (b * is0 + c * is1 + ih * is2 + iw * is3);
    const LongType imH = ih + pH;
    const LongType imW = iw + pW;

    const LongType colHstart = (imH < kH) ? 0 : (imH - kH) / sH + 1;
    const LongType colWstart = (imW < kW) ? 0 : (imW - kW) / sW + 1;

    const LongType colHend = sd::math::sd_min<LongType>(imH / sH + 1, oH);
    const LongType colWend = sd::math::sd_min<LongType>(imW / sW + 1, oW);

    const LongType bcColOff = b * cs0 + c * cs1;
    AccT val = static_cast<AccT>(0);

    if (unitDilation) {
      for (LongType oh = colHstart; oh < colHend; ++oh) {
        const LongType kh = imH - oh * sH;
        const LongType hColOff = bcColOff + kh * cs2 + oh * cs4;
        for (LongType ow = colWstart; ow < colWend; ++ow) {
          const LongType kw = imW - ow * sW;
          val += static_cast<AccT>(col[hColOff + kw * cs3 + ow * cs5]);
        }
      }
    } else {
      for (LongType oh = colHstart; oh < colHend; ++oh) {
        const LongType khRem = imH - oh * sH;
        if (khRem % dH != 0) continue;
        const LongType hColOff = bcColOff + (khRem / dH) * cs2 + oh * cs4;
        for (LongType ow = colWstart; ow < colWend; ++ow) {
          const LongType kwRem = imW - ow * sW;
          if (kwRem % dW != 0) continue;
          val += static_cast<AccT>(col[hColOff + (kwRem / dW) * cs3 + ow * cs5]);
        }
      }
    }

    im[imOffset] = static_cast<T>(val);
  }
}
////////////////////////////////////////////////////////////////////////


//////////////////////////////////////////////////////////////////////////
template <typename T>
static void col2imCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                               const cudaStream_t* stream, const void* columns, const LongType* colShapeInfo,
                               void* image, const LongType* imShapeInfo, const LongType sH, const LongType sW, const LongType pH,
                               const LongType pW, const LongType dH, const LongType dW) {
  col2imCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(columns, colShapeInfo, image, imShapeInfo, sH,
                                                                        sW, pH, pW, dH, dW);
  if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("col2im(...) failed");
  }
}

//////////////////////////////////////////////////////////////////////////
void col2im(LaunchContext& context,  NDArray* input, NDArray* output, const LongType sH, const LongType sW, const LongType pH,
            const LongType pW, const LongType iH, const LongType iW, const LongType dH, const LongType dW){
  if (input->rankOf() != 6 || output->rankOf() != 4) {
    THROW_EXCEPTION("ops::helpers::col2im: input must have rank 6 and output rank 4");
  }
  if (output->sizeAt(2) != iH || output->sizeAt(3) != iW) {
    THROW_EXCEPTION("ops::helpers::col2im: the image size must equal the output's height and width");
  }
  if (output->lengthOf() == 0) return;

  PointersManager manager(&context, "col2im");
  dim3 dims = getCol2imLaunchParams(*output, *input);

  NDArray::prepareSpecialUse({output}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), col2imCudaLauncher,
                        (dims.x, dims.y, dims.z, context.getCudaStream(), input->specialBuffer(),
                         input->specialShapeInfo(), output->specialBuffer(), output->specialShapeInfo(), sH, sW, pH, pW, dH, dW),
                        SD_COMMON_TYPES);
  NDArray::registerSpecialUse({output}, {input});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
