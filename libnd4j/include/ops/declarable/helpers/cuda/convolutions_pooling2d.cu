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
#include <ops/declarable/helpers/max_fold_seed.h>
#include <ops/op_types.h>

#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static SD_KERNEL void avgPooling2dCuda(const void *vx, const LongType *xShapeInfo, void *vz, const LongType *zShapeInfo,
                                      const LongType kH, const LongType kW, const LongType sH, const LongType sW,
                                      const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                                      const int extraParam0) {
 // input is  [bS, iC, iH, iW]
 // output is [bS, iC, oH, oW]

 const auto x = reinterpret_cast<const X *>(vx);
 auto z = reinterpret_cast<Z *>(vz);

 __shared__ LongType bS, iC, oH, oW, iH, iW, strideB, strideC, strideY, strideX, strideOB, strideOC, strideOY,
     strideOX, length, kHEff, kWEff;

 if (threadIdx.x == 0) {
   bS = shape::sizeAt(xShapeInfo, 0);
   iC = shape::sizeAt(xShapeInfo, 1);
   oH = shape::sizeAt(zShapeInfo, 2);
   oW = shape::sizeAt(zShapeInfo, 3);
   iH = shape::sizeAt(xShapeInfo, 2);
   iW = shape::sizeAt(xShapeInfo, 3);

   strideB = shape::stride(xShapeInfo)[0];
   strideC = shape::stride(xShapeInfo)[1];
   strideY = shape::stride(xShapeInfo)[2];
   strideX = shape::stride(xShapeInfo)[3];

   strideOB = shape::stride(zShapeInfo)[0];
   strideOC = shape::stride(zShapeInfo)[1];
   strideOY = shape::stride(zShapeInfo)[2];
   strideOX = shape::stride(zShapeInfo)[3];

   length = shape::length(zShapeInfo);

   // Replace kernel H/W with *effective* kernel H/W accounting for dilation
   kHEff = kH + (kH - 1) * (dH - 1);
   kWEff = kW + (kW - 1) * (dW - 1);
 }
 __syncthreads();

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
 const bool useU32 = (length <= 0xFFFFFFFFLL);
 const bool unitDX = (strideX == 1);

 for (LongType index = tid; index < length; index += step) {
   LongType n, c, ph, pw;
   if (useU32) {
     uint32_t q = static_cast<uint32_t>(index);
     const uint32_t uoW = static_cast<uint32_t>(oW);
     const uint32_t uoH = static_cast<uint32_t>(oH);
     const uint32_t uiC = static_cast<uint32_t>(iC);
     uint32_t next = q / uoW; pw = q - next * uoW; q = next;
     next = q / uoH; ph = q - next * uoH; q = next;
     next = q / uiC; c  = q - next * uiC; n = next;
   } else {
     LongType q = index;
     LongType next = q / oW; pw = q - next * oW; q = next;
     next = q / oH; ph = q - next * oH; q = next;
     next = q / iC; c  = q - next * iC; n = next;
   }

   LongType hstart = sH * ph - pH;
   LongType wstart = sW * pw - pW;
   LongType hend = hstart + kHEff;
   LongType wend = wstart + kWEff;

   if (hstart < 0) hstart = (dH == 1) ? 0 : hstart + dH * ((-hstart + dH - 1) / dH);
   if (wstart < 0) wstart = (dW == 1) ? 0 : wstart + dW * ((-wstart + dW - 1) / dW);
   if (hend > iH)  hend   = (dH == 1) ? iH : hend - dH * ((hend - iH + dH - 1) / dH);
   if (wend > iW)  wend   = (dW == 1) ? iW : wend - dW * ((wend - iW + dW - 1) / dW);

   // In-range taps (ADR 0181 rule 1: the one shared count, 0 when the window lies in the padding).
   // Accounts for dilation.
   const LongType pool_size = helpers::poolWindowTaps(hstart, hend, dH) * helpers::poolWindowTaps(wstart, wend, dW);

   // Accumulate in AccT (the central AggregateType<Z> accumulator policy from
   // op_types.h) so INT8/UINT8/INT16/UINT16 storage cannot wrap before the
   // single final cast back to Z.
   using AccT = typename simdOps::AggregateType<Z>::type;
   AccT sum = static_cast<AccT>(0.0f);

   const X *inSlice = x + (n * strideB + c * strideC);

   if (unitDX) {
     for (LongType h = hstart; h < hend; h += dH) {
       const X *inRow = inSlice + h * strideY;
       for (LongType w = wstart; w < wend; w += dW) sum += static_cast<AccT>(inRow[w]);
     }
   } else {
     for (LongType h = hstart; h < hend; h += dH) {
       const X *inRow = inSlice + h * strideY;
       for (LongType w = wstart; w < wend; w += dW) sum += static_cast<AccT>(inRow[w * strideX]);
     }
   }

   LongType divide_factor = pool_size;  // Case 0: exclude padding
   if (extraParam0 == 1)                // Case 1: include padding
     divide_factor = kH * kW;

   // A window with no in-range tap is the empty sum: `sum` is still its +0 seed and is never divided (rule 1).
   z[n * strideOB + c * strideOC + pw * strideOX + ph * strideOY] =
       static_cast<Z>(divide_factor > 0 ? sum / static_cast<AccT>(divide_factor) : sum);
 }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void avgPooling2dCudaLauncher(LaunchContext &block, const void *vx, const LongType *vxShapeInfo, void *vz,
                                    const LongType *vzShapeInfo, const LongType kH, const LongType kW,
                                    const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                                    const LongType dH, const LongType dW, const int extraParam0) {
 dim3 launchDims = getLaunchDims("avg_pooling");
 avgPooling2dCuda<X, Z><<<launchDims.x, launchDims.y, launchDims.z, *block.getCudaStream()>>>(
     vx, vxShapeInfo, vz, vzShapeInfo, kH, kW, sH, sW, pH, pW, dH, dW, extraParam0);
 DebugHelper::checkErrorCode(block.getCudaStream(), "avgb pooling 2d failed");

}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static SD_KERNEL void pnormPooling2dCuda(const void *vx, const LongType *xShapeInfo, void *vz,
                                        const LongType *zShapeInfo, const LongType kH, const LongType kW,
                                        const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                                        const LongType dH, const LongType dW, const int extraParam0) {
 // input is  [bS, iC, iH, iW]
 // output is [bS, iC, oH, oW]

 const auto x = reinterpret_cast<const X *>(vx);
 auto z = reinterpret_cast<Z *>(vz);

 __shared__ LongType bS, iC, oH, oW, iH, iW, strideB, strideC, strideY, strideX, strideOB, strideOC, strideOY,
     strideOX, length, kHEff, kWEff;
 __shared__ bool fOrder;

 if (threadIdx.x == 0) {
   bS = shape::sizeAt(xShapeInfo, 0);
   iC = shape::sizeAt(xShapeInfo, 1);
   oH = shape::sizeAt(zShapeInfo, 2);
   oW = shape::sizeAt(zShapeInfo, 3);
   iH = shape::sizeAt(xShapeInfo, 2);
   iW = shape::sizeAt(xShapeInfo, 3);

   strideB = shape::stride(xShapeInfo)[0];
   strideC = shape::stride(xShapeInfo)[1];
   strideY = shape::stride(xShapeInfo)[2];
   strideX = shape::stride(xShapeInfo)[3];

   strideOB = shape::stride(zShapeInfo)[0];
   strideOC = shape::stride(zShapeInfo)[1];
   strideOY = shape::stride(zShapeInfo)[2];
   strideOX = shape::stride(zShapeInfo)[3];

   length = shape::length(zShapeInfo);

   // Replace kernel H/W with *effective* kernel H/W accounting for dilation
   kHEff = kH + (kH - 1) * (dH - 1);
   kWEff = kW + (kW - 1) * (dW - 1);
 }
 __syncthreads();

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
 const bool useU32 = (length <= 0xFFFFFFFFLL);
 const bool unitDX = (strideX == 1);
 using AccT = typename simdOps::AggregateType<Z>::type;
 const AccT pExp = static_cast<AccT>(extraParam0);
 const AccT invPExp = static_cast<AccT>(1.0f) / pExp;

 for (LongType index = tid; index < length; index += step) {
   LongType n, c, ph, pw;
   if (useU32) {
     uint32_t q = static_cast<uint32_t>(index);
     const uint32_t uoW = static_cast<uint32_t>(oW);
     const uint32_t uoH = static_cast<uint32_t>(oH);
     const uint32_t uiC = static_cast<uint32_t>(iC);
     uint32_t next = q / uoW; pw = q - next * uoW; q = next;
     next = q / uoH; ph = q - next * uoH; q = next;
     next = q / uiC; c  = q - next * uiC; n = next;
   } else {
     LongType q = index;
     LongType next = q / oW; pw = q - next * oW; q = next;
     next = q / oH; ph = q - next * oH; q = next;
     next = q / iC; c  = q - next * iC; n = next;
   }

   LongType hstart = sH * ph - pH;
   LongType wstart = sW * pw - pW;
   LongType hend = hstart + kHEff;
   LongType wend = wstart + kWEff;

   if (hstart < 0) hstart = (dH == 1) ? 0 : hstart + dH * ((-hstart + dH - 1) / dH);
   if (wstart < 0) wstart = (dW == 1) ? 0 : wstart + dW * ((-wstart + dW - 1) / dW);
   if (hend > iH)  hend   = (dH == 1) ? iH : hend - dH * ((hend - iH + dH - 1) / dH);
   if (wend > iW)  wend   = (dW == 1) ? iW : wend - dW * ((wend - iW + dW - 1) / dW);

   // Accumulate the power-sum in AccT so the per-tap pow() terms cannot wrap
   // the storage width before the single final cast back to Z.
   AccT sum = static_cast<AccT>(0.0f);

   const X *inSlice = x + (n * strideB + c * strideC);

   if (unitDX) {
     for (LongType h = hstart; h < hend; h += dH) {
       const X *inRow = inSlice + h * strideY;
       for (LongType w = wstart; w < wend; w += dW)
         sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<X,X>(inRow[w])), pExp);
     }
   } else {
     for (LongType h = hstart; h < hend; h += dH) {
       const X *inRow = inSlice + h * strideY;
       for (LongType w = wstart; w < wend; w += dW)
         sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<X,X>(inRow[w * strideX])), pExp);
     }
   }

   z[n * strideOB + c * strideOC + pw * strideOX + ph * strideOY] = static_cast<Z>(math::sd_pow<AccT, AccT, AccT>(sum, invPExp));
 }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void pnormPooling2dCudaLauncher(LaunchContext &block, const void *vx, const LongType *vxShapeInfo, void *vz,
                                      const LongType *vzShapeInfo, const LongType kH, const LongType kW,
                                      const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                                      const LongType dH, const LongType dW, const int extraParam0) {
 dim3 launchDims = getLaunchDims("avg_pooling");
 pnormPooling2dCuda<X, Z><<<launchDims.x, launchDims.y, launchDims.z, *block.getCudaStream()>>>(
     vx, vxShapeInfo, vz, vzShapeInfo, kH, kW, sH, sW, pH, pW, dH, dW, extraParam0);
 DebugHelper::checkErrorCode(block.getCudaStream(), "pnorm pooling 2d failed");

}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static SD_KERNEL void maxPooling2dCuda(const void *vx, const LongType *xShapeInfo, void *vz, const LongType *zShapeInfo,
                                      const int kH, const LongType kW, const LongType sH, const LongType sW,
                                      const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                                      const int extraParam0) {
 // input is  [bS, iC, iH, iW]
 // output is [bS, iC, oH, oW]

 const auto x = reinterpret_cast<const X *>(vx);
 auto z = reinterpret_cast<Z *>(vz);

 __shared__ LongType bS, iC, oH, oW, iH, iW, strideB, strideC, strideY, strideX, strideOB, strideOC, strideOY,
     strideOX, length, kHEff, kWEff;
 __shared__ bool fOrder;

 if (threadIdx.x == 0) {
   bS = shape::sizeAt(xShapeInfo, 0);
   iC = shape::sizeAt(xShapeInfo, 1);
   oH = shape::sizeAt(zShapeInfo, 2);
   oW = shape::sizeAt(zShapeInfo, 3);
   iH = shape::sizeAt(xShapeInfo, 2);
   iW = shape::sizeAt(xShapeInfo, 3);

   strideB = shape::stride(xShapeInfo)[0];
   strideC = shape::stride(xShapeInfo)[1];
   strideY = shape::stride(xShapeInfo)[2];
   strideX = shape::stride(xShapeInfo)[3];

   strideOB = shape::stride(zShapeInfo)[0];
   strideOC = shape::stride(zShapeInfo)[1];
   strideOY = shape::stride(zShapeInfo)[2];
   strideOX = shape::stride(zShapeInfo)[3];

   length = shape::length(zShapeInfo);

   // Replace kernel H/W with *effective* kernel H/W accounting for dilation
   kHEff = kH + (kH - 1) * (dH - 1);
   kWEff = kW + (kW - 1) * (dW - 1);
 }
 __syncthreads();

 const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
 const bool useU32 = (length <= 0xFFFFFFFFLL);
 const bool unitDX = (strideX == 1);

 for (LongType index = tid; index < length; index += step) {
   LongType n, c, ph, pw;
   if (useU32) {
     uint32_t q = static_cast<uint32_t>(index);
     const uint32_t uoW = static_cast<uint32_t>(oW);
     const uint32_t uoH = static_cast<uint32_t>(oH);
     const uint32_t uiC = static_cast<uint32_t>(iC);
     uint32_t next = q / uoW; pw = q - next * uoW; q = next;
     next = q / uoH; ph = q - next * uoH; q = next;
     next = q / uiC; c  = q - next * uiC; n = next;
   } else {
     LongType q = index;
     LongType next = q / oW; pw = q - next * oW; q = next;
     next = q / oH; ph = q - next * oH; q = next;
     next = q / iC; c  = q - next * iC; n = next;
   }

   LongType hstart = sH * ph - pH;
   LongType wstart = sW * pw - pW;
   LongType hend = hstart + kHEff;
   LongType wend = wstart + kWEff;

   if (hstart < 0) hstart = (dH == 1) ? 0 : hstart + dH * ((-hstart + dH - 1) / dH);
   if (wstart < 0) wstart = (dW == 1) ? 0 : wstart + dW * ((-wstart + dW - 1) / dW);
   if (hend > iH)  hend   = (dH == 1) ? iH : hend - dH * ((hend - iH + dH - 1) / dH);
   if (wend > iW)  wend   = (dW == 1) ? iW : wend - dW * ((wend - iW + dW - 1) / dW);
   // ADR 0181 rule 5 (the same WindowMaxFold as the CPU kernels): the first in-range tap seeds the fold, the first
   // NaN wins with its own bits, a tie keeps the first tap. A window with no in-range tap pools to +0 (rule 1).
   helpers::WindowMaxFold<Z> fold;
   LongType tap = 0;

   const X *inSlice = x + (n * strideB + c * strideC);

   if (unitDX) {
     for (LongType h = hstart; h < hend; h += dH) {
       const X *inRow = inSlice + h * strideY;
       for (LongType w = wstart; w < wend; w += dW) {
         fold.offer(static_cast<Z>(inRow[w]), tap++);
       }
     }
   } else {
     for (LongType h = hstart; h < hend; h += dH) {
       const X *inRow = inSlice + h * strideY;
       for (LongType w = wstart; w < wend; w += dW) {
         fold.offer(static_cast<Z>(inRow[w * strideX]), tap++);
       }
     }
   }

   z[n * strideOB + c * strideOC + pw * strideOX + ph * strideOY] = fold.empty() ? static_cast<Z>(0.0f) : fold.value;
 }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void maxPooling2dCudaLauncher(LaunchContext &block, const void *vx, const LongType *vxShapeInfo, void *vz,
                                    const LongType *vzShapeInfo, const LongType kH, const LongType kW,
                                    const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                                    const LongType dH, const LongType dW, const int extraParam0, const int rank,
                                    const LongType len) {
 dim3 poolingDims = getPoolingDims(len, rank);
 maxPooling2dCuda<X, Z><<<poolingDims.x, poolingDims.y, poolingDims.z, *block.getCudaStream()>>>(
     vx, vxShapeInfo, vz, vzShapeInfo, kH, kW, sH, sW, pH, pW, dH, dW, extraParam0);
 DebugHelper::checkErrorCode(block.getCudaStream(), "max pooling 2d failed");
}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::pooling2d(graph::Context &block, NDArray&input, NDArray &output, const LongType kH,
                                const LongType kW, const LongType sH, const LongType sW, const LongType pH,
                                const LongType pW, const LongType dH, const LongType dW, const PoolingType poolingMode,
                                const int extraParam0) {
 NDArray::prepareSpecialUse({&output}, {&input});

 switch (poolingMode) {
   case MAX_POOL: {
     // SD_COMMON_TYPES = BOOL + SD_NUMERIC_TYPES: maxpool2d's own DECLARE_TYPES admits BOOL
     // (max-fold over bool is a well-defined logical OR, see WindowMaxFold<Z> and its strict `>`
     // comparison in maxPooling2dCuda above). AVG_POOL/PNORM_POOL below keep SD_NUMERIC_TYPES /
     // SD_FLOAT_TYPES unchanged since they have no well-defined meaning over bool.
     BUILD_SINGLE_SELECTOR_TWICE(
         input.dataType(), maxPooling2dCudaLauncher,
         (*block.launchContext(), input.specialBuffer(), input.specialShapeInfo(), output.specialBuffer(),
          output.specialShapeInfo(), kH, kW, sH, sW, pH, pW, dH, dW, extraParam0, output.rankOf(), output.lengthOf()),
         SD_COMMON_TYPES);

   } break;
   case AVG_POOL: {
     BUILD_SINGLE_SELECTOR_TWICE(
         input.dataType(), avgPooling2dCudaLauncher,
         (*block.launchContext(), input.specialBuffer(), input.specialShapeInfo(), output.specialBuffer(),
          output.specialShapeInfo(), kH, kW, sH, sW, pH, pW, dH, dW, extraParam0),
         SD_NUMERIC_TYPES);
   } break;
   case PNORM_POOL: {
     BUILD_SINGLE_SELECTOR_TWICE(
         input.dataType(), pnormPooling2dCudaLauncher,
         (*block.launchContext(), input.specialBuffer(), input.specialShapeInfo(), output.specialBuffer(),
          output.specialShapeInfo(), kH, kW, sH, sW, pH, pW, dH, dW, extraParam0),
         SD_FLOAT_TYPES);
   } break;
   default:
     THROW_EXCEPTION("Pooling2D: Unknown PoolingType used");
 }

 NDArray::registerSpecialUse({&output}, {&input});
}

}  // namespace ops
}  // namespace sd