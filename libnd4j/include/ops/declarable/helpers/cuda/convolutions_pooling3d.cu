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
#include <execution/cuda/LaunchDims.h>
#include <helpers/PointersManager.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/max_fold_seed.h>
#include <ops/op_types.h>

#include <type_traits>

#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void pooling3dCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                   const LongType* zShapeInfo, const int kD, const int kH, const int kW,
                                   const int sD, const int sH, const int sW, const int pD, const int pH, const int pW,
                                   const int dD, const int dH, const int dW, const int poolingMode,
                                   const int extraParam0) {
 const T* x = reinterpret_cast<const T*>(vx);
 T* z = reinterpret_cast<T*>(vz);

 __shared__ LongType oC, oD, oH, oW, iD, iH, iW, kDeff, kHeff, kWeff, kProd, zLen;
 __shared__ LongType xs0, xs1, xs2, xs3, xs4;
 __shared__ LongType zs0, zs1, zs2, zs3, zs4;
 __shared__ bool zDenseC;

 if (threadIdx.x == 0) {
   zLen = shape::length(zShapeInfo);

   kDeff = kD + (kD - 1) * (dD - 1);
   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   const LongType* xShape = shape::shapeOf(xShapeInfo);
   const LongType* zShape = shape::shapeOf(zShapeInfo);
   const LongType* xStride = shape::stride(xShapeInfo);
   const LongType* zStride = shape::stride(zShapeInfo);

   iD = xShape[2];
   iH = xShape[3];
   iW = xShape[4];

   oC = zShape[1];
   oD = zShape[2];
   oH = zShape[3];
   oW = zShape[4];

   kProd = static_cast<LongType>(kD) * kH * kW;

   xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3]; xs4 = xStride[4];
   zs0 = zStride[0]; zs1 = zStride[1]; zs2 = zStride[2]; zs3 = zStride[3]; zs4 = zStride[4];

   const LongType s3 = oW;
   const LongType s2 = oH * s3;
   const LongType s1 = oD * s2;
   const LongType s0 = oC * s1;
   zDenseC = (zs4 == 1 && zs3 == s3 && zs2 == s2 && zs1 == s1 && zs0 == s0);
 }
 __syncthreads();

 const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 if (zInd >= zLen) return;

 LongType b, c, od, oh, ow;
 if (zLen <= 0xFFFFFFFFLL) {
   uint32_t q = static_cast<uint32_t>(zInd);
   const uint32_t uoW = static_cast<uint32_t>(oW);
   const uint32_t uoH = static_cast<uint32_t>(oH);
   const uint32_t uoD = static_cast<uint32_t>(oD);
   const uint32_t uoC = static_cast<uint32_t>(oC);
   uint32_t next = q / uoW; ow = q - next * uoW; q = next;
   next = q / uoH; oh = q - next * uoH; q = next;
   next = q / uoD; od = q - next * uoD; q = next;
   next = q / uoC; c  = q - next * uoC; b = next;
 } else {
   LongType q = zInd;
   LongType next = q / oW; ow = q - next * oW; q = next;
   next = q / oH; oh = q - next * oH; q = next;
   next = q / oD; od = q - next * oD; q = next;
   next = q / oC; c  = q - next * oC; b = next;
 }

 const LongType zOffset = zDenseC ? zInd : (b * zs0 + c * zs1 + od * zs2 + oh * zs3 + ow * zs4);

 LongType dstart = od * sD - pD;
 LongType hstart = oh * sH - pH;
 LongType wstart = ow * sW - pW;
 LongType dend = dstart + kDeff;
 LongType hend = hstart + kHeff;
 LongType wend = wstart + kWeff;

 if (dstart < 0) dstart = (dD == 1) ? 0 : dstart + dD * ((-dstart + dD - 1) / dD);
 if (hstart < 0) hstart = (dH == 1) ? 0 : hstart + dH * ((-hstart + dH - 1) / dH);
 if (wstart < 0) wstart = (dW == 1) ? 0 : wstart + dW * ((-wstart + dW - 1) / dW);
 if (dend > iD)  dend   = (dD == 1) ? iD : dend - dD * ((dend - iD + dD - 1) / dD);
 if (hend > iH)  hend   = (dH == 1) ? iH : hend - dH * ((hend - iH + dH - 1) / dH);
 if (wend > iW)  wend   = (dW == 1) ? iW : wend - dW * ((wend - iW + dW - 1) / dW);

 const T* xSlice = x + (b * xs0 + c * xs1);
 const bool unitXS4 = (xs4 == 1);

 switch (poolingMode) {
   /*** max ***/
   case 0: {
     // ADR 0181 rule 5 (the same WindowMaxFold as the CPU kernels): the first in-range tap seeds the fold, the
     // first NaN wins with its own bits, a tie keeps the first tap. A window with no in-range tap pools to +0
     // (rule 1).
     helpers::WindowMaxFold<T> fold;
     LongType tap = 0;
     for (LongType d = dstart; d < dend; d += dD) {
       const T* xDep = xSlice + d * xs2;
       for (LongType h = hstart; h < hend; h += dH) {
         const T* xRow = xDep + h * xs3;
         if (unitXS4) {
           for (LongType w = wstart; w < wend; w += dW) fold.offer(xRow[w], tap++);
         } else {
           for (LongType w = wstart; w < wend; w += dW) fold.offer(xRow[w * xs4], tap++);
         }
       }
     }
     z[zOffset] = fold.empty() ? static_cast<T>(0.0f) : fold.value;
   } break;

   /*** avg ***/
   case 1: {
     if constexpr (!std::is_same<T, bool>::value) {
       using AccT = typename simdOps::AggregateType<T>::type;
       AccT sum = static_cast<AccT>(0.);
       for (LongType d = dstart; d < dend; d += dD) {
         const T* xDep = xSlice + d * xs2;
         for (LongType h = hstart; h < hend; h += dH) {
           const T* xRow = xDep + h * xs3;
           if (unitXS4) {
             for (LongType w = wstart; w < wend; w += dW) sum += static_cast<AccT>(xRow[w]);
           } else {
             for (LongType w = wstart; w < wend; w += dW) sum += static_cast<AccT>(xRow[w * xs4]);
           }
         }
       }

       if (extraParam0 == 0) {  // Exclude padding
         const LongType taps = helpers::poolWindowTaps(dstart, dend, dD) * helpers::poolWindowTaps(hstart, hend, dH) *
                               helpers::poolWindowTaps(wstart, wend, dW);
         if (taps > 0) sum /= static_cast<AccT>(taps);
       } else if (extraParam0 == 1)  // Include padding
         sum /= static_cast<AccT>(kProd);

       z[zOffset] = static_cast<T>(sum);
     } else {
       z[zOffset] = false;
     }
   } break;

   /*** pnorm ***/
   case 2: {
     if constexpr (!std::is_same<T, bool>::value) {
       using AccT = typename simdOps::AggregateType<T>::type;
       const AccT pExp = static_cast<AccT>(extraParam0);
       AccT sum = static_cast<AccT>(0.);
       for (LongType d = dstart; d < dend; d += dD) {
         const T* xDep = xSlice + d * xs2;
         for (LongType h = hstart; h < hend; h += dH) {
           const T* xRow = xDep + h * xs3;
           if (unitXS4) {
             for (LongType w = wstart; w < wend; w += dW)
               sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<T, T>(xRow[w])), pExp);
           } else {
             for (LongType w = wstart; w < wend; w += dW)
               sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<T, T>(xRow[w * xs4])), pExp);
           }
         }
       }

       sum = math::sd_pow<AccT, AccT, AccT>(sum, static_cast<AccT>(1.0f) / pExp);

       z[zOffset] = static_cast<T>(sum);
     } else {
       z[zOffset] = false;
     }
   } break;
 }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling3dCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                 const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo, void* vz,
                                 const LongType* zShapeInfo, const int kD, const int kH, const int kW,
                                 const int sD, const int sH, const int sW, const int pD, const int pH, const int pW,
                                 const int dD, const int dH, const int dW, const int poolingMode,
                                 const int extraParam0) {
 pooling3dCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vx, xShapeInfo, vz, zShapeInfo, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, poolingMode, extraParam0);
 DebugHelper::checkErrorCode(const_cast<cudaStream_t*>(stream),"pooling3dBPCudaLauncher failed");

}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::pooling3d(graph::Context& block, NDArray& input, NDArray& output, const LongType kD,
                                const LongType kH, const LongType kW, const LongType sD, const LongType sH, const LongType sW, const LongType pD,
                                const LongType pH, const LongType pW, const LongType dD, const LongType dH, const LongType dW,
                                const int poolingMode, const int extraParam0) {
 dim3 poolingDims = getPoolingDims(output.lengthOf(),output.rankOf());

 NDArray::prepareSpecialUse({&output}, {&input});
 // SD_COMMON_TYPES = BOOL + SD_NUMERIC_TYPES: maxpool3dnew's own DECLARE_TYPES admits BOOL (case 0
 // in pooling3dCuda is a well-defined logical OR over bool); cases 1/2 guard against the BOOL
 // instantiation explicitly above since avg/pnorm have no well-defined meaning over it.
 BUILD_SINGLE_SELECTOR(
     input.dataType(), pooling3dCudaLauncher,
     (poolingDims.x, poolingDims.y, poolingDims.z, block.launchContext()->getCudaStream(), input.specialBuffer(),
      input.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), kD, kH, kW, sD, sH, sW, pD, pH, pW,
      dD, dH, dW, poolingMode, extraParam0),
     SD_COMMON_TYPES);
 NDArray::registerSpecialUse({&output}, {&input});
}

}  // namespace ops
}  // namespace sd