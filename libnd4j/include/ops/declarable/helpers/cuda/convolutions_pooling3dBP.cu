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

#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// Pass 1 of 2 (max/pnorm only -- avg needs no prepass, see the launcher).
// One thread per gradO element, identical scan/clipping math to native CPU
// (convolutions_pooling3dBP.cpp) and to this file's own previous atomic
// kernel. The only change from the previous kernel is the destination: the
// per-window result goes to a dense scratch slot instead of an atomicAdd
// scatter into gradI -- see convolutions_pooling2dBP.cu's scan kernel for
// the full rationale, identical here with one extra spatial dimension.
//   max:   scratch[yInd] = winning tap's *spatial* position
//          (coord2*iH*iW + coord3*iW + coord4), ascending-scan
//          first-wins/NaN-never-wins, exactly like CPU's `if (valIn > sum)`
//          and clipped-corner default.
//   pnorm: scratch[yInd] = the single per-window scale CPU computes once
//          (valO *= pow(sum, (1-p)/p)) before its own second loop multiplies
//          it by each tap's |x|^(p-1)*sgn(x).
template <typename T>
SD_KERNEL static void pooling3dBPScanCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                         const LongType* yShapeInfo, void* vscratch,
                                         const int kD, const int kH, const int kW, const int sD, const int sH,
                                         const int sW, const int pD, const int pH, const int pW, const int dD,
                                         const int dH, const int dW, const int poolingMode, const int extraParam0, const double epsilon) {
 const T* x = reinterpret_cast<const T*>(vx);
 const T* y = reinterpret_cast<const T*>(vy);

 __shared__ LongType kDeff, kHeff, kWeff, iD, iH, iW, yC, yD, yH, yW, yLen;
 __shared__ LongType xs0, xs1, xs2, xs3, xs4;
 __shared__ LongType ys0, ys1, ys2, ys3, ys4;
 __shared__ bool yDenseC;

 if (threadIdx.x == 0) {
   yLen = shape::length(yShapeInfo);

   kDeff = kD + (kD - 1) * (dD - 1);
   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   const LongType* xShape = shape::shapeOf(xShapeInfo);
   const LongType* yShape = shape::shapeOf(yShapeInfo);
   const LongType* xStride = shape::stride(xShapeInfo);
   const LongType* yStride = shape::stride(yShapeInfo);

   iD = xShape[2];
   iH = xShape[3];
   iW = xShape[4];

   yC = yShape[1];
   yD = yShape[2];
   yH = yShape[3];
   yW = yShape[4];

   xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3]; xs4 = xStride[4];
   ys0 = yStride[0]; ys1 = yStride[1]; ys2 = yStride[2]; ys3 = yStride[3]; ys4 = yStride[4];

   const LongType s3 = yW;
   const LongType s2 = yH * s3;
   const LongType s1 = yD * s2;
   const LongType s0 = yC * s1;
   yDenseC = (ys4 == 1 && ys3 == s3 && ys2 == s2 && ys1 == s1 && ys0 == s0);
 }
 __syncthreads();

 const LongType yInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 if (yInd >= yLen) return;

 LongType b, c, od, oh, ow;
 if (yLen <= 0xFFFFFFFFLL) {
   uint32_t q = static_cast<uint32_t>(yInd);
   const uint32_t uyW = static_cast<uint32_t>(yW);
   const uint32_t uyH = static_cast<uint32_t>(yH);
   const uint32_t uyD = static_cast<uint32_t>(yD);
   const uint32_t uyC = static_cast<uint32_t>(yC);
   uint32_t next = q / uyW; ow = q - next * uyW; q = next;
   next = q / uyH; oh = q - next * uyH; q = next;
   next = q / uyD; od = q - next * uyD; q = next;
   next = q / uyC; c  = q - next * uyC; b = next;
 } else {
   LongType q = yInd;
   LongType next = q / yW; ow = q - next * yW; q = next;
   next = q / yH; oh = q - next * yH; q = next;
   next = q / yD; od = q - next * yD; q = next;
   next = q / yC; c  = q - next * yC; b = next;
 }

 const LongType yOffset = yDenseC ? yInd : (b * ys0 + c * ys1 + od * ys2 + oh * ys3 + ow * ys4);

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
 const LongType iHW = iH * iW;

 if (poolingMode == 0) {
   helpers::WindowMaxFold<T> fold;
   for (LongType d = dstart; d < dend; d += dD) {
     const T* xDep = xSlice + d * xs2;
     const LongType dBase = d * iHW;
     for (LongType h = hstart; h < hend; h += dH) {
       const T* xRow = xDep + h * xs3;
       const LongType hBase = dBase + h * iW;
       if (unitXS4) {
         for (LongType w = wstart; w < wend; w += dW) fold.offer(xRow[w], hBase + w);
       } else {
         for (LongType w = wstart; w < wend; w += dW) fold.offer(xRow[w * xs4], hBase + w);
       }
     }
   }
   LongType* scratchArgmax = reinterpret_cast<LongType*>(vscratch);
   scratchArgmax[yInd] = fold.index;
 } else {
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

   const AccT scale = static_cast<AccT>(y[yOffset]) *
                      ConvolutionUtils::pnormPoolScale<AccT>(sum, extraParam0, epsilon);

   AccT* scratchScale = reinterpret_cast<AccT*>(vscratch);
   scratchScale[yInd] = scale;
 }
}

//////////////////////////////////////////////////////////////////////////
// Pass 2 of 2, all modes. One thread per gradInput element -- each thread
// owns exactly one gradI slot and performs exactly one non-atomic store, so
// there is no cross-thread write race and nothing warp/block-schedule
// dependent left in the result. See convolutions_pooling2dBP.cu's gather
// kernel for the full derivation of why scanning (kdFull, khFull, kwFull)
// DESCENDING reproduces CPU native's own (od, oh, ow) ascending visiting
// order per gradInput element -- identical reasoning here, independently
// per spatial axis, with depth added.
template <typename T>
SD_KERNEL static void pooling3dBPGatherCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                           const LongType* yShapeInfo, const void* vscratch, void* vz,
                                           const LongType* zShapeInfo, const int kD, const int kH, const int kW,
                                           const int sD, const int sH, const int sW, const int pD, const int pH,
                                           const int pW, const int dD, const int dH, const int dW,
                                           const int poolingMode, const int extraParam0) {
 const T* x = reinterpret_cast<const T*>(vx);
 const T* y = reinterpret_cast<const T*>(vy);
 T* z = reinterpret_cast<T*>(vz);

 __shared__ LongType kDeff, kHeff, kWeff, zC, iD, iH, iW, oD, oH, oW, kProd, zLen;
 __shared__ LongType xs0, xs1, xs2, xs3, xs4;
 __shared__ LongType ys0, ys1, ys2, ys3, ys4;
 __shared__ LongType zs0, zs1, zs2, zs3, zs4;
 __shared__ LongType yd0, yd1, yd2;
 __shared__ bool zDenseC;

 if (threadIdx.x == 0) {
   zLen = shape::length(zShapeInfo);

   kDeff = kD + (kD - 1) * (dD - 1);
   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   const LongType* xStride = shape::stride(xShapeInfo);
   const LongType* yShape = shape::shapeOf(yShapeInfo);
   const LongType* yStride = shape::stride(yShapeInfo);
   const LongType* zShape = shape::shapeOf(zShapeInfo);
   const LongType* zStride = shape::stride(zShapeInfo);

   zC = zShape[1];
   iD = zShape[2];
   iH = zShape[3];
   iW = zShape[4];
   oD = yShape[2];
   oH = yShape[3];
   oW = yShape[4];

   kProd = static_cast<LongType>(kD) * kH * kW;

   xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3]; xs4 = xStride[4];
   ys0 = yStride[0]; ys1 = yStride[1]; ys2 = yStride[2]; ys3 = yStride[3]; ys4 = yStride[4];
   zs0 = zStride[0]; zs1 = zStride[1]; zs2 = zStride[2]; zs3 = zStride[3]; zs4 = zStride[4];

   yd2 = oH * oW;
   yd1 = oD * yd2;
   yd0 = yShape[1] * yd1;

   const LongType s3 = iW;
   const LongType s2 = iH * s3;
   const LongType s1 = iD * s2;
   const LongType s0 = zC * s1;
   zDenseC = (zs4 == 1 && zs3 == s3 && zs2 == s2 && zs1 == s1 && zs0 == s0);
 }
 __syncthreads();

 const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 if (zInd >= zLen) return;

 LongType b, c, posD, posH, posW;
 if (zLen <= 0xFFFFFFFFLL) {
   uint32_t q = static_cast<uint32_t>(zInd);
   const uint32_t uiW = static_cast<uint32_t>(iW);
   const uint32_t uiH = static_cast<uint32_t>(iH);
   const uint32_t uiD = static_cast<uint32_t>(iD);
   const uint32_t uzC = static_cast<uint32_t>(zC);
   uint32_t next = q / uiW; posW = q - next * uiW; q = next;
   next = q / uiH; posH = q - next * uiH; q = next;
   next = q / uiD; posD = q - next * uiD; q = next;
   next = q / uzC; c    = q - next * uzC; b = next;
 } else {
   LongType q = zInd;
   LongType next = q / iW; posW = q - next * iW; q = next;
   next = q / iH; posH = q - next * iH; q = next;
   next = q / iD; posD = q - next * iD; q = next;
   next = q / zC; c    = q - next * zC; b = next;
 }

 const LongType zOffset = zDenseC ? zInd : (b * zs0 + c * zs1 + posD * zs2 + posH * zs3 + posW * zs4);

 using AccT = typename simdOps::AggregateType<T>::type;
 AccT pnormFactor = static_cast<AccT>(0.);
 if (poolingMode == 2) {
   const T xVal = x[b * xs0 + c * xs1 + posD * xs2 + posH * xs3 + posW * xs4];
   if (xVal == static_cast<T>(0)) {
     z[zOffset] = static_cast<T>(0.);
     return;
   }
   const AccT absX = static_cast<AccT>(math::sd_abs<T, T>(xVal));
   pnormFactor = math::sd_pow<AccT, AccT, AccT>(absX, static_cast<AccT>(extraParam0 - 1)) *
                 static_cast<AccT>(math::sd_sgn<T, T>(xVal));
 }

 AccT acc = static_cast<AccT>(0.);
 const LongType bcYOff = b * ys0 + c * ys1;
 const LongType bcDenseOff = b * yd0 + c * yd1;
 const LongType tapPos = posD * (iH * iW) + posH * iW + posW;

 for (LongType kdFull = kD - 1; kdFull >= 0; --kdFull) {
   const LongType dNumerator = posD + pD - kdFull * dD;
   LongType od;
   if (sD == 1) {
     od = dNumerator;
   } else {
     if (dNumerator % sD != 0) continue;
     od = dNumerator / sD;
   }
   if (od < 0 || od >= oD) continue;

   const LongType dYOff = bcYOff + od * ys2;
   const LongType dDenseOff = bcDenseOff + od * yd2;

   for (LongType khFull = kH - 1; khFull >= 0; --khFull) {
     const LongType hNumerator = posH + pH - khFull * dH;
     LongType oh;
     if (sH == 1) {
       oh = hNumerator;
     } else {
       if (hNumerator % sH != 0) continue;
       oh = hNumerator / sH;
     }
     if (oh < 0 || oh >= oH) continue;

     const LongType hYOff = dYOff + oh * ys3;
     const LongType hDenseOff = dDenseOff + oh * oW;

     for (LongType kwFull = kW - 1; kwFull >= 0; --kwFull) {
       const LongType wNumerator = posW + pW - kwFull * dW;
       LongType ow;
       if (sW == 1) {
         ow = wNumerator;
       } else {
         if (wNumerator % sW != 0) continue;
         ow = wNumerator / sW;
       }
       if (ow < 0 || ow >= oW) continue;

       if (poolingMode == 0) {
         const LongType* scratchArgmax = reinterpret_cast<const LongType*>(vscratch);
         if (scratchArgmax[hDenseOff + ow] != tapPos) continue;
         acc += static_cast<AccT>(y[hYOff + ow * ys4]);
       } else if (poolingMode == 1) {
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

         AccT val = static_cast<AccT>(y[hYOff + ow * ys4]);
         if (extraParam0 == 0)  // Exclude padding
           val /= static_cast<AccT>(helpers::poolWindowTaps(dstart, dend, dD)) *
                  static_cast<AccT>(helpers::poolWindowTaps(hstart, hend, dH)) *
                  static_cast<AccT>(helpers::poolWindowTaps(wstart, wend, dW));
         else if (extraParam0 == 1)  // Include padding
           val /= static_cast<AccT>(kProd);
         acc += val;
       } else {
         const AccT* scratchScale = reinterpret_cast<const AccT*>(vscratch);
         acc += scratchScale[hDenseOff + ow] * pnormFactor;
       }
     }
   }
 }

 z[zOffset] = static_cast<T>(acc);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling3dBPScanCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                       const void* vy, const LongType* yShapeInfo, void* vscratch, const int kD,
                                       const int kH, const int kW, const int sD, const int sH, const int sW,
                                       const int pD, const int pH, const int pW, const int dD, const int dH,
                                       const int dW, const int poolingMode, const int extraParam0, const double epsilon) {
 pooling3dBPScanCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vx, xShapeInfo, vy, yShapeInfo, vscratch, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, poolingMode,
     extraParam0, epsilon);
 if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
   DebugHelper::checkGlobalErrorCode("pooling3dBPScanCudaLauncher failed");
 }
}

template <typename T>
static void pooling3dBPGatherCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                         const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                         const void* vy, const LongType* yShapeInfo, const void* vscratch, void* vz,
                                         const LongType* zShapeInfo, const int kD, const int kH, const int kW,
                                         const int sD, const int sH, const int sW, const int pD, const int pH,
                                         const int pW, const int dD, const int dH, const int dW,
                                         const int poolingMode, const int extraParam0) {
 pooling3dBPGatherCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vx, xShapeInfo, vy, yShapeInfo, vscratch, vz, zShapeInfo, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW,
     poolingMode, extraParam0);
 if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
   DebugHelper::checkGlobalErrorCode("pooling3dBPGatherCudaLauncher failed");
 }
}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::pooling3dBP(graph::Context& block, NDArray& input, NDArray& gradO,
                                  NDArray& gradI, const LongType kD, const LongType kH, const LongType kW, const LongType sD, const LongType sH,
                                  const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                                  const LongType dW, const int poolingMode, const int extraParam0, const double epsilon) {
 dim3 scanDims = getPoolingDims(gradO.lengthOf(), gradO.rankOf());
 dim3 gatherDims = getPoolingDims(gradI.lengthOf(), gradI.rankOf());
 auto stream = block.launchContext()->getCudaStream();

 // Allocate gradI device buffer before zeroing (same bug as pooling2dBP):
 // nullify() is a no-op when special()==nullptr; prepareSpecialUse must run
 // first.
 NDArray::prepareSpecialUse({&gradI}, {&input, &gradO});
 // initial zeroing of gradI (must be after device buffer is allocated),
 // matching CPU native's gradI.nullify() in convolutions_pooling3dBP.cpp.
 // The gather kernel always performs exactly one direct (non-accumulating)
 // store per gradI element, so this zero is not load-bearing for gather's
 // own correctness -- it is kept so gradI's contract (every element
 // written) stays visibly aligned with the CPU reference implementation.
 gradI.nullify();

 if (poolingMode == 1) {
   // avg: each window's contribution is a pure function of gradO and the
   // kernel/stride/pad/dilation geometry, independent of any input value --
   // the gather pass alone reproduces CPU native's per-window division, so
   // no argmax/scale prepass and no scratch buffer are needed.
   BUILD_SINGLE_SELECTOR(
       input.dataType(), pooling3dBPGatherCudaLauncher,
       (gatherDims.x, gatherDims.y, gatherDims.z, stream, input.specialBuffer(), input.specialShapeInfo(),
        gradO.specialBuffer(), gradO.specialShapeInfo(), nullptr, gradI.specialBuffer(), gradI.specialShapeInfo(),
        kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, poolingMode, extraParam0),
       SD_NUMERIC_TYPES);
 } else {
   // max/pnorm: the scan pass computes, once per gradO element, the single
   // per-window result CPU's own scatter loop would have produced (the
   // winning tap for max, the pow-sum scale for pnorm); the gather pass then
   // re-derives, for every gradInput element, the exact set of covering
   // windows in ascending (od, oh, ow) pooled order -- the same order CPU
   // native's serial per-(b,c) loop accumulates in -- and sums their
   // contributions into a single non-atomic store. No cross-thread write
   // ever targets the same gradI element, so there is no warp/block
   // scheduling-dependent accumulation order left to vary between runs or
   // disagree with CPU.
   //
   // Scratch is one dense slot per gradO element (bS, iC, oD, oH, oW):
   // INT64 for max (a spatial position, not a kernel-tap-volume index, so
   // int32's "kernel volumes are always small" guarantee from the
   // Triton/Vulkan shared scratch contract does not apply here) and the
   // op's own dtype for pnorm (a scale value). Allocated the same way
   // neighbouring CUDA helpers allocate per-call temporaries -- e.g.
   // histogramHelper's `NDArray counts('c', countsShape, DataType::INT64,
   // context);` in helpers/cuda/histogram.cu -- as a stack-local NDArray
   // bound to the op's own LaunchContext, so it shares the input's
   // workspace/device and is freed automatically (NDArray destructor) when
   // this function returns; no host fallback, no raw cudaMalloc. Every
   // slot is written exactly once by the dense one-thread-per-gradO-element
   // scan launch below before the gather launch can read any of them, so
   // (unlike histogram's accumulated counts) this scratch does not need
   // nullify().
   std::vector<sd::LongType> scratchShape = {gradO.sizeAt(0), gradO.sizeAt(1), gradO.sizeAt(2), gradO.sizeAt(3),
                                              gradO.sizeAt(4)};
   const sd::DataType scratchType =
       (poolingMode == 0) ? sd::DataType::INT64 : sd::DataTypeUtils::accumulatorType(input.dataType());
   NDArray scratch('c', scratchShape, scratchType, gradO.getContext());

   NDArray::prepareSpecialUse({&scratch}, {});
   BUILD_SINGLE_SELECTOR(
       input.dataType(), pooling3dBPScanCudaLauncher,
       (scanDims.x, scanDims.y, scanDims.z, stream, input.specialBuffer(), input.specialShapeInfo(),
        gradO.specialBuffer(), gradO.specialShapeInfo(), scratch.specialBuffer(), kD, kH, kW, sD, sH, sW, pD, pH, pW,
        dD, dH, dW, poolingMode, extraParam0, epsilon),
       SD_NUMERIC_TYPES);

   BUILD_SINGLE_SELECTOR(
       input.dataType(), pooling3dBPGatherCudaLauncher,
       (gatherDims.x, gatherDims.y, gatherDims.z, stream, input.specialBuffer(), input.specialShapeInfo(),
        gradO.specialBuffer(), gradO.specialShapeInfo(), scratch.specialBuffer(), gradI.specialBuffer(),
        gradI.specialShapeInfo(), kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, poolingMode, extraParam0),
       SD_NUMERIC_TYPES);
   NDArray::registerSpecialUse({&scratch}, {});
 }

 NDArray::registerSpecialUse({&gradI}, {&input, &gradO});
}
}  // namespace ops
}  // namespace sd
