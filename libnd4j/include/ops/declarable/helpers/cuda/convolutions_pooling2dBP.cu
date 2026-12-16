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
#include <ops/op_types.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/max_fold_seed.h>

#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// Pass 1 of 2 (max/pnorm only -- avg needs no prepass, see the launcher).
// One thread per gradO element, identical scan/clipping math to native CPU
// (convolutions_pooling2dBP.cpp) and to this file's own previous atomic
// kernel. The only change from the previous kernel is the destination: the
// per-window result goes to a dense scratch slot instead of an atomicAdd
// scatter into gradI, so the result below is reusable, deterministic input
// to the gather pass (part 2) instead of being raced across overlapping
// windows.
//   max:   scratch[yInd] = winning tap's *spatial* position (coord2*iW+coord3),
//          ascending-scan first-wins/NaN-never-wins, exactly like CPU's
//          `if (valIn > sum)` and clipped-corner default.
//   pnorm: scratch[yInd] = the single per-window scale CPU computes once
//          (valO *= pow(sum, (1-p)/p)) before its own second loop multiplies
//          it by each tap's |x|^(p-1)*sgn(x).
template <typename T>
SD_KERNEL static void pooling2dBPScanCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                         const LongType* yShapeInfo, void* vscratch,
                                         const LongType kH, const LongType kW, const LongType sH, const LongType sW,
                                         const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                                         const int poolingMode, const int extraParam0, const double epsilon) {
 const T* x = reinterpret_cast<const T*>(vx);
 const T* y = reinterpret_cast<const T*>(vy);

 __shared__ LongType kHeff, kWeff, iH, iW, yC, yH, yW, yLen;
 __shared__ LongType xs0, xs1, xs2, xs3;
 __shared__ LongType ys0, ys1, ys2, ys3;
 __shared__ bool yDenseC;

 if (threadIdx.x == 0) {
   yLen = shape::length(yShapeInfo);

   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   const LongType* xShape = shape::shapeOf(xShapeInfo);
   const LongType* yShape = shape::shapeOf(yShapeInfo);
   const LongType* xStride = shape::stride(xShapeInfo);
   const LongType* yStride = shape::stride(yShapeInfo);

   iH = xShape[2];
   iW = xShape[3];
   yC = yShape[1];
   yH = yShape[2];
   yW = yShape[3];

   xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3];
   ys0 = yStride[0]; ys1 = yStride[1]; ys2 = yStride[2]; ys3 = yStride[3];

   yDenseC = (ys3 == 1 && ys2 == yW && ys1 == yH * yW && ys0 == yC * yH * yW);
 }
 __syncthreads();

 const LongType yInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 if (yInd >= yLen) return;

 LongType b, c, oh, ow;
 if (yLen <= 0xFFFFFFFFLL) {
   uint32_t q = static_cast<uint32_t>(yInd);
   const uint32_t uyW = static_cast<uint32_t>(yW);
   const uint32_t uyH = static_cast<uint32_t>(yH);
   const uint32_t uyC = static_cast<uint32_t>(yC);
   uint32_t next = q / uyW; ow = q - next * uyW; q = next;
   next = q / uyH; oh = q - next * uyH; q = next;
   next = q / uyC; c  = q - next * uyC; b = next;
 } else {
   LongType q = yInd;
   LongType next = q / yW; ow = q - next * yW; q = next;
   next = q / yH; oh = q - next * yH; q = next;
   next = q / yC; c  = q - next * yC; b = next;
 }

 const LongType yOffset = yDenseC ? yInd : (b * ys0 + c * ys1 + oh * ys2 + ow * ys3);

 LongType hstart = oh * sH - pH;
 LongType wstart = ow * sW - pW;
 LongType hend = hstart + kHeff;
 LongType wend = wstart + kWeff;
 if (hstart < 0) hstart = (dH == 1) ? 0 : hstart + dH * ((-hstart + dH - 1) / dH);
 if (wstart < 0) wstart = (dW == 1) ? 0 : wstart + dW * ((-wstart + dW - 1) / dW);
 if (hend > iH)  hend   = (dH == 1) ? iH : hend - dH * ((hend - iH + dH - 1) / dH);
 if (wend > iW)  wend   = (dW == 1) ? iW : wend - dW * ((wend - iW + dW - 1) / dW);

 const T* xSlice = x + (b * xs0 + c * xs1);
 const bool unitXS3 = (xs3 == 1);

 if (poolingMode == 0) {
   helpers::WindowMaxFold<T> fold;
   for (LongType h = hstart; h < hend; h += dH) {
     const T* xRow = xSlice + h * xs2;
     const LongType hBase = h * iW;
     if (unitXS3) {
       for (LongType w = wstart; w < wend; w += dW) fold.offer(xRow[w], hBase + w);
     } else {
       for (LongType w = wstart; w < wend; w += dW) fold.offer(xRow[w * xs3], hBase + w);
     }
   }
   LongType* scratchArgmax = reinterpret_cast<LongType*>(vscratch);
   scratchArgmax[yInd] = fold.index;
 } else {
   using AccT = typename simdOps::AggregateType<T>::type;
   const AccT pExp = static_cast<AccT>(extraParam0);
   AccT sum = static_cast<AccT>(0.);
   for (LongType h = hstart; h < hend; h += dH) {
     const T* xRow = xSlice + h * xs2;
     if (unitXS3) {
       for (LongType w = wstart; w < wend; w += dW)
         sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<T, T>(xRow[w])), pExp);
     } else {
       for (LongType w = wstart; w < wend; w += dW)
         sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<T, T>(xRow[w * xs3])), pExp);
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
// dependent left in the result.
//
// For a fixed gradInput coordinate (ih, iw), a pooled window (oh, ow) covers
// it iff, for some tap (khFull in [0,kH), kwFull in [0,kW)):
//   ih == oh*sH - pH + khFull*dH   and   iw == ow*sW - pW + kwFull*dW
// Solving for (oh, ow):
//   oh = (ih + pH - khFull*dH) / sH   (only valid if it divides evenly and
//                                      lands in [0, oH))
//   ow = (iw + pW - kwFull*dW) / sW   (same, with [0, oW))
// oh depends only on khFull (not kwFull) and is strictly *decreasing* as
// khFull increases (larger khFull subtracts more), so scanning khFull
// DESCENDING from kH-1 to 0 visits oh in ASCENDING order; the same holds for
// kwFull/ow. Nesting khFull outer (descending) and kwFull inner (descending)
// therefore reproduces exactly CPU native's own (oh outer, ow inner, both
// ascending) visiting order for every window that covers this element --
// which is the order CPU's serial per-(b,c) loop performs its `+=`
// accumulation in. Summing in that same order here, with plain `+=` into a
// register and a single final store, makes the result bit-identical to CPU
// instead of depending on whatever order concurrent atomicAdds happened to
// land in.
template <typename T>
SD_KERNEL static void pooling2dBPGatherCuda(const void* vx, const LongType* xShapeInfo, const void* vy,
                                           const LongType* yShapeInfo, const void* vscratch, void* vz,
                                           const LongType* zShapeInfo, const LongType kH, const LongType kW,
                                           const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                                           const LongType dH, const LongType dW, const int poolingMode,
                                           const int extraParam0) {
 const T* x = reinterpret_cast<const T*>(vx);
 const T* y = reinterpret_cast<const T*>(vy);
 T* z = reinterpret_cast<T*>(vz);

 __shared__ LongType kHeff, kWeff, zC, iH, iW, oH, oW, kProd, zLen;
 __shared__ LongType xs0, xs1, xs2, xs3;
 __shared__ LongType ys0, ys1, ys2, ys3;
 __shared__ LongType zs0, zs1, zs2, zs3;
 __shared__ LongType yd0, yd1;
 __shared__ bool zDenseC;

 if (threadIdx.x == 0) {
   zLen = shape::length(zShapeInfo);

   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   const LongType* xStride = shape::stride(xShapeInfo);
   const LongType* yShape = shape::shapeOf(yShapeInfo);
   const LongType* yStride = shape::stride(yShapeInfo);
   const LongType* zShape = shape::shapeOf(zShapeInfo);
   const LongType* zStride = shape::stride(zShapeInfo);

   zC = zShape[1];
   iH = zShape[2];
   iW = zShape[3];
   oH = yShape[2];
   oW = yShape[3];

   kProd = kH * kW;

   xs0 = xStride[0]; xs1 = xStride[1]; xs2 = xStride[2]; xs3 = xStride[3];
   ys0 = yStride[0]; ys1 = yStride[1]; ys2 = yStride[2]; ys3 = yStride[3];
   zs0 = zStride[0]; zs1 = zStride[1]; zs2 = zStride[2]; zs3 = zStride[3];

   yd1 = oH * oW;
   yd0 = yShape[1] * yd1;
   zDenseC = (zs3 == 1 && zs2 == iW && zs1 == iH * iW && zs0 == zC * iH * iW);
 }
 __syncthreads();

 const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
 if (zInd >= zLen) return;

 LongType b, c, ih, iw;
 if (zLen <= 0xFFFFFFFFLL) {
   uint32_t q = static_cast<uint32_t>(zInd);
   const uint32_t uiW = static_cast<uint32_t>(iW);
   const uint32_t uiH = static_cast<uint32_t>(iH);
   const uint32_t uzC = static_cast<uint32_t>(zC);
   uint32_t next = q / uiW; iw = q - next * uiW; q = next;
   next = q / uiH; ih = q - next * uiH; q = next;
   next = q / uzC; c  = q - next * uzC; b = next;
 } else {
   LongType q = zInd;
   LongType next = q / iW; iw = q - next * iW; q = next;
   next = q / iH; ih = q - next * iH; q = next;
   next = q / zC; c  = q - next * zC; b = next;
 }

 const LongType zOffset = zDenseC ? zInd : (b * zs0 + c * zs1 + ih * zs2 + iw * zs3);

 using AccT = typename simdOps::AggregateType<T>::type;
 AccT pnormFactor = static_cast<AccT>(0.);
 if (poolingMode == 2) {
   const T xVal = x[b * xs0 + c * xs1 + ih * xs2 + iw * xs3];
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
 const LongType tapPos = ih * iW + iw;

 for (LongType khFull = kH - 1; khFull >= 0; --khFull) {
   const LongType hNumerator = ih + pH - khFull * dH;
   LongType oh;
   if (sH == 1) {
     oh = hNumerator;
   } else {
     if (hNumerator % sH != 0) continue;
     oh = hNumerator / sH;
   }
   if (oh < 0 || oh >= oH) continue;

   const LongType hYOff = bcYOff + oh * ys2;
   const LongType hDenseOff = bcDenseOff + oh * oW;

   for (LongType kwFull = kW - 1; kwFull >= 0; --kwFull) {
     const LongType wNumerator = iw + pW - kwFull * dW;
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
       acc += static_cast<AccT>(y[hYOff + ow * ys3]);
     } else if (poolingMode == 1) {
       LongType hstart = oh * sH - pH;
       LongType wstart = ow * sW - pW;
       LongType hend = hstart + kHeff;
       LongType wend = wstart + kWeff;
       if (hstart < 0) hstart = (dH == 1) ? 0 : hstart + dH * ((-hstart + dH - 1) / dH);
       if (wstart < 0) wstart = (dW == 1) ? 0 : wstart + dW * ((-wstart + dW - 1) / dW);
       if (hend > iH)  hend   = (dH == 1) ? iH : hend - dH * ((hend - iH + dH - 1) / dH);
       if (wend > iW)  wend   = (dW == 1) ? iW : wend - dW * ((wend - iW + dW - 1) / dW);

       AccT val = static_cast<AccT>(y[hYOff + ow * ys3]);
       if (extraParam0 == 0)  // Exclude padding
         val /= static_cast<AccT>(helpers::poolWindowTaps(hstart, hend, dH)) *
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

 z[zOffset] = static_cast<T>(acc);
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling2dBPScanCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                       const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                       const void* vy, const LongType* yShapeInfo, void* vscratch,
                                       const LongType kH, const LongType kW, const LongType sH, const LongType sW,
                                       const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                                       const int poolingMode, const int extraParam0, const double epsilon) {
 pooling2dBPScanCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vx, xShapeInfo, vy, yShapeInfo, vscratch, kH, kW, sH, sW, pH, pW, dH, dW, poolingMode, extraParam0, epsilon);
 if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
   DebugHelper::checkGlobalErrorCode("pooling2dBPScanCudaLauncher failed");
 }
}

template <typename T>
static void pooling2dBPGatherCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                                         const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo,
                                         const void* vy, const LongType* yShapeInfo, const void* vscratch, void* vz,
                                         const LongType* zShapeInfo, const LongType kH, const LongType kW,
                                         const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                                         const LongType dH, const LongType dW, const int poolingMode,
                                         const int extraParam0) {
 pooling2dBPGatherCuda<T><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
     vx, xShapeInfo, vy, yShapeInfo, vscratch, vz, zShapeInfo, kH, kW, sH, sW, pH, pW, dH, dW, poolingMode,
     extraParam0);
 if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
   DebugHelper::checkGlobalErrorCode("pooling2dBPGatherCudaLauncher failed");
 }
}

//////////////////////////////////////////////////////////////////////////
void ConvolutionUtils::pooling2dBP(graph::Context& block, NDArray& input, NDArray& gradO,
                                  NDArray& gradI, const LongType kH, const LongType kW, const LongType sH, const LongType sW, const LongType pH,
                                  const LongType pW, const LongType dH, const LongType dW, const int poolingMode,
                                  const int extraParam0, const double epsilon) {
 dim3 scanDims = getPoolingDims(gradO.lengthOf(), gradO.rankOf());
 dim3 gatherDims = getPoolingDims(gradI.lengthOf(), gradI.rankOf());
 auto stream = block.launchContext()->getCudaStream();

 // Allocate gradI device buffer before zeroing — nullify() skips zeroing
 // when special()==nullptr (device buffer not yet allocated). On CUDA, the
 // output array may only have a host buffer at op invocation time; calling
 // nullify() first is a no-op, then prepareSpecialUse allocates uninitialised
 // device memory, and the gather kernel below runs into garbage. Fix:
 // allocate first via prepareSpecialUse, then zero the device buffer.
 NDArray::prepareSpecialUse({&gradI}, {&input, &gradO});
 // initial zeroing of gradI (must be after device buffer is allocated),
 // matching CPU native's gradI.nullify() in convolutions_pooling2dBP.cpp.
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
       input.dataType(), pooling2dBPGatherCudaLauncher,
       (gatherDims.x, gatherDims.y, gatherDims.z, stream, input.specialBuffer(), input.specialShapeInfo(),
        gradO.specialBuffer(), gradO.specialShapeInfo(), nullptr, gradI.specialBuffer(), gradI.specialShapeInfo(),
        kH, kW, sH, sW, pH, pW, dH, dW, poolingMode, extraParam0),
       SD_NUMERIC_TYPES);
 } else {
   // max/pnorm: the scan pass computes, once per gradO element, the single
   // per-window result CPU's own scatter loop would have produced (the
   // winning tap for max, the pow-sum scale for pnorm); the gather pass then
   // re-derives, for every gradInput element, the exact set of covering
   // windows in ascending (oh, ow) pooled order -- the same order CPU
   // native's serial per-(b,c) loop accumulates in -- and sums their
   // contributions into a single non-atomic store. No cross-thread write
   // ever targets the same gradI element, so there is no warp/block
   // scheduling-dependent accumulation order left to vary between runs or
   // disagree with CPU.
   //
   // Scratch is one dense slot per gradO element (bS, iC, oH, oW): INT64 for
   // max (a spatial position, not a kernel-tap-volume index, so int32's
   // "kernel volumes are always small" guarantee from the Triton/Vulkan
   // shared scratch contract does not apply here) and the op's own dtype
   // for pnorm (a scale value). Allocated the same way neighbouring CUDA
   // helpers allocate per-call temporaries -- e.g. histogramHelper's
   // `NDArray counts('c', countsShape, DataType::INT64, context);` in
   // helpers/cuda/histogram.cu -- as a stack-local NDArray bound to the
   // op's own LaunchContext, so it shares the input's workspace/device and
   // is freed automatically (NDArray destructor) when this function
   // returns; no host fallback, no raw cudaMalloc. Every slot is written
   // exactly once by the dense one-thread-per-gradO-element scan launch
   // below before the gather launch can read any of them, so (unlike
   // histogram's accumulated counts) this scratch does not need nullify().
   std::vector<sd::LongType> scratchShape = {gradO.sizeAt(0), gradO.sizeAt(1), gradO.sizeAt(2), gradO.sizeAt(3)};
   const sd::DataType scratchType =
       (poolingMode == 0) ? sd::DataType::INT64 : sd::DataTypeUtils::accumulatorType(input.dataType());
   NDArray scratch('c', scratchShape, scratchType, gradO.getContext());

   NDArray::prepareSpecialUse({&scratch}, {});
   BUILD_SINGLE_SELECTOR(
       input.dataType(), pooling2dBPScanCudaLauncher,
       (scanDims.x, scanDims.y, scanDims.z, stream, input.specialBuffer(), input.specialShapeInfo(),
        gradO.specialBuffer(), gradO.specialShapeInfo(), scratch.specialBuffer(), kH, kW, sH, sW, pH, pW, dH, dW,
        poolingMode, extraParam0, epsilon),
       SD_NUMERIC_TYPES);

   BUILD_SINGLE_SELECTOR(
       input.dataType(), pooling2dBPGatherCudaLauncher,
       (gatherDims.x, gatherDims.y, gatherDims.z, stream, input.specialBuffer(), input.specialShapeInfo(),
        gradO.specialBuffer(), gradO.specialShapeInfo(), scratch.specialBuffer(), gradI.specialBuffer(),
        gradI.specialShapeInfo(), kH, kW, sH, sW, pH, pW, dH, dW, poolingMode, extraParam0),
       SD_NUMERIC_TYPES);
   NDArray::registerSpecialUse({&scratch}, {});
 }

 NDArray::registerSpecialUse({&gradI}, {&input, &gradO});
}

}  // namespace ops
}  // namespace sd
