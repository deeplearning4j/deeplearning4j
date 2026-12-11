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

 __shared__ int rank, kDeff, kHeff, kWeff, iD, iH, iW, kProd;
 __shared__ LongType yLen, *sharedMem;
 __shared__ LongType* yShape;
 __shared__ LongType* xStride;
 __shared__ LongType* yStride;

 if (threadIdx.x == 0) {
   extern __shared__ unsigned char shmem[];
   sharedMem = reinterpret_cast<LongType*>(shmem);

   yLen = shape::length(yShapeInfo);
   rank = 5;

   kDeff = kD + (kD - 1) * (dD - 1);
   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   iD = xShapeInfo[3];
   iH = xShapeInfo[4];
   iW = xShapeInfo[5];

   kProd = kD * kH * kW;

   yShape = shape::shapeOf(yShapeInfo);
   xStride = shape::stride(xShapeInfo);
   yStride = shape::stride(yShapeInfo);
 }
 __syncthreads();

 const LongType yInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 if (yInd >= yLen) return;

 auto coords = sharedMem + threadIdx.x * rank;

 INDEX2COORDS(yInd, rank, yShape, coords);

 LongType yOffset;
 COORDS2INDEX(rank, yStride, coords, yOffset);

 int dstart = coords[2] * sD - pD;
 int hstart = coords[3] * sH - pH;
 int wstart = coords[4] * sW - pW;
 int dend = dstart + kDeff;
 int hend = hstart + kHeff;
 int wend = wstart + kWeff;

 if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
 if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
 if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
 if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
 if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
 if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

 if (poolingMode == 0) {
   /*** max: ADR 0181 rule 5 / ADR 0182 (the same WindowMaxFold as the CPU kernels): ascending taps, the first
        in-range tap seeds the fold, the first NaN wins, a tie keeps the first tap. The winner is recorded as its
        input position; a window with no in-range tap records -1, which no element matches, so it routes no gradient. ***/
   helpers::WindowMaxFold<T> fold;
   for (coords[2] = dstart; coords[2] < dend; coords[2] += dD) {
     for (coords[3] = hstart; coords[3] < hend; coords[3] += dH) {
       for (coords[4] = wstart; coords[4] < wend; coords[4] += dW) {
         LongType xOffset;
         COORDS2INDEX(rank, xStride, coords, xOffset);
         fold.offer(x[xOffset], coords[2] * (static_cast<LongType>(iH) * iW) + coords[3] * iW + coords[4]);
       }
     }
   }
   LongType* scratchArgmax = reinterpret_cast<LongType*>(vscratch);
   scratchArgmax[yInd] = fold.index;
 } else {
   /*** pnorm: the one per-window scale CPU computes before its scatter loop.
        The power-sum accumulates in AccT (AggregateType<T>) so the per-tap
        pow() terms cannot wrap the storage width before the single final
        cast back to T when the scale is written to the scratch buffer. ***/
   using AccT = typename simdOps::AggregateType<T>::type;
   AccT sum = static_cast<AccT>(0.);
   for (coords[2] = dstart; coords[2] < dend; coords[2] += dD)
     for (coords[3] = hstart; coords[3] < hend; coords[3] += dH)
       for (coords[4] = wstart; coords[4] < wend; coords[4] += dW) {
         LongType xOffset;
         COORDS2INDEX(rank, xStride, coords, xOffset);
         sum += math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(math::sd_abs<T, T>(x[xOffset])), static_cast<AccT>(extraParam0));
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

 __shared__ int rank, kDeff, kHeff, kWeff, iD, iH, iW, oD, oH, oW, kProd;
 __shared__ LongType zLen, *sharedMem;
 __shared__ LongType* xStride;
 __shared__ LongType* yShape;
 __shared__ LongType* yStride;
 __shared__ LongType* zShape;
 __shared__ LongType* zStride;
 __shared__ LongType yDenseStride[5];

 if (threadIdx.x == 0) {
   extern __shared__ unsigned char shmem[];
   sharedMem = reinterpret_cast<LongType*>(shmem);

   zLen = shape::length(zShapeInfo);
   rank = 5;

   kDeff = kD + (kD - 1) * (dD - 1);
   kHeff = kH + (kH - 1) * (dH - 1);
   kWeff = kW + (kW - 1) * (dW - 1);

   iD = zShapeInfo[3];
   iH = zShapeInfo[4];
   iW = zShapeInfo[5];
   oD = yShapeInfo[3];
   oH = yShapeInfo[4];
   oW = yShapeInfo[5];

   kProd = kD * kH * kW;

   xStride = shape::stride(xShapeInfo);
   yShape = shape::shapeOf(yShapeInfo);
   yStride = shape::stride(yShapeInfo);
   zShape = shape::shapeOf(zShapeInfo);
   zStride = shape::stride(zShapeInfo);

   // Dense (C-contiguous) strides implied by yShape's own dimension sizes --
   // used only to address the pass-1 scratch buffer with the same canonical
   // row-major numbering INDEX2COORDS/COORDS2INDEX already impose on the
   // scan kernel's own yInd loop variable, independent of gradO's actual
   // (possibly non-contiguous) memory strides.
   yDenseStride[4] = 1;
   yDenseStride[3] = yShape[4];
   yDenseStride[2] = yDenseStride[3] * yShape[3];
   yDenseStride[1] = yDenseStride[2] * yShape[2];
   yDenseStride[0] = yDenseStride[1] * yShape[1];
 }
 __syncthreads();

 const LongType zInd = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

 if (zInd >= zLen) return;

 auto coords = sharedMem + threadIdx.x * rank;

 INDEX2COORDS(zInd, rank, zShape, coords);

 LongType zOffset;
 COORDS2INDEX(rank, zStride, coords, zOffset);

 const LongType posD = coords[2];
 const LongType posH = coords[3];
 const LongType posW = coords[4];

 T xVal = static_cast<T>(0.);
 if (poolingMode == 2) {
   LongType xOffset;
   COORDS2INDEX(rank, xStride, coords, xOffset);
   xVal = x[xOffset];
 }

 // Every covering window's contribution is summed in AccT = AggregateType<T> (float for HALF/BFLOAT16, a 32-bit integer for
 // the 8/16-bit integer types, T itself for FLOAT/DOUBLE/INT32/INT64/UINT32/UINT64) and cast to T once, at the store below.
 // The max and p-norm addends are still computed in T and widened exactly; the avg addend is formed in AccT below.
 using AccT = typename simdOps::AggregateType<T>::type;
 AccT acc = static_cast<AccT>(0.);

 for (LongType kdFull = kD - 1; kdFull >= 0; --kdFull) {
   const LongType dNumerator = posD + pD - kdFull * dD;
   if (dNumerator % sD != 0) continue;
   const LongType od = dNumerator / sD;
   if (od < 0 || od >= oD) continue;

   for (LongType khFull = kH - 1; khFull >= 0; --khFull) {
     const LongType hNumerator = posH + pH - khFull * dH;
     if (hNumerator % sH != 0) continue;
     const LongType oh = hNumerator / sH;
     if (oh < 0 || oh >= oH) continue;

     for (LongType kwFull = kW - 1; kwFull >= 0; --kwFull) {
       const LongType wNumerator = posW + pW - kwFull * dW;
       if (wNumerator % sW != 0) continue;
       const LongType ow = wNumerator / sW;
       if (ow < 0 || ow >= oW) continue;

       // coords[0]/coords[1] (b, c) were set by INDEX2COORDS above and are
       // never touched again; only the spatial slots move to this
       // candidate window.
       coords[2] = od;
       coords[3] = oh;
       coords[4] = ow;
       LongType yOffset;
       COORDS2INDEX(rank, yStride, coords, yOffset);

       if (poolingMode == 0) {
         /*** max: this window's gradient routes here iff this tap was its
              recorded winner ***/
         LongType densePos;
         COORDS2INDEX(rank, yDenseStride, coords, densePos);
         const LongType* scratchArgmax = reinterpret_cast<const LongType*>(vscratch);
         if (scratchArgmax[densePos] != posD * (static_cast<LongType>(iH) * iW) + posH * iW + posW) continue;
         acc += static_cast<AccT>(y[yOffset]);
       } else if (poolingMode == 1) {
         /*** avg: pure function of gradO + window geometry, no scratch
              needed. Divisor uses dD/dH/dW directly rather than CPU's
              stride-scaled (Xend-Xstart)/gIStepN -- both are the same
              ratio with a common stride factor that cancels exactly in
              double arithmetic, so this is bit-identical to CPU's result
              while avoiding any dependency on gradI's own strides inside
              this kernel. ***/
         LongType dstart = od * sD - pD;
         LongType hstart = oh * sH - pH;
         LongType wstart = ow * sW - pW;
         LongType dend = dstart + kDeff;
         LongType hend = hstart + kHeff;
         LongType wend = wstart + kWeff;
         if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
         if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
         if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
         if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
         if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
         if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

         // Addend in AccT: AccT(gradO) / AccT(divisor), the divisor exact in AccT; same value as the CPU path
         // (convolutions_pooling3dBP.cpp) and the reference gather (PoolingTemplates.h).
         AccT val = static_cast<AccT>(y[yOffset]);
         if (extraParam0 == 0)  // Exclude padding
           val /= math::sd_ceil<double, AccT>(static_cast<double>(dend - dstart) / static_cast<double>(dD)) *
                  math::sd_ceil<double, AccT>(static_cast<double>(hend - hstart) / static_cast<double>(dH)) *
                  math::sd_ceil<double, AccT>(static_cast<double>(wend - wstart) / static_cast<double>(dW));
         else if (extraParam0 == 1)  // Include padding
           val /= static_cast<AccT>(kProd);
         // extraParam0 not in {0,1}: no division, same as CPU native.
         acc += val;
       } else {
         /*** pnorm: scale was computed once per window by the scan pass;
              this element's own x value is the same for every covering
              window. ***/
         LongType densePos;
         COORDS2INDEX(rank, yDenseStride, coords, densePos);
         if (xVal == static_cast<T>(0)) continue;
         const AccT* scratchScale = reinterpret_cast<const AccT*>(vscratch);
         const AccT scale = scratchScale[densePos];
         const AccT absX = static_cast<AccT>(math::sd_abs<T, T>(xVal));
         acc += scale * math::sd_pow<AccT, AccT, AccT>(absX, static_cast<AccT>(extraParam0 - 1)) *
                static_cast<AccT>(math::sd_sgn<T, T>(xVal));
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
