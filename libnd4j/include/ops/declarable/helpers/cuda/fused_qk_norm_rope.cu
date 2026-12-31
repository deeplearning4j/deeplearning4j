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
// Fused per-head RMSNorm + RoPE -- CUDA implementation (contract: helpers/fused_qk_norm_rope.h).
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_fused_qk_norm_rope)
#include <algorithm>
#include <cuda_runtime.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <array/NDArray.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/fused_qk_norm_rope.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/cuda/rms_norm_launch.cuh>
#include <ops/op_types.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// One block per [batch, seq, head] row on a grid-stride loop, the block width the RMS
// row block resolves to (rms_norm_launch.cuh): the row's sum of squares folds in the
// rms_norm tree and each element is rms_norm's stored value, which fused_rope's rotation
// then reads -- the composition fused_rope(rms_norm(x)) with no global round trip.
// `position` (any integer or floating type; a floating value truncates) is read on the
// device, so the kernel stays capture-safe; without it the start is positionOffset.
template <typename T, typename G>
using QkNormAccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, T>::type>::type;

template <typename T, typename G, typename P>
SD_KERNEL void fusedQkNormRopeKernel(const T* x, const G* g, T* z, const P* position, LongType positionOffset,
                                     LongType posBatchStride,
                                     const LongType* xInfo, const LongType* zInfo, LongType gs, LongType rows,
                                     LongType seqLen, LongType heads, LongType headDim, LongType rotaryDims,
                                     int ropeType, double epsilon, double freqBase, double freqScale,
                                     bool useSharedX, bool xDenseC, bool zDenseC) {
  // rms_norm's accumulator (rms_norm.cu rmsNormKernel with Z = T): FLOAT32 unless T or gamma is DOUBLE.
  using NormAccT = QkNormAccT<T, G>;
  // fused_rope's accumulator over its T input (fused_llm_ops.cu fusedRoPEKernel): FLOAT32 unless T is DOUBLE.
  using RopeAccT = typename simdOps::AggregateType<T>::type;
  extern __shared__ double qkNormRopeShared[];
  NormAccT* scratch = reinterpret_cast<NormAccT*>(qkNormRopeShared);
  NormAccT* xSmem = scratch + (blockDim.x >> 5);
  __shared__ NormAccT inv;
  const LongType xs = xDenseC ? 1 : shape::stride(xInfo)[3];
  const LongType zs = zDenseC ? 1 : shape::stride(zInfo)[3];
  const LongType halfRotate = rotaryDims / 2;
  const RopeAccT base = static_cast<RopeAccT>(freqBase), scale = static_cast<RopeAccT>(freqScale);
  const RopeAccT width = static_cast<RopeAccT>(rotaryDims);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const bool singlePassHead = (headDim <= static_cast<LongType>(blockDim.x));
  const bool doPair = singlePassHead && (tid < halfRotate);
  const bool doTail = singlePassHead && (tid >= rotaryDims && tid < headDim);
  const LongType pairFirst = ropeType == 1 ? 2 * tid : tid;
  const LongType pairSecond = ropeType == 1 ? 2 * tid + 1 : tid + halfRotate;
  // Hoist per-thread RoPE inverse frequency and gamma weights outside the grid-stride loop:
  // avoids calling powf() on every (seq, head) row while preserving exact scalar arithmetic.
  const RopeAccT myInvFreq = doPair
      ? ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(tid), width)
      : static_cast<RopeAccT>(0);
  const NormAccT myGFirst = doPair ? static_cast<NormAccT>(g[pairFirst * gs]) : static_cast<NormAccT>(0);
  const NormAccT myGSecond = doPair ? static_cast<NormAccT>(g[pairSecond * gs]) : static_cast<NormAccT>(0);
  const NormAccT myGTail = doTail ? static_cast<NormAccT>(g[tid * gs]) : static_cast<NormAccT>(0);

  auto evalSinCos = [](RopeAccT theta, RopeAccT& cosOut, RopeAccT& sinOut) {
    if constexpr (std::is_same<RopeAccT, float>::value) {
      sincosf(theta, &sinOut, &cosOut);
    } else {
      cosOut = math::sd_cos<RopeAccT, RopeAccT>(theta);
      sinOut = math::sd_sin<RopeAccT, RopeAccT>(theta);
    }
  };

  for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
    const LongType xo = row == 0 ? 0 : (xDenseC ? row * headDim : rmsRowOffset(row, xInfo));
    const LongType zo = row == 0 ? 0 : (zDenseC ? row * headDim : rmsRowOffset(row, zInfo));
    NormAccT myVal = 0;
    NormAccT sumSq = 0;
    if (singlePassHead) {
      if (tid < headDim) {
        myVal = static_cast<NormAccT>(x[xo + tid * xs]);
        // Only rotary elements need SMEM exchange; the unrotated tail stays in register myVal.
        if (useSharedX && tid < rotaryDims) xSmem[tid] = myVal;
        sumSq = myVal * myVal;
      }
    } else {
      for (LongType i = tid; i < headDim; i += blockDim.x) {
        const NormAccT v = static_cast<NormAccT>(x[xo + i * xs]);
        if (useSharedX) xSmem[i] = v;
        sumSq += v * v;
      }
    }
    const NormAccT total = sd::device::blockReduceSum(sumSq, scratch);
    if (threadIdx.x == 0)
      inv = NormAccT(1) / math::sd_sqrt<NormAccT, NormAccT>(total / NormAccT(headDim) + NormAccT(epsilon));
    __syncthreads();
    const NormAccT invVal = inv;

    const LongType bs = row / heads;
    const LongType b = bs / seqLen;
    const LongType s = bs - b * seqLen;
    const LongType start = position != nullptr ? static_cast<LongType>(position[b * posBatchStride]) : positionOffset;
    const RopeAccT pos = static_cast<RopeAccT>(start + s);
    if (singlePassHead) {
      // Execute rotated pairs (tid < halfRotate) and unrotated tail (tid >= rotaryDims)
      // in parallel so tail threads don't wait for warp 0's sincosf.
      if (doPair) {
        const RopeAccT theta = pos * myInvFreq;
        const NormAccT xFirst = useSharedX ? xSmem[pairFirst] : static_cast<NormAccT>(x[xo + pairFirst * xs]);
        const NormAccT xSecond = useSharedX ? xSmem[pairSecond] : static_cast<NormAccT>(x[xo + pairSecond * xs]);
        const T a = static_cast<T>(xFirst * invVal * myGFirst);
        const T b = static_cast<T>(xSecond * invVal * myGSecond);
        RopeAccT cosVal, sinVal, outFirst, outSecond;
        evalSinCos(theta, cosVal, sinVal);
        ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(a), static_cast<RopeAccT>(b), cosVal, sinVal,
                                 outFirst, outSecond);
        z[zo + pairFirst * zs] = static_cast<T>(outFirst);
        z[zo + pairSecond * zs] = static_cast<T>(outSecond);
      } else if (doTail) {
        z[zo + tid * zs] = static_cast<T>(myVal * invVal * myGTail);
      }
    } else {
      for (LongType p = tid; p < halfRotate; p += blockDim.x) {
        const RopeAccT theta = pos * ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(p), width);
        const LongType first = ropeType == 1 ? 2 * p : p;
        const LongType second = ropeType == 1 ? 2 * p + 1 : p + halfRotate;
        // rms_norm's output elements x * inv * gamma, stored in T, are fused_rope's inputs.
        const NormAccT xFirst = useSharedX ? xSmem[first] : static_cast<NormAccT>(x[xo + first * xs]);
        const NormAccT xSecond = useSharedX ? xSmem[second] : static_cast<NormAccT>(x[xo + second * xs]);
        const T a = static_cast<T>(xFirst * invVal * static_cast<NormAccT>(g[first * gs]));
        const T b = static_cast<T>(xSecond * invVal * static_cast<NormAccT>(g[second * gs]));
        RopeAccT cosVal, sinVal, outFirst, outSecond;
        evalSinCos(theta, cosVal, sinVal);
        ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(a), static_cast<RopeAccT>(b), cosVal, sinVal,
                                 outFirst, outSecond);
        z[zo + first * zs] = static_cast<T>(outFirst);
        z[zo + second * zs] = static_cast<T>(outSecond);
      }
      // fused_rope copies the unrotated tail of its input: rms_norm's stored values.
      for (LongType i = rotaryDims + tid; i < headDim; i += blockDim.x) {
        const NormAccT xTail = useSharedX ? xSmem[i] : static_cast<NormAccT>(x[xo + i * xs]);
        z[zo + i * zs] = static_cast<T>(xTail * invVal * static_cast<NormAccT>(g[i * gs]));
      }
    }
    // Shared inv/scratch/xSmem must not be reused until every lane finishes.
    if (row + gridDim.x < rows) __syncthreads();
  }
}

static SD_INLINE unsigned int fusedQkNormRopeGridCap(LaunchContext* context) {
  const dim3 qkDims = getLaunchDims("fused_qk_norm_rope");
  const RmsDeviceLimits& limits = rmsGetDeviceLimits(context->getDeviceID());
  if (qkDims.x == 0 || qkDims.x > static_cast<unsigned int>(limits.maxGridX)) {
    throw std::invalid_argument("fused_qk_norm_rope: invalid grid dimension");
  }
  return qkDims.x;
}

template <typename T, typename G, typename P>
static void launchFusedQkNormRope(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* position,
                                  NDArray* output, LongType positionOffset, int ropeType, LongType rotaryDims,
                                  double epsilon, double freqBase, double freqScale) {
  using AccT = QkNormAccT<T, G>;
  const LongType seqLen = input->sizeAt(1), heads = input->sizeAt(2), headDim = input->sizeAt(3);
  const LongType rows = input->sizeAt(0) * seqLen * heads;
  const dim3 dims = rmsLaunchDims(context, headDim);
  const unsigned int gridCap = fusedQkNormRopeGridCap(context);
  const size_t reduceShared = (dims.y / RMS_WARP_SIZE) * sizeof(AccT);
  const size_t sharedWithX = reduceShared + static_cast<size_t>(headDim) * sizeof(AccT);
  const bool useSharedX = (headDim <= 256) && (sharedWithX <= rmsSharedMemoryPerBlock(context));
  const size_t shared = useSharedX ? sharedWithX : reduceShared;
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(rows, gridCap));
  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool zDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC();
  const LongType batch = input->sizeAt(0);
  const LongType posBatchStride =
      (position != nullptr && position->lengthOf() > 1 && position->lengthOf() >= batch) ? position->strideAt(0) : 0;
  auto* stream = context->getCudaStream();
  fusedQkNormRopeKernel<T, G, P><<<blocks, dims.y, shared, *stream>>>(
      static_cast<const T*>(input->specialBuffer()), static_cast<const G*>(gamma->specialBuffer()),
      static_cast<T*>(output->specialBuffer()),
      position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset, posBatchStride,
      input->specialShapeInfo(), output->specialShapeInfo(), gamma->strideAt(0), rows, seqLen, heads, headDim,
      rotaryDims, ropeType, epsilon, freqBase, freqScale, useSharedX, xDenseC, zDenseC);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("fusedQkNormRopeKernel failed");
  }
}

// Single-launch fused Q + K RMSNorm + RoPE kernel: runs all Q rows [0, rowsQ) and all
// K rows [rowsQ, rowsQ + rowsK) in parallel across SMs in one kernel launch with direct
// 4D stride offset calculation (zero global shapeInfo loads, exact rmsNormRowBlock sumSq tree).
template <typename T, typename G, typename P>
SD_KERNEL void fusedQkNormRopePairKernel(
    const T* __restrict__ qIn, const G* __restrict__ gQ, T* __restrict__ qOut,
    const T* __restrict__ kIn, const G* __restrict__ gK, T* __restrict__ kOut,
    const P* __restrict__ position, LongType positionOffset, LongType posBatchStride,
    LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType qoS0, LongType qoS1, LongType qoS2, LongType qoS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType koS0, LongType koS1, LongType koS2, LongType koS3,
    LongType gQs, LongType gKs,
    LongType seqLen, LongType qHeads, LongType kHeads, LongType rowsQ, LongType totalRows,
    LongType headDim, LongType rotaryDims, int ropeType,
    double epsilon, double freqBase, double freqScale, bool useSharedX) {
  using NormAccT = QkNormAccT<T, G>;
  using RopeAccT = typename simdOps::AggregateType<T>::type;
  extern __shared__ double qkNormRopeShared[];
  NormAccT* scratch = reinterpret_cast<NormAccT*>(qkNormRopeShared);
  NormAccT* xSmem = scratch + (blockDim.x >> 5);
  __shared__ NormAccT inv;
  const LongType halfRotate = rotaryDims / 2;
  const RopeAccT base = static_cast<RopeAccT>(freqBase), scale = static_cast<RopeAccT>(freqScale);
  const RopeAccT width = static_cast<RopeAccT>(rotaryDims);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const bool singlePassHead = (headDim <= static_cast<LongType>(blockDim.x));
  const bool doPair = singlePassHead && (tid < halfRotate);
  const bool doTail = singlePassHead && (tid >= rotaryDims && tid < headDim);
  const LongType pairFirst = ropeType == 1 ? 2 * tid : tid;
  const LongType pairSecond = ropeType == 1 ? 2 * tid + 1 : tid + halfRotate;
  const RopeAccT myInvFreq = doPair
      ? ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(tid), width)
      : static_cast<RopeAccT>(0);
  const NormAccT gQFirst = doPair ? static_cast<NormAccT>(gQ[pairFirst * gQs]) : static_cast<NormAccT>(0);
  const NormAccT gQSecond = doPair ? static_cast<NormAccT>(gQ[pairSecond * gQs]) : static_cast<NormAccT>(0);
  const NormAccT gQTail = doTail ? static_cast<NormAccT>(gQ[tid * gQs]) : static_cast<NormAccT>(0);
  const NormAccT gKFirst = doPair ? static_cast<NormAccT>(gK[pairFirst * gKs]) : static_cast<NormAccT>(0);
  const NormAccT gKSecond = doPair ? static_cast<NormAccT>(gK[pairSecond * gKs]) : static_cast<NormAccT>(0);
  const NormAccT gKTail = doTail ? static_cast<NormAccT>(gK[tid * gKs]) : static_cast<NormAccT>(0);

  auto evalSinCos = [](RopeAccT theta, RopeAccT& cosOut, RopeAccT& sinOut) {
    if constexpr (std::is_same<RopeAccT, float>::value) {
      sincosf(theta, &sinOut, &cosOut);
    } else {
      cosOut = math::sd_cos<RopeAccT, RopeAccT>(theta);
      sinOut = math::sd_sin<RopeAccT, RopeAccT>(theta);
    }
  };

  for (LongType idx = blockIdx.x; idx < totalRows; idx += gridDim.x) {
    const bool isKey = idx >= rowsQ;
    const LongType row = isKey ? (idx - rowsQ) : idx;
    const LongType heads = isKey ? kHeads : qHeads;
    const LongType h = row % heads;
    const LongType bs = row / heads;
    const LongType s = bs % seqLen;
    const LongType b = bs / seqLen;
    const T* __restrict__ x = isKey ? kIn : qIn;
    const G* __restrict__ g = isKey ? gK : gQ;
    T* __restrict__ z = isKey ? kOut : qOut;
    const LongType xo = isKey ? (b * kS0 + s * kS1 + h * kS2) : (b * qS0 + s * qS1 + h * qS2);
    const LongType zo = isKey ? (b * koS0 + s * koS1 + h * koS2) : (b * qoS0 + s * qoS1 + h * qoS2);
    const LongType xs = isKey ? kS3 : qS3;
    const LongType zs = isKey ? koS3 : qoS3;
    const LongType gs = isKey ? gKs : gQs;

    NormAccT myVal = 0;
    NormAccT sumSq = 0;
    if (singlePassHead) {
      if (tid < headDim) {
        myVal = static_cast<NormAccT>(x[xo + tid * xs]);
        if (useSharedX && tid < rotaryDims) xSmem[tid] = myVal;
        sumSq = myVal * myVal;
      }
    } else {
      for (LongType i = tid; i < headDim; i += blockDim.x) {
        const NormAccT v = static_cast<NormAccT>(x[xo + i * xs]);
        if (useSharedX) xSmem[i] = v;
        sumSq += v * v;
      }
    }
    const NormAccT total = sd::device::blockReduceSum(sumSq, scratch);
    if (threadIdx.x == 0)
      inv = NormAccT(1) / math::sd_sqrt<NormAccT, NormAccT>(total / NormAccT(headDim) + NormAccT(epsilon));
    __syncthreads();
    const NormAccT invVal = inv;

    const LongType start = position != nullptr ? static_cast<LongType>(position[b * posBatchStride]) : positionOffset;
    const RopeAccT pos = static_cast<RopeAccT>(start + s);
    if (singlePassHead) {
      if (doPair) {
        const RopeAccT theta = pos * myInvFreq;
        const NormAccT xFirst = useSharedX ? xSmem[pairFirst] : static_cast<NormAccT>(x[xo + pairFirst * xs]);
        const NormAccT xSecond = useSharedX ? xSmem[pairSecond] : static_cast<NormAccT>(x[xo + pairSecond * xs]);
        const NormAccT gFirst = isKey ? gKFirst : gQFirst;
        const NormAccT gSecond = isKey ? gKSecond : gQSecond;
        const T a = static_cast<T>(xFirst * invVal * gFirst);
        const T bVal = static_cast<T>(xSecond * invVal * gSecond);
        RopeAccT cosVal, sinVal, outFirst, outSecond;
        evalSinCos(theta, cosVal, sinVal);
        ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(a), static_cast<RopeAccT>(bVal), cosVal, sinVal,
                                 outFirst, outSecond);
        z[zo + pairFirst * zs] = static_cast<T>(outFirst);
        z[zo + pairSecond * zs] = static_cast<T>(outSecond);
      } else if (doTail) {
        const NormAccT gTail = isKey ? gKTail : gQTail;
        z[zo + tid * zs] = static_cast<T>(myVal * invVal * gTail);
      }
    } else {
      for (LongType p = tid; p < halfRotate; p += blockDim.x) {
        const RopeAccT theta = pos * ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(p), width);
        const LongType first = ropeType == 1 ? 2 * p : p;
        const LongType second = ropeType == 1 ? 2 * p + 1 : p + halfRotate;
        const NormAccT xFirst = useSharedX ? xSmem[first] : static_cast<NormAccT>(x[xo + first * xs]);
        const NormAccT xSecond = useSharedX ? xSmem[second] : static_cast<NormAccT>(x[xo + second * xs]);
        const T a = static_cast<T>(xFirst * invVal * static_cast<NormAccT>(g[first * gs]));
        const T bVal = static_cast<T>(xSecond * invVal * static_cast<NormAccT>(g[second * gs]));
        RopeAccT cosVal, sinVal, outFirst, outSecond;
        evalSinCos(theta, cosVal, sinVal);
        ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(a), static_cast<RopeAccT>(bVal), cosVal, sinVal,
                                 outFirst, outSecond);
        z[zo + first * zs] = static_cast<T>(outFirst);
        z[zo + second * zs] = static_cast<T>(outSecond);
      }
      for (LongType i = rotaryDims + tid; i < headDim; i += blockDim.x) {
        const NormAccT xTail = useSharedX ? xSmem[i] : static_cast<NormAccT>(x[xo + i * xs]);
        z[zo + i * zs] = static_cast<T>(xTail * invVal * static_cast<NormAccT>(g[i * gs]));
      }
    }
    if (idx + gridDim.x < totalRows) __syncthreads();
  }
}

// Bit-exact 0-barrier 1-warp-per-head NeoX fused_qk_norm_rope pair kernel for headDim <= 256,
// contiguous last dimension, and rotaryDims a multiple of 64 (covers headDim=64/128/256 full &
// partial NeoX RoPE in Muse/Qwen/Gemma/Llama). Each warp holds a full head in registers (4 or 8
// elements/lane), folds sumSq in the exact device::blockReduceSum 8-warp tree order, pairs
// (v[ps], v[ps + halfSlices]) directly in-register with zero shared memory and zero __syncthreads(),
// and reuses sincosf(pos * invFreq) across up to 8 heads of the same token position during prefill.
template <typename T, typename AccT>
SD_DEVICE SD_INLINE T qkNormRoundToT(AccT v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<AccT, float>::value) {
#if defined(HAS_BFLOAT16)
    if constexpr (std::is_same<T, bfloat16>::value) {
      uint16_t raw;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(raw) : "f"(v));
      T out;
      memcpy(&out, &raw, sizeof(raw));
      return out;
    }
#endif
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<T, float16>::value) {
      uint16_t raw;
      asm("cvt.rn.f16.f32 %0, %1;" : "=h"(raw) : "f"(v));
      T out;
      memcpy(&out, &raw, sizeof(raw));
      return out;
    }
#endif
  }
#endif
  return static_cast<T>(v);
}

template <typename T, typename G, typename P, int MAX_SLICES, bool SINGLE_WARP = false>
SD_KERNEL __launch_bounds__(SINGLE_WARP ? 32 : 256, SINGLE_WARP ? 8 : 3) void fusedQkNormRopePairWarpKernel(
    const T* qIn, const G* __restrict__ gQ, T* qOut,
    const T* kIn, const G* __restrict__ gK, T* kOut,
    const P* __restrict__ position, LongType positionOffset, LongType posBatchStride,
    LongType qS0, LongType qS1, LongType qS2,
    LongType qoS0, LongType qoS1, LongType qoS2,
    LongType kS0, LongType kS1, LongType kS2,
    LongType koS0, LongType koS1, LongType koS2,
    LongType gQs, LongType gKs,
    LongType seqLen, LongType qHeads, LongType kHeads,
    LongType totalTokens, LongType headDim, int halfSlices, LongType headsPerChunk,
    double epsilon, double freqBase, double freqScale) {
  using NormAccT = QkNormAccT<T, G>;
  using RopeAccT = typename simdOps::AggregateType<T>::type;
  constexpr int MAX_HALF = MAX_SLICES / 2;
  constexpr int kHeadElems = MAX_SLICES * 32;
  constexpr int kHalfElems = MAX_HALF * 32;
  constexpr bool kVecHalf2 = (sizeof(T) == 2) && (MAX_SLICES == 4 || MAX_SLICES == 8);
  constexpr int kVecU4Count = kVecHalf2 ? ((MAX_SLICES == 8) ? 32 : 16) : 1;
  constexpr int kWarpSlots = SINGLE_WARP ? 1 : 8;
  __shared__ alignas(16) uint4 sHeadBuf[kWarpSlots][kVecU4Count];
  __shared__ NormAccT sGQ[SINGLE_WARP ? 1 : kHeadElems];
  __shared__ NormAccT sGK[SINGLE_WARP ? 1 : kHeadElems];
  __shared__ RopeAccT sInvFreq[SINGLE_WARP ? 1 : kHalfElems];

  const int lane = static_cast<int>(threadIdx.x & 31u);
  const unsigned int warpInBlock = SINGLE_WARP ? 0u : (threadIdx.x >> 5);
  const unsigned int warpsPerBlock = SINGLE_WARP ? 1u : (blockDim.x >> 5);
  const LongType globalWarp = static_cast<LongType>(blockIdx.x) * warpsPerBlock + warpInBlock;
  const LongType totalWarps = static_cast<LongType>(gridDim.x) * warpsPerBlock;
  uint4* sWarpU4 = sHeadBuf[warpInBlock];
  T* sWarpT = reinterpret_cast<T*>(sWarpU4);

  const RopeAccT base = static_cast<RopeAccT>(freqBase);
  const RopeAccT scale = static_cast<RopeAccT>(freqScale);
  const RopeAccT width = static_cast<RopeAccT>(halfSlices * 64);

  if constexpr (!SINGLE_WARP) {
    // Stage CTA-invariant gammas and inverse frequencies once per block in SMEM instead of holding
    // 20 live registers/thread (gQReg[8]+gKReg[8]+invFreq[4]), eliminating local stack spills.
    for (int c = static_cast<int>(threadIdx.x); c < kHeadElems; c += static_cast<int>(blockDim.x)) {
      sGQ[c] = (c < headDim) ? static_cast<NormAccT>(gQ[static_cast<LongType>(c) * gQs]) : NormAccT(0);
      sGK[c] = (c < headDim) ? static_cast<NormAccT>(gK[static_cast<LongType>(c) * gKs]) : NormAccT(0);
    }
    const int rotHalfDim = halfSlices * 32;
    for (int p = static_cast<int>(threadIdx.x); p < kHalfElems; p += static_cast<int>(blockDim.x)) {
      sInvFreq[p] = (p < rotHalfDim)
          ? ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(p), width)
          : RopeAccT(0);
    }
    __syncthreads();
  }

  auto evalSinCos = [](RopeAccT theta, RopeAccT& cosOut, RopeAccT& sinOut) {
    if constexpr (std::is_same<RopeAccT, float>::value) {
      float sTmp, cTmp;
      sincosf(theta, &sTmp, &cTmp);
      sinOut = sTmp;
      cosOut = cTmp;
    } else {
      cosOut = math::sd_cos<RopeAccT, RopeAccT>(theta);
      sinOut = math::sd_sin<RopeAccT, RopeAccT>(theta);
    }
  };

  const LongType totalHeads = qHeads + kHeads;
  const LongType chunksPerToken = (totalHeads + headsPerChunk - 1) / headsPerChunk;
  const LongType totalWork = totalTokens * chunksPerToken;

  for (LongType work = globalWarp; work < totalWork; work += totalWarps) {
    const LongType bs = work / chunksPerToken;
    const LongType chunk = work - bs * chunksPerToken;
    const LongType b = bs / seqLen;
    const LongType s = bs - b * seqLen;
    const LongType start = position != nullptr ? static_cast<LongType>(position[b * posBatchStride]) : positionOffset;
    const RopeAccT pos = static_cast<RopeAccT>(start + s);

    RopeAccT cosReg[MAX_HALF];
    RopeAccT sinReg[MAX_HALF];
#pragma unroll
    for (int ps = 0; ps < MAX_HALF; ++ps) {
      if (ps < halfSlices) {
        const RopeAccT invF = SINGLE_WARP
            ? ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(ps * 32 + lane), width)
            : sInvFreq[ps * 32 + lane];
        RopeAccT cVal, sVal;
        evalSinCos(pos * invF, cVal, sVal);
        cosReg[ps] = cVal;
        sinReg[ps] = sVal;
      } else {
        cosReg[ps] = RopeAccT(1);
        sinReg[ps] = RopeAccT(0);
      }
    }

    const LongType hStart = chunk * headsPerChunk;
    const LongType hEnd = (hStart + headsPerChunk < totalHeads) ? (hStart + headsPerChunk) : totalHeads;

    for (LongType hh = hStart; hh < hEnd; ++hh) {
      const bool isKey = hh >= qHeads;
      const LongType h = isKey ? (hh - qHeads) : hh;
      const T* xRow = isKey
          ? (kIn + b * kS0 + s * kS1 + h * kS2)
          : (qIn + b * qS0 + s * qS1 + h * qS2);
      T* zRow = isKey
          ? (kOut + b * koS0 + s * koS1 + h * koS2)
          : (qOut + b * qoS0 + s * qoS1 + h * qoS2);
      const NormAccT* sG = isKey ? sGK : sGQ;
      const G* gDirect = isKey ? gK : gQ;
      const LongType gDirectStride = isKey ? gKs : gQs;
      auto loadGamma = [&](int c) -> NormAccT {
        if constexpr (SINGLE_WARP) {
          return static_cast<NormAccT>(gDirect[static_cast<LongType>(c) * gDirectStride]);
        } else {
          return sG[c];
        }
      };

      const bool useVec128 = kVecHalf2 && (headDim == MAX_SLICES * 32) &&
                             ((reinterpret_cast<uintptr_t>(xRow) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(zRow) & 15u) == 0u);
      const bool streamPrefill = (!SINGLE_WARP) && (totalTokens >= 64);
      if constexpr (kVecHalf2) {
        if (useVec128) {
          const uint4* xU4 = reinterpret_cast<const uint4*>(xRow + (lane << 3));
          if constexpr (MAX_SLICES == 8) {
            sWarpU4[lane] = streamPrefill ? __ldcs(xU4) : __ldg(xU4);
          } else {
            if (lane < 16) sWarpU4[lane] = streamPrefill ? __ldcs(xU4) : __ldg(xU4);
          }
          __syncwarp();
        }
      }
      const T* inSrc = useVec128 ? sWarpT : xRow;
      T* outDst = useVec128 ? sWarpT : zRow;

      NormAccT w[MAX_SLICES];
#pragma unroll
      for (int sl = 0; sl < MAX_SLICES; ++sl) {
        const int c = sl * 32 + lane;
        const NormAccT v = (useVec128 || c < headDim) ? static_cast<NormAccT>(inSrc[c]) : NormAccT(0);
        w[sl] = v * v;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int sl = 0; sl < MAX_SLICES; ++sl) {
          w[sl] += __shfl_down_sync(0xffffffffu, w[sl], offset);
        }
      }

      NormAccT invVal = NormAccT(0);
      if (lane == 0) {
        NormAccT total;
        if constexpr (MAX_SLICES == 4) {
          total = (w[0] + w[2]) + (w[1] + w[3]);
        } else {
          total = ((w[0] + w[4]) + (w[2] + w[6])) + ((w[1] + w[5]) + (w[3] + w[7]));
        }
        invVal = NormAccT(1) / math::sd_sqrt<NormAccT, NormAccT>(total / NormAccT(headDim) + NormAccT(epsilon));
      }
      invVal = __shfl_sync(0xffffffffu, invVal, 0);

#pragma unroll
      for (int ps = 0; ps < MAX_HALF; ++ps) {
        if (ps < halfSlices) {
          const int cFirst = ps * 32 + lane;
          const int cSecond = (ps + halfSlices) * 32 + lane;
          const T a = qkNormRoundToT<T>(static_cast<NormAccT>(inSrc[cFirst]) * invVal * loadGamma(cFirst));
          const T bVal = qkNormRoundToT<T>(static_cast<NormAccT>(inSrc[cSecond]) * invVal * loadGamma(cSecond));
          RopeAccT outFirst, outSecond;
          ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(a), static_cast<RopeAccT>(bVal),
                                   cosReg[ps], sinReg[ps], outFirst, outSecond);
          outDst[cFirst] = qkNormRoundToT<T>(outFirst);
          outDst[cSecond] = qkNormRoundToT<T>(outSecond);
        }
      }
      const int rotSlices = halfSlices * 2;
      if (rotSlices < MAX_SLICES) {
#pragma unroll
        for (int ts = 0; ts < MAX_SLICES; ++ts) {
          if (ts >= rotSlices) {
            const int c = ts * 32 + lane;
            if (useVec128 || c < headDim) {
              outDst[c] = qkNormRoundToT<T>(static_cast<NormAccT>(inSrc[c]) * invVal * loadGamma(c));
            }
          }
        }
      }
      if constexpr (kVecHalf2) {
        if (useVec128) {
          __syncwarp();
          uint4* zU4 = reinterpret_cast<uint4*>(zRow + (lane << 3));
          if constexpr (MAX_SLICES == 8) {
            if (streamPrefill) {
              __stcs(zU4, sWarpU4[lane]);
            } else {
              *zU4 = sWarpU4[lane];
            }
          } else {
            if (lane < 16) {
              if (streamPrefill) {
                __stcs(zU4, sWarpU4[lane]);
              } else {
                *zU4 = sWarpU4[lane];
              }
            }
          }
          __syncwarp();
        }
      }
    }
  }
}

template <typename T, typename G, typename P>
static void launchFusedQkNormRopePair(LaunchContext* context, NDArray* query, NDArray* key, NDArray* gammaQ,
                                      NDArray* gammaK, NDArray* position, NDArray* queryOut, NDArray* keyOut,
                                      LongType positionOffset, int ropeType, LongType rotaryDims, double epsilon,
                                      double freqBase, double freqScale) {
  using AccT = QkNormAccT<T, G>;
  const LongType batch = query->sizeAt(0), seqLen = query->sizeAt(1);
  const LongType qHeads = query->sizeAt(2), kHeads = key->sizeAt(2), headDim = query->sizeAt(3);
  const LongType rowsQ = batch * seqLen * qHeads;
  const LongType totalRows = rowsQ + batch * seqLen * kHeads;
  const LongType posBatchStride =
      (position != nullptr && position->lengthOf() > 1 && position->lengthOf() >= batch) ? position->strideAt(0) : 0;
  const dim3 dims = rmsLaunchDims(context, headDim);
  const unsigned int gridCap = fusedQkNormRopeGridCap(context);
  auto* stream = context->getCudaStream();

  if (dims.y == 256 && headDim > 0 && headDim <= 256 && ropeType == 0 &&
      rotaryDims > 0 && (rotaryDims & 63) == 0 && rotaryDims <= headDim &&
      query->strideAt(3) == 1 && queryOut->strideAt(3) == 1 &&
      key->strideAt(3) == 1 && keyOut->strideAt(3) == 1) {
    const LongType totalTokens = batch * seqLen;
    const LongType totalHeads = qHeads + kHeads;
    const LongType headsPerChunk = (totalTokens >= 64 && totalHeads >= 16)
        ? 16
        : ((totalTokens >= 32 && totalHeads >= 8) ? 8 : 1);
    const LongType chunksPerToken = (totalHeads + headsPerChunk - 1) / headsPerChunk;
    const LongType totalWork = totalTokens * chunksPerToken;
    const unsigned int warpsPerBlock = (totalWork <= 128) ? 1u : 8u;
    const unsigned int threads = warpsPerBlock * 32u;
    const unsigned int neededBlocks = static_cast<unsigned int>((totalWork + warpsPerBlock - 1) / warpsPerBlock);
    const unsigned int blocks = std::min<unsigned int>(gridCap, std::max<unsigned int>(1u, neededBlocks));
    const int halfSlices = static_cast<int>(rotaryDims >> 6);
    if (headDim <= 128) {
      if (warpsPerBlock == 1u) {
        fusedQkNormRopePairWarpKernel<T, G, P, 4, true><<<blocks, threads, 0, *stream>>>(
            static_cast<const T*>(query->specialBuffer()), static_cast<const G*>(gammaQ->specialBuffer()),
            static_cast<T*>(queryOut->specialBuffer()),
            static_cast<const T*>(key->specialBuffer()), static_cast<const G*>(gammaK->specialBuffer()),
            static_cast<T*>(keyOut->specialBuffer()),
            position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset, posBatchStride,
            query->strideAt(0), query->strideAt(1), query->strideAt(2),
            queryOut->strideAt(0), queryOut->strideAt(1), queryOut->strideAt(2),
            key->strideAt(0), key->strideAt(1), key->strideAt(2),
            keyOut->strideAt(0), keyOut->strideAt(1), keyOut->strideAt(2),
            gammaQ->strideAt(0), gammaK->strideAt(0),
            seqLen, qHeads, kHeads, totalTokens, headDim, halfSlices, headsPerChunk,
            epsilon, freqBase, freqScale);
      } else {
        fusedQkNormRopePairWarpKernel<T, G, P, 4, false><<<blocks, threads, 0, *stream>>>(
            static_cast<const T*>(query->specialBuffer()), static_cast<const G*>(gammaQ->specialBuffer()),
            static_cast<T*>(queryOut->specialBuffer()),
            static_cast<const T*>(key->specialBuffer()), static_cast<const G*>(gammaK->specialBuffer()),
            static_cast<T*>(keyOut->specialBuffer()),
            position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset, posBatchStride,
            query->strideAt(0), query->strideAt(1), query->strideAt(2),
            queryOut->strideAt(0), queryOut->strideAt(1), queryOut->strideAt(2),
            key->strideAt(0), key->strideAt(1), key->strideAt(2),
            keyOut->strideAt(0), keyOut->strideAt(1), keyOut->strideAt(2),
            gammaQ->strideAt(0), gammaK->strideAt(0),
            seqLen, qHeads, kHeads, totalTokens, headDim, halfSlices, headsPerChunk,
            epsilon, freqBase, freqScale);
      }
    } else {
      if (warpsPerBlock == 1u) {
        fusedQkNormRopePairWarpKernel<T, G, P, 8, true><<<blocks, threads, 0, *stream>>>(
            static_cast<const T*>(query->specialBuffer()), static_cast<const G*>(gammaQ->specialBuffer()),
            static_cast<T*>(queryOut->specialBuffer()),
            static_cast<const T*>(key->specialBuffer()), static_cast<const G*>(gammaK->specialBuffer()),
            static_cast<T*>(keyOut->specialBuffer()),
            position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset, posBatchStride,
            query->strideAt(0), query->strideAt(1), query->strideAt(2),
            queryOut->strideAt(0), queryOut->strideAt(1), queryOut->strideAt(2),
            key->strideAt(0), key->strideAt(1), key->strideAt(2),
            keyOut->strideAt(0), keyOut->strideAt(1), keyOut->strideAt(2),
            gammaQ->strideAt(0), gammaK->strideAt(0),
            seqLen, qHeads, kHeads, totalTokens, headDim, halfSlices, headsPerChunk,
            epsilon, freqBase, freqScale);
      } else {
        fusedQkNormRopePairWarpKernel<T, G, P, 8, false><<<blocks, threads, 0, *stream>>>(
            static_cast<const T*>(query->specialBuffer()), static_cast<const G*>(gammaQ->specialBuffer()),
            static_cast<T*>(queryOut->specialBuffer()),
            static_cast<const T*>(key->specialBuffer()), static_cast<const G*>(gammaK->specialBuffer()),
            static_cast<T*>(keyOut->specialBuffer()),
            position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset, posBatchStride,
            query->strideAt(0), query->strideAt(1), query->strideAt(2),
            queryOut->strideAt(0), queryOut->strideAt(1), queryOut->strideAt(2),
            key->strideAt(0), key->strideAt(1), key->strideAt(2),
            keyOut->strideAt(0), keyOut->strideAt(1), keyOut->strideAt(2),
            gammaQ->strideAt(0), gammaK->strideAt(0),
            seqLen, qHeads, kHeads, totalTokens, headDim, halfSlices, headsPerChunk,
            epsilon, freqBase, freqScale);
      }
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
      DebugHelper::checkGlobalErrorCode("fusedQkNormRopePairWarpKernel failed");
    }
    return;
  }

  const size_t reduceShared = (dims.y / RMS_WARP_SIZE) * sizeof(AccT);
  const size_t xSmemElems = (headDim <= static_cast<LongType>(dims.y)) ? static_cast<size_t>(rotaryDims)
                                                                       : static_cast<size_t>(headDim);
  const size_t sharedWithX = reduceShared + xSmemElems * sizeof(AccT);
  const bool useSharedX = (headDim <= 256) && (sharedWithX <= rmsSharedMemoryPerBlock(context));
  const size_t shared = useSharedX ? sharedWithX : reduceShared;
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(totalRows, gridCap));
  fusedQkNormRopePairKernel<T, G, P><<<blocks, dims.y, shared, *stream>>>(
      static_cast<const T*>(query->specialBuffer()), static_cast<const G*>(gammaQ->specialBuffer()),
      static_cast<T*>(queryOut->specialBuffer()),
      static_cast<const T*>(key->specialBuffer()), static_cast<const G*>(gammaK->specialBuffer()),
      static_cast<T*>(keyOut->specialBuffer()),
      position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset, posBatchStride,
      query->strideAt(0), query->strideAt(1), query->strideAt(2), query->strideAt(3),
      queryOut->strideAt(0), queryOut->strideAt(1), queryOut->strideAt(2), queryOut->strideAt(3),
      key->strideAt(0), key->strideAt(1), key->strideAt(2), key->strideAt(3),
      keyOut->strideAt(0), keyOut->strideAt(1), keyOut->strideAt(2), keyOut->strideAt(3),
      gammaQ->strideAt(0), gammaK->strideAt(0),
      seqLen, qHeads, kHeads, rowsQ, totalRows,
      headDim, rotaryDims, ropeType, epsilon, freqBase, freqScale, useSharedX);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("fusedQkNormRopePairKernel failed");
  }
}

void fusedQkNormRope(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* position, NDArray* output,
                     LongType positionOffset, int ropeType, LongType rotaryDims, double epsilon, double freqBase,
                     double freqScale) {
  if (input->isEmpty()) return;
  // fusedQkNormRopeKernel reads position[0] as LongType; cast non-INT32/INT64 position
  // scalars once to INT64 (zero-copy on INT32/INT64) to cut 192 -> 32 instantiations.
  NDArray* castedPos = nullptr;
  NDArray* posSrc = position;
  if (position != nullptr && position->dataType() != DataType::INT32 && position->dataType() != DataType::INT64) {
    castedPos = position->cast(DataType::INT64);
    posSrc = castedPos;
  }
  NDArray::prepareSpecialUse({output}, {input, gamma, posSrc});
  const auto positionType = posSrc != nullptr ? posSrc->dataType() : DataType::INT64;
  BUILD_TRIPLE_SELECTOR(input->dataType(), gamma->dataType(), positionType, launchFusedQkNormRope,
                        (context, input, gamma, posSrc, output, positionOffset, ropeType, rotaryDims, epsilon,
                         freqBase, freqScale),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_INDEXING_TYPES);
  NDArray::registerSpecialUse({output}, {input, gamma, posSrc});
  if (castedPos != nullptr) MmulHelper::deleteTemporary(castedPos);
}

void fusedQkNormRopePair(LaunchContext* context, NDArray* query, NDArray* key, NDArray* gammaQ, NDArray* gammaK,
                         NDArray* position, NDArray* queryOut, NDArray* keyOut, LongType positionOffset, int ropeType,
                         LongType rotaryDims, double epsilon, double freqBase, double freqScale) {
  if (query->isEmpty() && key->isEmpty()) return;
  if (query->isEmpty() || key->isEmpty() ||
      query->dataType() != key->dataType() || gammaQ->dataType() != gammaK->dataType() ||
      query->rankOf() != 4 || key->rankOf() != 4 ||
      query->sizeAt(0) != key->sizeAt(0) || query->sizeAt(1) != key->sizeAt(1) ||
      query->sizeAt(3) != key->sizeAt(3)) {
    fusedQkNormRope(context, query, gammaQ, position, queryOut, positionOffset, ropeType, rotaryDims, epsilon,
                    freqBase, freqScale);
    fusedQkNormRope(context, key, gammaK, position, keyOut, positionOffset, ropeType, rotaryDims, epsilon, freqBase,
                    freqScale);
    return;
  }
  NDArray* castedPos = nullptr;
  NDArray* posSrc = position;
  if (position != nullptr && position->dataType() != DataType::INT32 && position->dataType() != DataType::INT64) {
    castedPos = position->cast(DataType::INT64);
    posSrc = castedPos;
  }
  NDArray::prepareSpecialUse({queryOut, keyOut}, {query, key, gammaQ, gammaK, posSrc});
  const auto positionType = posSrc != nullptr ? posSrc->dataType() : DataType::INT64;
  BUILD_TRIPLE_SELECTOR(query->dataType(), gammaQ->dataType(), positionType, launchFusedQkNormRopePair,
                        (context, query, key, gammaQ, gammaK, posSrc, queryOut, keyOut, positionOffset, ropeType,
                         rotaryDims, epsilon, freqBase, freqScale),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_INDEXING_TYPES);
  NDArray::registerSpecialUse({queryOut, keyOut}, {query, key, gammaQ, gammaK, posSrc});
  if (castedPos != nullptr) MmulHelper::deleteTemporary(castedPos);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
