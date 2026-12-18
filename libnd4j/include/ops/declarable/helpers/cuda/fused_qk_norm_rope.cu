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
  const LongType start = position != nullptr ? static_cast<LongType>(position[0]) : positionOffset;
  const LongType halfRotate = rotaryDims / 2;
  const RopeAccT base = static_cast<RopeAccT>(freqBase), scale = static_cast<RopeAccT>(freqScale);
  const RopeAccT width = static_cast<RopeAccT>(rotaryDims);
  const LongType tid = static_cast<LongType>(threadIdx.x);
  const bool singlePassHead = (headDim <= static_cast<LongType>(blockDim.x));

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

    const RopeAccT pos = static_cast<RopeAccT>(start + (row / heads) % seqLen);
    if (singlePassHead) {
      // Execute rotated pairs (tid < halfRotate) and unrotated tail (tid >= rotaryDims)
      // in parallel so tail threads don't wait for warp 0's powf/sincosf.
      if (tid < halfRotate) {
        const RopeAccT theta = pos * ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(tid), width);
        const LongType first = ropeType == 1 ? 2 * tid : tid;
        const LongType second = ropeType == 1 ? 2 * tid + 1 : tid + halfRotate;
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
      } else if (tid >= rotaryDims && tid < headDim) {
        z[zo + tid * zs] = static_cast<T>(myVal * invVal * static_cast<NormAccT>(g[tid * gs]));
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

template <typename T, typename G, typename P>
static void launchFusedQkNormRope(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* position,
                                  NDArray* output, LongType positionOffset, int ropeType, LongType rotaryDims,
                                  double epsilon, double freqBase, double freqScale) {
  using AccT = QkNormAccT<T, G>;
  const LongType seqLen = input->sizeAt(1), heads = input->sizeAt(2), headDim = input->sizeAt(3);
  const LongType rows = input->sizeAt(0) * seqLen * heads;
  const dim3 dims = rmsLaunchDims(context, headDim);
  const size_t reduceShared = (dims.y / RMS_WARP_SIZE) * sizeof(AccT);
  const size_t sharedWithX = reduceShared + static_cast<size_t>(headDim) * sizeof(AccT);
  const bool useSharedX = (headDim <= 256) && (sharedWithX <= rmsSharedMemoryPerBlock(context));
  const size_t shared = useSharedX ? sharedWithX : reduceShared;
  const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(rows, dims.x));
  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool zDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC();
  auto* stream = context->getCudaStream();
  fusedQkNormRopeKernel<T, G, P><<<blocks, dims.y, shared, *stream>>>(
      static_cast<const T*>(input->specialBuffer()), static_cast<const G*>(gamma->specialBuffer()),
      static_cast<T*>(output->specialBuffer()),
      position != nullptr ? static_cast<const P*>(position->specialBuffer()) : nullptr, positionOffset,
      input->specialShapeInfo(), output->specialShapeInfo(), gamma->strideAt(0), rows, seqLen, heads, headDim,
      rotaryDims, ropeType, epsilon, freqBase, freqScale, useSharedX, xDenseC, zDenseC);
  DebugHelper::checkGlobalErrorCode("fusedQkNormRopeKernel failed");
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

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
