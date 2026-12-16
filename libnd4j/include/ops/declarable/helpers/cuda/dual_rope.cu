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
// Dual RoPE (Gemma 4) CUDA implementation
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <types/float16.h>
#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/dual_rope.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// The frequency, the angle, its cos / sin and the pair rotation run in the EXACT_DOUBLE_OR_FLOAT32 accumulator over
// the data T and the position storage P (kernelspec/AccumulatorPolicyTypes.h) -- fused_mrope's rotation contract.
// P is the position tensor's own type, or INT64 for the staged iArg offset: a 32/64-bit integer or DOUBLE
// position takes DOUBLE (float would round a position past 2^24), a narrower one stays FLOAT32. cpu/dual_rope.cpp
// and the selected-frequency branch of kernelspec/RotationContract.h take the same accumulator. The result converts
// into T once, at the store.

///////////////////////////////////////////////////////////////////////////////
// CUDA kernel: each thread handles one (batch, seq, dim_pair) across all heads,
// computing ropeSelectedFrequency/sd_cos/sd_sin ONCE per (b, s, pair) instead of
// numHeads times (0-ULP bit-identical). Base position comes from positionPtr
// (capture-safe device scalar) or directly from positionOffset when null.
///////////////////////////////////////////////////////////////////////////////
template <typename T, typename P>
SD_KERNEL void dualRoPEKernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const LongType batch,
    const LongType seqLen,
    const LongType numHeads,
    const LongType headDim,
    const P* __restrict__ positionPtr,
    const LongType positionOffset,
    const double freqBase,
    const double freqScale,
    const LongType xStride0, const LongType xStride1,
    const LongType xStride2, const LongType xStride3,
    const LongType zStride0, const LongType zStride1,
    const LongType zStride2, const LongType zStride3) {
  using AccT = kernelspec::ExactDoubleOrFloat32AccT<T, P>;

  const LongType halfDim = headDim / 2;
  const LongType totalWork = batch * seqLen * halfDim;
  const LongType basePosition = positionPtr != nullptr ? static_cast<LongType>(positionPtr[0]) : positionOffset;

  // Grid-stride loop over (b, s, i)
  for (LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       tid < totalWork;
       tid += static_cast<LongType>(gridDim.x) * blockDim.x) {

    const LongType i    = tid % halfDim;
    const LongType tmp1 = tid / halfDim;
    const LongType s    = tmp1 % seqLen;
    const LongType b    = tmp1 / seqLen;

    const LongType position = basePosition + s;

    // theta_i = freq_base ^ (-2i / head_dim) * freq_scale
    const AccT angle = static_cast<AccT>(position) *
                       ropeSelectedFrequency<AccT>(static_cast<AccT>(freqBase), static_cast<AccT>(freqScale),
                                                   static_cast<AccT>(i), static_cast<AccT>(headDim));
    const AccT cosVal = sd::math::sd_cos<AccT, AccT>(angle);
    const AccT sinVal = sd::math::sd_sin<AccT, AccT>(angle);

    const LongType xBaseBS = b * xStride0 + s * xStride1 + 2 * i * xStride3;
    const LongType zBaseBS = b * zStride0 + s * zStride1 + 2 * i * zStride3;
    for (LongType h = 0; h < numHeads; ++h) {
      const LongType xOff = xBaseBS + h * xStride2;
      const LongType zOff = zBaseBS + h * zStride2;
      AccT first, second;
      ropeRotatePair<AccT>(static_cast<AccT>(input[xOff]),
                           static_cast<AccT>(input[xOff + xStride3]),
                           cosVal, sinVal, first, second);
      output[zOff]            = static_cast<T>(first);
      output[zOff + zStride3] = static_cast<T>(second);
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// Launcher: takes NDArray pointers; typed casts happen inside (selector passes
// NDArray* args — the activation_mul.cu convention).
///////////////////////////////////////////////////////////////////////////////
template <typename T, typename P>
static void launchDualRoPEKernel(
    NDArray* input, NDArray* output, NDArray* positionArr, LongType positionOffset,
    LongType batch, LongType seqLen, LongType numHeads, LongType headDim,
    double freqBase, double freqScale, cudaStream_t stream) {

  const LongType totalWork = batch * seqLen * (headDim / 2);
  if (totalWork <= 0 || numHeads <= 0) return;

  dim3 launchDims = getLaunchDims("dual_rope");
  int threadsPerBlock = launchDims.y;
  int blocksPerGrid = static_cast<int>((totalWork + threadsPerBlock - 1) / threadsPerBlock);
  // Cap to the configured grid size
  if (blocksPerGrid > static_cast<int>(launchDims.x)) {
    blocksPerGrid = static_cast<int>(launchDims.x);
  }

  dualRoPEKernel<T, P><<<blocksPerGrid, threadsPerBlock, launchDims.z, stream>>>(
      reinterpret_cast<const T*>(input->specialBuffer()),
      reinterpret_cast<T*>(output->specialBuffer()),
      batch, seqLen, numHeads, headDim,
      positionArr != nullptr ? reinterpret_cast<const P*>(positionArr->specialBuffer()) : nullptr,
      positionOffset,
      freqBase, freqScale,
      input->strideAt(0), input->strideAt(1), input->strideAt(2), input->strideAt(3),
      output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3));

  DebugHelper::checkGlobalErrorCode("dualRoPEKernel failed");
}

///////////////////////////////////////////////////////////////////////////////
// Public interface
///////////////////////////////////////////////////////////////////////////////

// Legacy host-offset entry point (position supplied as a static int argument).
// Passes positionOffset directly to the kernel with P = LongType (preserving
// ExactDoubleOrFloat32AccT<T, LongType> = double without allocating a device scalar).
void dualRoPE(LaunchContext* context, NDArray* input, NDArray* output,
              int attentionType, LongType positionOffset,
              double localFreqBase, double globalFreqBase,
              double localFreqScale, double globalFreqScale) {
  // Select freq_base and freq_scale based on attention type
  const double freqBase  = (attentionType == 0) ? localFreqBase : globalFreqBase;
  const double freqScale = (attentionType == 0) ? localFreqScale : globalFreqScale;

  const LongType batch    = input->sizeAt(0);
  const LongType seqLen   = input->sizeAt(1);
  const LongType numHeads = input->sizeAt(2);
  const LongType headDim  = input->sizeAt(3);

  // The kernel writes T: an output of another float type (DECLARE_TYPES admits any) receives the dense T result
  // assigned into it, Z(T(rotated)), never T elements written into its buffer (dense_staging.h).
  NDArray* staged = denseOutputInType(output, input->dataType(), context);
  NDArray::prepareSpecialUse({staged}, {input});

  auto stream = context->getCudaStream();

  BUILD_DOUBLE_SELECTOR(input->dataType(), DataType::INT64, launchDualRoPEKernel,
      (input, staged, nullptr, positionOffset, batch, seqLen, numHeads, headDim,
       freqBase, freqScale, *stream), SD_FLOAT_TYPES, SD_NUMERIC_TYPES);

  NDArray::registerSpecialUse({staged}, {input});
  finishStagedOutput(staged, output);
}

// Dynamic-position entry point: the base position lives in a device-resident
// scalar of any numeric type. The kernel dereferences it on-device in its own
// type — capture-safe, no host sync.
void dualRoPE(LaunchContext* context, NDArray* input, NDArray* output,
              NDArray* positionArr, int attentionType,
              double localFreqBase, double globalFreqBase,
              double localFreqScale, double globalFreqScale) {
  if (!(positionArr->isScalar() || positionArr->lengthOf() == 1)) {
    THROW_EXCEPTION("dualRoPE CUDA: positionArr must be a scalar or single-element tensor");
  }

  const double freqBase  = (attentionType == 0) ? localFreqBase : globalFreqBase;
  const double freqScale = (attentionType == 0) ? localFreqScale : globalFreqScale;

  const LongType batch    = input->sizeAt(0);
  const LongType seqLen   = input->sizeAt(1);
  const LongType numHeads = input->sizeAt(2);
  const LongType headDim  = input->sizeAt(3);

  // As the static-offset entry point: the kernel writes a dense T buffer, assigned into an output of another type.
  NDArray* staged = denseOutputInType(output, input->dataType(), context);
  NDArray::prepareSpecialUse({staged}, {input, positionArr});

  auto stream = context->getCudaStream();

  BUILD_DOUBLE_SELECTOR(input->dataType(), positionArr->dataType(), launchDualRoPEKernel,
      (input, staged, positionArr, 0, batch, seqLen, numHeads, headDim,
       freqBase, freqScale, *stream), SD_FLOAT_TYPES, SD_NUMERIC_TYPES);

  NDArray::registerSpecialUse({staged}, {input, positionArr});
  finishStagedOutput(staged, output);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
