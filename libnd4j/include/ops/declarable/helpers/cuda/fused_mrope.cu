/* ******************************************************************************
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
// @author Adam Gibson
//
// CUDA implementation of Multimodal Rotary Position Embedding (M-RoPE).
// Used in Qwen3-VL and Qwen2.5-VL for video/image+text transformer models.
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// The frequency, the angle, its cos / sin and the pair rotation run in AccT, the EXACT_DOUBLE_OR_FLOAT32
// accumulator over every storage the kernel reads -- the data T and the positions P
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cpu/fused_mrope.cpp takes and RotationContract.h's
// sectioned computationType states. A position is read in its own storage P and converted once, into the angle
// product, exactly: a 32/64-bit integer position, which float would round past 2^24, makes AccT double. The
// result converts into T once, at the store.
template <typename T, typename P>
using MRopeAccT = kernelspec::ExactDoubleOrFloat32AccT<T, P>;

// The kernels below index their operands as dense row-major arrays of one type: an operand that is a stepped view, an
// F-ordered or permuted array (the strides decide whether an array is dense row-major: the order flag does not, and a
// view's offset is already in specialBuffer()), or of another type, goes through a dense copy (denseInType /
// denseOutputInType, ops/declarable/helpers/dense_staging.h). A temporary is retired behind the stream that still
// reads it (retireStagingTemporary): the kernels that consume it are asynchronous, and the pool must not recycle its
// storage before the last of them.

/**
 * M-RoPE kernel, HF transformers semantics (matches cpu/fused_mrope.cpp): one thread per (batch*seq, pair p),
 * looping across all heads so ropeInverseFrequency/sd_cos/sd_sin are evaluated once per (token, pair) instead
 * of heads times (32x fewer transcendental evaluations with 0-ULP bit-identical output).
 */
template <typename T, typename P>
SD_KERNEL static void fusedMRoPEKernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const P* __restrict__ posT,
    const P* __restrict__ posH,
    const P* __restrict__ posW,
    LongType tokens, LongType heads, LongType headDim,
    LongType sectionT, LongType sectionH, LongType sectionW,
    bool interleaved, double freqBase) {
  using AccT = MRopeAccT<T, P>;

  const LongType halfHead = headDim / 2;
  const LongType halfRot = sectionT + sectionH + sectionW;
  const LongType rotaryDim = halfRot * 2;
  const LongType tid   = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= tokens * halfHead) return;

  const LongType token = tid / halfHead;
  const LongType p     = tid - token * halfHead;

  if (p < halfRot) {
    const int stream = mropeStreamOfPair(p, sectionT, sectionH, sectionW, interleaved);
    const P* positions = stream == 0 ? posT : (stream == 1 ? posH : posW);
    const AccT angle = static_cast<AccT>(positions[token]) *
                       ropeInverseFrequency<AccT>(static_cast<AccT>(freqBase), static_cast<AccT>(1),
                                                  static_cast<AccT>(p), static_cast<AccT>(rotaryDim));
    const AccT cosVal = sd::math::sd_cos<AccT, AccT>(angle);
    const AccT sinVal = sd::math::sd_sin<AccT, AccT>(angle);

    const LongType tokenBase = token * heads * headDim + p;
    for (LongType h = 0; h < heads; ++h) {
      const LongType idx1 = tokenBase + h * headDim;
      const LongType idx2 = idx1 + halfRot;
      AccT first, second;
      ropeRotatePair<AccT>(static_cast<AccT>(input[idx1]), static_cast<AccT>(input[idx2]),
                           cosVal, sinVal, first, second);
      output[idx1] = static_cast<T>(first);
      output[idx2] = static_cast<T>(second);
    }
  } else {
    const LongType d1 = rotaryDim + (p - halfRot) * 2;
    const LongType tokenBase = token * heads * headDim + d1;
    for (LongType h = 0; h < heads; ++h) {
      const LongType idx = tokenBase + h * headDim;
      output[idx] = input[idx];
      output[idx + 1] = input[idx + 1];
    }
  }
}

template <typename T, typename P>
static void fusedMRoPE_(
    NDArray* input,
    NDArray* posT, NDArray* posH, NDArray* posW,
    NDArray* output,
    int sectionT, int sectionH, int sectionW,
    bool interleaved, double freqBase,
    LaunchContext* context) {

  const LongType tokens  = input->sizeAt(0) * input->sizeAt(1);
  const LongType heads   = input->sizeAt(2);
  const LongType headDim = input->sizeAt(3);
  const LongType halfDim = headDim / 2;

  if (posT->dataType() != posH->dataType() || posT->dataType() != posW->dataType()) {
    THROW_EXCEPTION("fusedMRoPE requires position tensors to have matching data types");
  }

  auto* stream = context->getCudaStream();

  // The kernels run on the device: they read and write the device buffers (the buffer of a view is already at its base).
  const T* inputBuffer = reinterpret_cast<const T*>(input->specialBuffer());
  T* outputBuffer = reinterpret_cast<T*>(output->specialBuffer());
  const P* posTBuffer = reinterpret_cast<const P*>(posT->specialBuffer());
  const P* posHBuffer = reinterpret_cast<const P*>(posH->specialBuffer());
  const P* posWBuffer = reinterpret_cast<const P*>(posW->specialBuffer());

  if (tokens * heads * halfDim <= 0) return;  // empty input: a zero-block launch is invalid
  const LongType totalPairs = tokens * halfDim;
  const dim3 dims         = getLaunchDims("fused_mrope");
  const unsigned int blockSize = dims.y;
  if (blockSize == 0) {
    THROW_EXCEPTION("fusedMRoPE: launch dims for fused_mrope have a zero block size");
  }
  const LongType blocks = (totalPairs + blockSize - 1) / static_cast<LongType>(blockSize);
  if (blocks > 0x7FFFFFFFLL) {
    THROW_EXCEPTION("fusedMRoPE: element count exceeds the maximum CUDA grid size");
  }
  const unsigned int gridSize = static_cast<unsigned int>(blocks);

  fusedMRoPEKernel<T, P><<<gridSize, blockSize, 0, *stream>>>(
      inputBuffer, outputBuffer, posTBuffer, posHBuffer, posWBuffer,
      tokens, heads, headDim, sectionT, sectionH, sectionW, interleaved, freqBase);

  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("fusedMRoPEKernel failed");
  }
}

void fusedMRoPE(
    NDArray* originalInput,
    NDArray* originalPosT,
    NDArray* originalPosH,
    NDArray* originalPosW,
    NDArray* originalOutput,
    int sectionT,
    int sectionH,
    int sectionW,
    bool interleaved,
    double freqBase,
    LaunchContext* context) {

  if (originalInput->lengthOf() == 0) return;
  const auto dataType = originalInput->dataType();

  // Dense row-major arrays for the kernels: the input and the output in the input's type, each position tensor in its
  // own type.
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* posT = denseInType(originalPosT, originalPosT->dataType());
  NDArray* posH = denseInType(originalPosH, originalPosH->dataType());
  NDArray* posW = denseInType(originalPosW, originalPosW->dataType());
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  NDArray::prepareSpecialUse({output}, {input, posT, posH, posW});

  BUILD_DOUBLE_SELECTOR(input->dataType(), posT->dataType(), fusedMRoPE_,
                        (input, posT, posH, posW, output,
                         sectionT, sectionH, sectionW, interleaved, freqBase, context),
                        SD_FLOAT_TYPES, SD_NUMERIC_TYPES);

  NDArray::registerSpecialUse({output}, {input, posT, posH, posW});

  if (output != originalOutput) originalOutput->assign(output);
  retireStagingTemporary(input, originalInput);
  retireStagingTemporary(posT, originalPosT);
  retireStagingTemporary(posH, originalPosH);
  retireStagingTemporary(posW, originalPosW);
  retireStagingTemporary(output, originalOutput);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
