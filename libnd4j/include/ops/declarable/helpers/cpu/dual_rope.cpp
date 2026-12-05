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
// Dual RoPE (Gemma 4) CPU implementation
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/dual_rope.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>

#if NOT_EXCLUDED(OP_dual_rope)
namespace sd {
namespace ops {
namespace helpers {

// The frequency, the angle, its cos / sin and the pair rotation run in the EXACT_DOUBLE_OR_FLOAT32 accumulator over
// the data T and the position storage P (kernelspec/AccumulatorPolicyTypes.h) -- fused_mrope's rotation contract.
// P is the position tensor's own type, or INT64 for the iArg offset: a 32/64-bit integer or DOUBLE position
// takes DOUBLE (float would round a position past 2^24), a narrower one stays FLOAT32. cuda/dual_rope.cu and the
// selected-frequency branch of kernelspec/RotationContract.h take the same accumulator. The result converts into T
// once, at the store.
template <typename T, typename P>
static void dualRoPE_(NDArray* input, NDArray* output, int attentionType, LongType basePosition,
                      double localFreqBase, double globalFreqBase,
                      double localFreqScale, double globalFreqScale) {
  using AccT = kernelspec::ExactDoubleOrFloat32AccT<T, P>;

  // Input shape: [batch, seq_len, num_heads, head_dim]
  const LongType batch    = input->sizeAt(0);
  const LongType seqLen   = input->sizeAt(1);
  const LongType numHeads = input->sizeAt(2);
  const LongType headDim  = input->sizeAt(3);
  const LongType halfDim  = headDim / 2;

  // Select freq_base and freq_scale based on attention type
  const double freqBase  = (attentionType == 0) ? localFreqBase : globalFreqBase;
  const double freqScale = (attentionType == 0) ? localFreqScale : globalFreqScale;

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  // Strides for input and output
  const LongType xStride0 = input->strideAt(0);   // batch stride
  const LongType xStride1 = input->strideAt(1);   // seq stride
  const LongType xStride2 = input->strideAt(2);   // head stride
  const LongType xStride3 = input->strideAt(3);   // dim stride

  const LongType zStride0 = output->strideAt(0);
  const LongType zStride1 = output->strideAt(1);
  const LongType zStride2 = output->strideAt(2);
  const LongType zStride3 = output->strideAt(3);

  // Parallel over batch * seq_len * num_heads
  const LongType outerSize = batch * seqLen * numHeads;

  auto func = PRAGMA_THREADS_FOR {
    for (auto idx = start; idx < stop; ++idx) {
      // Decompose linear index -> (b, s, h)
      const LongType h = idx % numHeads;
      const LongType tmp = idx / numHeads;
      const LongType s = tmp % seqLen;
      const LongType b = tmp / seqLen;

      const LongType position = basePosition + s;

      const T* xPtr = x + b * xStride0 + s * xStride1 + h * xStride2;
      T* zPtr = z + b * zStride0 + s * zStride1 + h * zStride2;

      for (LongType i = 0; i < halfDim; ++i) {
        // theta_i = freq_base ^ (-2i / head_dim) * freq_scale
        const AccT angle = static_cast<AccT>(position) *
                           ropeSelectedFrequency<AccT>(static_cast<AccT>(freqBase), static_cast<AccT>(freqScale),
                                                       static_cast<AccT>(i), static_cast<AccT>(headDim));
        AccT first, second;
        ropeRotatePair<AccT>(static_cast<AccT>(xPtr[2 * i * xStride3]), static_cast<AccT>(xPtr[(2 * i + 1) * xStride3]),
                             sd::math::sd_cos<AccT, AccT>(angle), sd::math::sd_sin<AccT, AccT>(angle), first, second);
        zPtr[2 * i * zStride3]       = static_cast<T>(first);
        zPtr[(2 * i + 1) * zStride3] = static_cast<T>(second);
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, outerSize);
}

static void dualRoPEAt(NDArray* input, NDArray* output, int attentionType, DataType positionType,
                       LongType basePosition, double localFreqBase, double globalFreqBase,
                       double localFreqScale, double globalFreqScale) {
  NDArray::preparePrimaryUse({output}, {input});

  // The kernel writes T: an output of another float type (DECLARE_TYPES admits any) receives the dense T result
  // assigned into it, Z(T(rotated)), never T elements written into its buffer (dense_staging.h).
  NDArray* staged = denseOutputInType(output, input->dataType(), input->getContext());
  BUILD_DOUBLE_SELECTOR(input->dataType(), positionType, dualRoPE_,
                        (input, staged, attentionType, basePosition,
                         localFreqBase, globalFreqBase, localFreqScale, globalFreqScale),
                        SD_FLOAT_TYPES, SD_NUMERIC_TYPES);
  finishStagedOutput(staged, output);

  NDArray::registerPrimaryUse({output}, {input});
}

void dualRoPE(LaunchContext* context, NDArray* input, NDArray* output,
              int attentionType, LongType positionOffset,
              double localFreqBase, double globalFreqBase,
              double localFreqScale, double globalFreqScale) {
  // The static offset is the op's 64-bit iArg: its storage is INT64.
  dualRoPEAt(input, output, attentionType, DataType::INT64, positionOffset,
             localFreqBase, globalFreqBase, localFreqScale, globalFreqScale);
}

void dualRoPE(LaunchContext* context, NDArray* input, NDArray* output,
              NDArray* positionArr, int attentionType,
              double localFreqBase, double globalFreqBase,
              double localFreqScale, double globalFreqScale) {
  // CPU: the position tensor is host-accessible; it is read in its own numeric
  // type as the full 64-bit position (same pattern as helpers::fusedRoPE in
  // fused_llm_ops.cpp), never through the int iArg form.
  if (!(positionArr->isScalar() || positionArr->lengthOf() == 1)) {
    THROW_EXCEPTION("dualRoPE: positionArr must be a scalar or single-element tensor");
  }
  const LongType basePosition = positionArr->e<LongType>(0);

  dualRoPEAt(input, output, attentionType, positionArr->dataType(), basePosition,
             localFreqBase, globalFreqBase, localFreqScale, globalFreqScale);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
