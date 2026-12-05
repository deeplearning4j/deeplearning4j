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
// CPU implementation of Multimodal Rotary Position Embedding (M-RoPE).
// Used in Qwen3-VL and Qwen2.5-VL for video/image+text transformer models.
//
// M-RoPE as HF transformers defines it (matches cuda/fused_mrope.cu): element p < head_dim/2 pairs with p +
// head_dim/2, and pair p rotates by position * 1/freqBase^(2p/head_dim). The sections count pairs and sum to
// head_dim/2; mropeStreamOfPair picks the temporal, height or width position for pair p in either layout. The
// frequency, the pair rotation and the stream choice come from rotary_embedding_math.h, which states the
// RotationContract.h programs every lane emits.
//

#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <system/op_boilerplate.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// The frequency, the angle, its cos / sin and the pair rotation run in AccT, the EXACT_DOUBLE_OR_FLOAT32
// accumulator over every storage the kernel reads -- the data T and the positions P
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/fused_mrope.cu takes and RotationContract.h's
// sectioned computationType states. A position is read in its own storage P and converted once, into the angle
// product, exactly: a 32/64-bit integer position, which float would round past 2^24, makes AccT double. The
// result converts into T once, at the store.
template <typename T, typename P>
using MRopeAccT = kernelspec::ExactDoubleOrFloat32AccT<T, P>;

// The loops below index their operands as dense row-major arrays of one type: an operand that is a stepped view, an
// F-ordered or permuted array (the strides decide whether an array is dense row-major: the order flag does not, and a
// view's offset is already in bufferAsT()), or of another type, goes through a dense copy (denseInType /
// denseOutputInType, ops/declarable/helpers/dense_staging.h).

template <typename T, typename P>
static void fusedMRoPE_(
    NDArray* input, NDArray* posT, NDArray* posH, NDArray* posW,
    NDArray* output,
    int sectionT, int sectionH, int sectionW,
    bool interleaved, double freqBase) {
  using AccT = MRopeAccT<T, P>;

  const LongType seq     = input->sizeAt(1);
  const LongType heads   = input->sizeAt(2);
  const LongType headDim = input->sizeAt(3);
  const LongType halfDim = headDim / 2;

  if (posT->dataType() != posH->dataType() || posT->dataType() != posW->dataType()) {
    THROW_EXCEPTION("fusedMRoPE requires position tensors to have matching data types");
  }

  const auto* in   = input->bufferAsT<T>();
  auto*       out  = output->bufferAsT<T>();
  const P* streams[3] = {posT->bufferAsT<P>(), posH->bufferAsT<P>(), posW->bufferAsT<P>()};
  const AccT frequencyBase = static_cast<AccT>(freqBase);
  const AccT unitScale = static_cast<AccT>(1);
  const AccT width = static_cast<AccT>(headDim);

  auto rotate = PRAGMA_THREADS_FOR_3D {
    for (LongType b = start_x; b < stop_x; b++) {
      for (LongType s = start_y; s < stop_y; s++) {
        const LongType token = b * seq + s;
        for (LongType h = start_z; h < stop_z; h++) {
          const LongType base = (token * heads + h) * headDim;
          for (LongType p = 0; p < halfDim; p++) {
            const int stream = mropeStreamOfPair(p, sectionT, sectionH, sectionW, interleaved);
            const AccT angle = static_cast<AccT>(streams[stream][token]) *
                               ropeInverseFrequency<AccT>(frequencyBase, unitScale, static_cast<AccT>(p), width);
            AccT first, second;
            ropeRotatePair<AccT>(static_cast<AccT>(in[base + p]), static_cast<AccT>(in[base + p + halfDim]),
                                 math::sd_cos<AccT, AccT>(angle), math::sd_sin<AccT, AccT>(angle), first, second);
            out[base + p] = static_cast<T>(first);
            out[base + p + halfDim] = static_cast<T>(second);
          }
        }
      }
    }
  };
  samediff::Threads::parallel_for(rotate, 0, input->sizeAt(0), 1, 0, seq, 1, 0, heads, 1);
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

  NDArray::preparePrimaryUse({originalOutput}, {originalInput, originalPosT, originalPosH, originalPosW});

  // Dense row-major arrays for the loops: the input and the output in the input's type, each position tensor in its
  // own type.
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* posT = denseInType(originalPosT, originalPosT->dataType());
  NDArray* posH = denseInType(originalPosH, originalPosH->dataType());
  NDArray* posW = denseInType(originalPosW, originalPosW->dataType());
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_DOUBLE_SELECTOR(input->dataType(), posT->dataType(), fusedMRoPE_,
                        (input, posT, posH, posW, output,
                         sectionT, sectionH, sectionW, interleaved, freqBase),
                        SD_FLOAT_TYPES, SD_NUMERIC_TYPES);

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  if (input != originalInput) delete input;
  if (posT != originalPosT) delete posT;
  if (posH != originalPosH) delete posH;
  if (posW != originalPosW) delete posW;

  NDArray::registerPrimaryUse({originalOutput}, {originalInput, originalPosT, originalPosH, originalPosW});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
