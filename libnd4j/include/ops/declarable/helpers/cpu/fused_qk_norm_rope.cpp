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
// Fused per-head RMSNorm + RoPE -- CPU implementation (contract: helpers/fused_qk_norm_rope.h).
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_fused_qk_norm_rope)
#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/declarable/helpers/fused_qk_norm_rope.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <ops/op_types.h>
#include <system/type_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// A head row is one logical C-order coordinate over the leading [batch, seq, heads]
// dimensions, placed through the array's own strides (the buffer pointer already
// includes the view's base offset).
static LongType qkNormRopeRowOffset(LongType row, const LongType* info) {
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, 3, shape::shapeOf(info), coords);
  COORDS2INDEX(3, shape::stride(info), coords, offset);
  return offset;
}

template <typename T, typename G>
static void fusedQkNormRope_(NDArray* input, NDArray* gamma, NDArray* output, LongType startPosition, int ropeType,
                             LongType rotaryDims, double epsilon, double freqBase, double freqScale) {
  // rms_norm's accumulator (cpu/rms_norm.cpp rmsNorm_ with Z = T): FLOAT32 unless T or gamma is DOUBLE.
  using NormAccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, T>::type>::type;
  // fused_rope's accumulator over its T input (cpu/fused_llm_ops.cpp fusedRoPE): FLOAT32 unless T is DOUBLE.
  using RopeAccT = typename simdOps::AggregateType<T>::type;
  const LongType seqLen = input->sizeAt(1), heads = input->sizeAt(2), headDim = input->sizeAt(3);
  const LongType rows = input->sizeAt(0) * seqLen * heads;
  const LongType halfRotate = rotaryDims / 2;
  const LongType xs = input->strideAt(3), zs = output->strideAt(3), gs = gamma->strideAt(0);
  const T* x = input->bufferAsT<T>();
  const G* g = gamma->bufferAsT<G>();
  T* z = output->bufferAsT<T>();
  const LongType* xInfo = input->shapeInfo();
  const LongType* zInfo = output->shapeInfo();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), headDim);
  const NormAccT eps = static_cast<NormAccT>(epsilon);
  const RopeAccT base = static_cast<RopeAccT>(freqBase), scale = static_cast<RopeAccT>(freqScale);
  const RopeAccT width = static_cast<RopeAccT>(rotaryDims);

  auto func = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const LongType xo = qkNormRopeRowOffset(row, xInfo), zo = qkNormRopeRowOffset(row, zInfo);
      const NormAccT sumSq = rowBlockFold<NormAccT>(headDim, block, [&](LongType i) {
        const NormAccT v = static_cast<NormAccT>(x[xo + i * xs]);
        return v * v;
      });
      const NormAccT inv = NormAccT(1) / math::sd_sqrt<NormAccT, NormAccT>(sumSq / NormAccT(headDim) + eps);
      // rms_norm's output element: x * inv * gamma, stored in T -- the value fused_rope then reads.
      auto normalized = [&](LongType i) {
        return static_cast<T>(static_cast<NormAccT>(x[xo + i * xs]) * inv * static_cast<NormAccT>(g[i * gs]));
      };

      const RopeAccT position = static_cast<RopeAccT>(startPosition + (row / heads) % seqLen);
      for (LongType p = 0; p < halfRotate; ++p) {
        const RopeAccT theta =
            position * ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(p), width);
        const LongType first = ropeType == 1 ? 2 * p : p;
        const LongType second = ropeType == 1 ? 2 * p + 1 : p + halfRotate;
        RopeAccT a, b;
        ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(normalized(first)), static_cast<RopeAccT>(normalized(second)),
                                 math::sd_cos<RopeAccT, RopeAccT>(theta), math::sd_sin<RopeAccT, RopeAccT>(theta), a,
                                 b);
        z[zo + first * zs] = static_cast<T>(a);
        z[zo + second * zs] = static_cast<T>(b);
      }
      // fused_rope copies the unrotated tail of its input: rms_norm's stored values.
      for (LongType i = rotaryDims; i < headDim; ++i) z[zo + i * zs] = normalized(i);
    }
  };
  samediff::Threads::parallel_tad(func, 0, rows);
}

void fusedQkNormRope(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* position, NDArray* output,
                     LongType positionOffset, int ropeType, LongType rotaryDims, double epsilon, double freqBase,
                     double freqScale) {
  if (input->isEmpty()) return;
  NDArray::preparePrimaryUse({output}, {input, gamma, position});
  const LongType start = position != nullptr ? position->e<LongType>(0) : positionOffset;
  BUILD_DOUBLE_SELECTOR(input->dataType(), gamma->dataType(), fusedQkNormRope_,
                        (input, gamma, output, start, ropeType, rotaryDims, epsilon, freqBase, freqScale),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input, gamma, position});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
