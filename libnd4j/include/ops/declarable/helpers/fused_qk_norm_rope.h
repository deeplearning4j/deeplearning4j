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

#ifndef LIBND4J_FUSED_QK_NORM_ROPE_H
#define LIBND4J_FUSED_QK_NORM_ROPE_H

#include <array/NDArray.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Fused per-head RMSNorm + rotary position embedding of one head tensor (the queries or
 * the keys), in one pass: out = fused_rope(rms_norm(input, gamma, epsilon)).
 *
 * The normalization is rms_norm's: each head row folds its sum of squares in the
 * rmsNormRowBlock() tree (kernelspec/ReduceBlock.h) and scales x * inv * gamma in
 * AggregateType<promote_type3<T, G, T>> (FLOAT32 unless a DOUBLE operand participates),
 * storing the normalized value in T as rms_norm does. The rotation is fused_rope's on
 * that stored value, in AggregateType<T>: pair p of the rotated width rotates by
 * (start + s) * freqScale / freqBase^(2p / rotaryDims), pairing (2p, 2p + 1) for
 * ropeType 1 and (p, p + rotaryDims / 2) otherwise, with the elements past the rotated
 * width stored normalized. The result is bit-identical to running the two ops in turn
 * (the KernelSpec composite row's reference), without the intermediate tensor.
 *
 * @param context        launch context
 * @param input          [batch, seq, heads, headDim], any strides
 * @param gamma          [headDim] RMSNorm scale, any floating type
 * @param position       one-element start position (any integer or floating type; a floating
 *                       value truncates), read on the device, or nullptr to use positionOffset
 * @param output         [batch, seq, heads, headDim] of the input's type, any strides
 * @param positionOffset start position when position is nullptr
 * @param ropeType       fused_rope's rope_type (1 pairs adjacent elements, else split-half)
 * @param rotaryDims     rotated width: even, 0 < rotaryDims <= headDim
 * @param epsilon        RMSNorm epsilon
 * @param freqBase       RoPE frequency base
 * @param freqScale      RoPE frequency scale
 */
SD_LIB_HIDDEN void fusedQkNormRope(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* position,
                                   NDArray* output, LongType positionOffset, int ropeType, LongType rotaryDims,
                                   double epsilon, double freqBase, double freqScale);

SD_LIB_HIDDEN void fusedQkNormRopePair(LaunchContext* context, NDArray* query, NDArray* key, NDArray* gammaQ,
                                       NDArray* gammaK, NDArray* position, NDArray* queryOut, NDArray* keyOut,
                                       LongType positionOffset, int ropeType, LongType rotaryDims, double epsilon,
                                       double freqBase, double freqScale);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_FUSED_QK_NORM_ROPE_H
