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
// Rotary position embedding scalar math shared by every native rope kernel
// (helpers/{cpu,cuda}/fused_llm_ops, fused_mrope, dual_rope,
// fused_qk_norm_rope). Each function is the native statement of one
// KernelSpec rotation program in graph/kernelspec/RotationContract.h, in the
// same operation order, so the compiled lanes and the native kernels round
// identically. Change a formula here and in its RotationContract.h program
// together; KernelSpecLaneRowParityTest compares the two.
//
// All arithmetic runs in the caller's compute type AccT (the contract's
// computationType); the caller converts storage into AccT once and back once.
//

#ifndef LIBND4J_ROTARY_EMBEDDING_MATH_H
#define LIBND4J_ROTARY_EMBEDDING_MATH_H

#include <math/MaterializedArithmetic.h>
#include <math/templatemath.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// scale / base^(2 * pair / width): RotationContract.h inverseFrequencyRotationAngle.
// fused_rope (scale = freqScale, width = rotary width) and fused_mrope (scale = 1,
// width = head width) use it.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE AccT ropeInverseFrequency(AccT base, AccT scale, AccT pair, AccT width) {
  return scale / math::sd_pow<AccT, AccT, AccT>(base, static_cast<AccT>(2) * pair / width);
}

// base^(-2 * pair / width) * scale: RotationContract.h selectedFrequencyRotationAngle.
// dual_rope (scale = freqScale) and fused_qk_norm_rope (scale = 1) use it.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE AccT ropeSelectedFrequency(AccT base, AccT scale, AccT pair, AccT width) {
  return math::sd_pow<AccT, AccT, AccT>(base, static_cast<AccT>(-2) * pair / width) * scale;
}

// The forward rotation of a pair (x, mate) by the angle whose cosine and sine are
// c and s: first = x*c - mate*s, second = x*s + mate*c, each product rounded before
// the sum (RotationContract.h's element program is noContraction).
template <typename AccT>
SD_INLINE SD_HOST_DEVICE void ropeRotatePair(AccT x, AccT mate, AccT c, AccT s, AccT& first, AccT& second) {
  first = math::sd_add_materialized(x * c, -(mate * s));
  second = math::sd_add_materialized(x * s, mate * c);
}

// The inverse (backward) rotation of a gradient pair: first = g*c + gMate*s,
// second = -g*s + gMate*c, each product rounded before the sum.
template <typename AccT>
SD_INLINE SD_HOST_DEVICE void ropeRotatePairBackward(AccT g, AccT gMate, AccT c, AccT s, AccT& first,
                                                     AccT& second) {
  first = math::sd_add_materialized(g * c, gMate * s);
  second = math::sd_add_materialized(-g * s, gMate * c);
}

// The M-RoPE position stream of rotation pair `pair` (0 temporal, 1 height, 2 width).
// Sections count rotation pairs and sum to head_dim / 2, as HF transformers'
// mrope_section does. Contiguous (Qwen2-VL / Qwen2.5-VL,
// modeling_qwen2_vl.py recomposition_frequencies): pairs [0, T) temporal,
// [T, T + H) height, the rest width. Interleaved (Qwen3-VL,
// modeling_qwen3_vl.py recomposition_frequencies): temporal by default; pair
// p is height when p % 3 == 1 and p < 3 * H, width when p % 3 == 2 and p < 3 * W.
// The frequency of pair p is ropeInverseFrequency(base, 1, p, head_dim) in both
// layouts: the section only chooses the position.
SD_INLINE SD_HOST_DEVICE int mropeStreamOfPair(LongType pair, LongType sectionT, LongType sectionH,
                                               LongType sectionW, bool interleaved) {
  if (interleaved) {
    const LongType lane = pair % 3;
    if (lane == 1 && pair < 3 * sectionH) return 1;
    if (lane == 2 && pair < 3 * sectionW) return 2;
    return 0;
  }
  if (pair < sectionT) return 0;
  if (pair < sectionT + sectionH) return 1;
  return 2;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ROTARY_EMBEDDING_MATH_H
