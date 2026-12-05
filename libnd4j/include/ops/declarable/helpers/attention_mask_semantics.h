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
// @author Eclipse Deeplearning4j
//
// Shared "masked score" semantics for additive-threshold attention masks
// (windowed_attention, shared_kv_attention). One definition, included by both
// the CPU and CUDA translation units of each op, so the predicate/fill pair
// can never drift between dtypes or between backends.
//

#ifndef LIBND4J_HELPERS_ATTENTION_MASK_SEMANTICS_H
#define LIBND4J_HELPERS_ATTENTION_MASK_SEMANTICS_H

#include <array/DataTypeUtils.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * The finite "masked" score used to fill a masked-out attention logit, for dtype T.
 *
 * This is deliberately the dtype's own finite negative maximum (-DataTypeUtils::max<T>()),
 * NOT negative infinity. For FLOAT/DOUBLE this is exactly the long-standing literal
 * -3.4028235e+38f (== -std::numeric_limits<float>::max()), so existing FLOAT/DOUBLE behavior is
 * unchanged. For HALF this is -65504, and for BFLOAT16 it is -3.39e+38 -- both finite.
 *
 * Using a finite sentinel (rather than -inf) is what keeps a fully-masked row's softmax
 * well-defined: every score in the row becomes this same finite value, so
 * max(scores) == this value, every (score - max) == 0, and exp(0) == 1 gives a uniform
 * distribution instead of (-inf) - (-inf) == NaN.
 */
template <typename T>
SD_INLINE SD_HOST_DEVICE T attentionMaskedScore() {
  return -sd::DataTypeUtils::max<T>();
}

/**
 * True if an attention-mask entry (read as dtype T) marks the corresponding position as
 * masked out.
 *
 * A position is masked when its mask value is either:
 *   (a) below the legacy cross-dtype threshold of -1e30 (the FLOAT/DOUBLE convention used by
 *       callers that pass a large negative additive bias such as -1e9, -FLT_MAX, or -inf), or
 *   (b) at or below this dtype's own attentionMaskedScore<T>() sentinel -- the finite value a
 *       masked score gets filled with on this dtype, so a mask tensor that was itself produced
 *       by (or round-tripped through) this same masking logic is still recognized as masked.
 *
 * The comparison is done in double specifically so that HALF/BFLOAT16 mask values are never
 * first truncated against a literal that overflows their range: casting the literal -1e30 down
 * to float16 before comparing silently saturates to -inf, making "maskVal < (T)-1e30" always
 * false and disabling masking entirely for HALF. Comparing in double avoids that bug while
 * keeping condition (a) exactly equivalent to the original FLOAT/DOUBLE semantics.
 */
template <typename T>
SD_INLINE SD_HOST_DEVICE bool isAttentionMaskMasked(T maskValue) {
  const double v = static_cast<double>(maskValue);
  return v < -1e30 || v <= static_cast<double>(attentionMaskedScore<T>());
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_ATTENTION_MASK_SEMANTICS_H
