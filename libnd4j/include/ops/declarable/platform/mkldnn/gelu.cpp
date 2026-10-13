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
// OneDNN implementation of legacy TRANSFORM_STRICT GELU (53).
// Native GELU is the SIGMOID approximation x * sigmoid(1.702 * x) (ops.h GELU), not the erf form
// x * 0.5 * (1 + erf(x / sqrt(2))) that eltwise_gelu_erf computes (they differ by up to ~2e-2 in
// absolute terms), so the erf primitive matches neither GELU nor PreciseGELU. eltwise_swish with
// alpha = 1.702 is s * logistic(1.702 * s) -- exactly the native formula (same float product
// 1.702f * s). The native sigmoid's sd_exp clamp bites once 1.702 * x <= -88, so x <= -51, NaN,
// +-inf and subnormals are recomputed with simdOps::GELU. (PreciseGELU, the tanh form, is
// eltwise_gelu_tanh in eltwise_ext.cpp.)
//

#include <ops/declarable/platform/legacy_transform_edges.h>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP(
    TRANSFORM_STRICT, GELU, "GELU", dnnl::algorithm::eltwise_swish, 1.702f, 0.f,
    legacyedges::fixupEdges<float>(*input, *output,
                                   [](float v) { return legacyedges::sigmoidTailTrusted(v, -51.0f); },
                                   [](float v) { return simdOps::GELU<float>::op(v, nullptr); }))

}  // namespace platforms
}  // namespace ops
}  // namespace sd
