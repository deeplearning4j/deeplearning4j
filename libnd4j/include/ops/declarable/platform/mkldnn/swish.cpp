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
// OneDNN implementation of legacy TRANSFORM_STRICT Swish (43): x * sigmoid(x).
// eltwise_swish with alpha = 1 is s * logistic(s), logistic(s) = 1 / (1 + expf(-s)) -- the native
// formula. The native sigmoid uses sd_exp, which clamps its argument at 88, so the negative tail
// x <= -87 (where oneDNN's logistic returns 0 and the native one 1 / (1 + e^88)), NaN, +-inf and
// subnormals are recomputed with simdOps::Swish.
//

#include <ops/declarable/platform/legacy_transform_edges.h>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP(
    TRANSFORM_STRICT, Swish, "SWISH", dnnl::algorithm::eltwise_swish, 1.0f, 0.f,
    legacyedges::fixupEdges<float>(*input, *output,
                                   [](float v) { return legacyedges::sigmoidTailTrusted(v, -87.0f); },
                                   [](float v) { return simdOps::Swish<float>::op(v, nullptr); }))

}  // namespace platforms
}  // namespace ops
}  // namespace sd
