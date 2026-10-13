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
// OneDNN implementation of legacy TRANSFORM_STRICT Mish (57): x * tanh(softplus(x)).
// Native: d1 * sd_tanh(sd_softplus(d1)), sd_softplus = max(0,x) + sd_log1p(sd_exp(-|x|)) (true
// log1p: softplus is accurate to ~1 ulp relative at every x) and sd_tanh<float> = (1 - p)/(1 + p),
// p = e^(-2y). Vendor: eltwise_mish evaluates x * (q - 1) / (q + 1), q = (1 + e^x)^2, with the
// exp argument clamped at 22.18 (beyond it the fraction is 1 in float).
// Error of each relative to the true mish, with oneDNN exp <= 2 ulp and libm <= 1 ulp:
//   vendor: e^x feeds q - 1 = e^x (2 + e^x), which loses relative accuracy as e^x -> 0: the
//           rounding of 1 + e^x (<= 6e-8) is amplified by q / (q - 1). At x = -1 (q = 1.871):
//           ~6e-7; at x = -2 (q = 1.283): ~1.06e-6; growing like e^-x below that.
//   native: 1 - p cancels as y = softplus(x) -> 0; one ulp of p is 6e-8 / (2y) relative:
//           1.0e-7 at x = -1 (y = 0.313), 2.7e-7 at x = -2, 4.5e-6 at x = -5.
//   Their difference is < 1e-6 relative on (-1, inf) (7.5e-7 at x = -1, < 3e-7 for x >= 0, where
//   both tanh factors are >= tanh(ln 2) = 0.6 and neither form cancels) and exceeds it from
//   x ~ -1.6 down, so the trusted domain is x > -1.
// x <= -1, NaN, +-inf and subnormals (the vendor JIT may flush them) are recomputed with
// simdOps::Mish.
//
// mish_bp: no op of that name exists (no CUSTOM_OP_IMPL / OP_IMPL(mish_bp) under
// ops/declarable/generic), so the backward worker that used to live here had no reachable
// registration and was removed.
//

#include <ops/declarable/platform/legacy_transform_edges.h>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP(
    TRANSFORM_STRICT, Mish, "MISH", dnnl::algorithm::eltwise_mish, 0.f, 0.f,
    legacyedges::fixupEdges<float>(*input, *output,
                                   [](float v) { return v > -1.0f && legacyedges::zeroOrNormalFinite(v); },
                                   [](float v) { return simdOps::Mish<float>::op(v, nullptr); }))

}  // namespace platforms
}  // namespace ops
}  // namespace sd
