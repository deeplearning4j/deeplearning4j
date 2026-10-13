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
// OneDNN implementation of legacy TRANSFORM_STRICT Exp (23): eltwise_exp over the whole array,
// then the native sd_exp recomputes every element outside (-87, 88) and every NaN. sd_exp clamps
// its argument to [-88, 88]; oneDNN 3.8.1 exp overflows to +inf / flushes to 0 there and maps NaN
// to ~FLT_MAX. Inside (-87, 88) eltwise_exp equals expf to oneDNN ulp accuracy.
//
// The primitive is the shared eltwiseFwdMKLDNN worker (the per-file expMKLDNN copy and its local
// dtype helpers were identical to it).
//

#include <ops/declarable/platform/legacy_transform_edges.h>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP(
    TRANSFORM_STRICT, Exp, "EXP", dnnl::algorithm::eltwise_exp, 0.f, 0.f,
    legacyedges::fixupEdges<float>(*input, *output, [](float v) { return legacyedges::expTrusted(v); },
                                   [](float v) { return simdOps::Exp<float>::op(v, nullptr); }))

}  // namespace platforms
}  // namespace ops
}  // namespace sd
