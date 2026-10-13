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
// OneDNN implementation of legacy TRANSFORM_STRICT Log (24): eltwise_log (logf to oneDNN ulp
// accuracy) over the whole array; the native p_log recomputes every element that is not a
// positive normal finite number (0 -> log(SD_EPSILON), negatives, subnormals, +inf, NaN).
//

#include <ops/declarable/platform/legacy_transform_edges.h>

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD_FIXUP(
    TRANSFORM_STRICT, Log, "LOG", dnnl::algorithm::eltwise_log, 0.f, 0.f,
    legacyedges::fixupEdges<float>(*input, *output, [](float v) { return legacyedges::normalPositive(v); },
                                   [](float v) { return simdOps::Log<float>::op(v, nullptr); }))

}  // namespace platforms
}  // namespace ops
}  // namespace sd
