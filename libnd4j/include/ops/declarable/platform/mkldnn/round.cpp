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
// OneDNN eltwise_round rounds half to EVEN (round_fwd = nearbyintf; the JIT uses vroundps with
// the round-to-nearest-even immediate). That is legacy TRANSFORM_STRICT Rint (48, sd_rint =
// rintf), not legacy Round (4, sd_round = roundf, half AWAY from zero: Round(2.5) = 3,
// Rint(2.5) = 2). Registered as Rint: exact over the whole domain (+-0, +-inf and NaN pass
// through), so no edge fix-up.
//

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD(TRANSFORM_STRICT, Rint, "RINT", dnnl::algorithm::eltwise_round, 0.f, 0.f)

}  // namespace platforms
}  // namespace ops
}  // namespace sd
