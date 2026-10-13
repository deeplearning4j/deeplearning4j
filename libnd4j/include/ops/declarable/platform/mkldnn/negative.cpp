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
// OneDNN implementation of legacy TRANSFORM_SAME Neg (3): z = -x.
// eltwise_linear computes alpha * x + beta as one FMA. beta must be -0.0f, not 0.0f: with
// beta = +0, x = +0 gives -0 + +0 = +0, but native Neg gives -0. With beta = -0:
//   x = +0 -> -0 + -0 = -0;  x = -0 -> +0 + -0 = +0;  every other x -> -x exactly;
// NaN stays NaN. So the kernel equals simdOps::Neg bit for bit over the whole domain.
//

#include "mkldnnEltwise.h"

namespace sd {
namespace ops {
namespace platforms {

DEFINE_MKLDNN_LEGACY_ELTWISE_FWD(TRANSFORM_SAME, Neg, "NEG", dnnl::algorithm::eltwise_linear, -1.0f, -0.0f)

}  // namespace platforms
}  // namespace ops
}  // namespace sd
