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

#ifndef __ADAPTIVE_POOLING2D_BP_BP_HELPERS__
#define __ADAPTIVE_POOLING2D_BP_BP_HELPERS__
#include <array/NDArray.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// Second-order gradient of adaptive_maxpool2d_bp w.r.t. its own gradOut input. gradIn is linear
// in gradOut for fixed x (gradIn = scatter of gradOut to x's per-window argmax positions), so its
// adjoint w.r.t. gradOut is the dual gather: for each output window, sum u (shaped like x) over
// every position tied for that window's max in x. Derives the window geometry (kernel/stride)
// from x's own runtime H/W, the same formula adaptive_maxpool2d itself uses - no static kernel
// size is needed from the caller.
SD_LIB_HIDDEN void adaptiveMaxPool2dBpBp(sd::LaunchContext* context, NDArray* x, NDArray* u, NDArray* dGradOut,
                                         sd::LongType outputH, sd::LongType outputW, bool isNCHW);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
