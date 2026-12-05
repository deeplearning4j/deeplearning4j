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

//
//  @author sgazeos@gmail.com
//
#ifndef __MAX_POOLING_HELPERS__
#define __MAX_POOLING_HELPERS__
#include <array/NDArray.h>
#include <graph/Context.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// indices, when non-null, receives the TensorFlow MaxPoolWithArgmax flat-index contract: for an NHWC-logical input
// (b, y, x, c), the stored index is ((b*H + y)*W + x)*C + c when includeBatchInIndex is true, otherwise
// (y*W + x)*C + c. Ties resolve to the first max encountered in ascending (kh, kw) scan order.
SD_LIB_HIDDEN void maxPoolingFunctor(LaunchContext* context, graph::Context& block, NDArray* input,
                                     NDArray* values, const std::vector<LongType>& params, NDArray* indices,
                                     bool includeBatchInIndex = false);
}
}  // namespace ops
}  // namespace sd
#endif
