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

#ifndef LIBND4J_HELPERS_GATED_DELTA_NET_BLOCK_H
#define LIBND4J_HELPERS_GATED_DELTA_NET_BLOCK_H

#include <ops/declarable/helpers/helpers.h>

namespace sd {
namespace ops {
namespace helpers {

SD_LIB_HIDDEN void gatedDeltaNetBlock(LaunchContext* context,
                                       NDArray* x, NDArray* Wqkv, NDArray* Wbeta,
                                       NDArray* Wgate, NDArray* Wout,
                                       NDArray* convWeight, NDArray* convBias,
                                       NDArray* stateIn,
                                       NDArray* output, NDArray* recurrentStateOut, NDArray* convStateOut,
                                       int numHeads, int headDimK, int headDimV, double rmsEps);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
