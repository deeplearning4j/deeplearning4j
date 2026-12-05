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
// ADR-0159: cuDNN's NORM/1 LOCAL_RESPONSE_BP (lrn_bp) delegation rows. lrn.cu defines them
// (cudnnLRNCrossChannelBackward over lrnBackwardRegionMapping); cudnnOps.cu registers them.
//

#ifndef SD_CUDNN_LRN_PRIMITIVES_H
#define SD_CUDNN_LRN_PRIMITIVES_H

#include <graph/dispatch/DelegationBackend.h>

#include <vector>

namespace sd {
namespace ops {
namespace platforms {

// lrn_bp, HALF (FLOAT32 compute), FLOAT32 and DOUBLE, on api "cudnn.lrn".
std::vector<kernelspec::DelegatedOp> cudnnLrnBackwardRows();

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNN_LRN_PRIMITIVES_H
