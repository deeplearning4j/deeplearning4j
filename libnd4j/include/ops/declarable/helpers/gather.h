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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 07.03.2019
//

#ifndef LIBND4J_GATHER_H
#define LIBND4J_GATHER_H
#include <array/NDArray.h>

namespace sd {
namespace ops {
namespace helpers {

// checkIndices: the op was asked to check its indices. Host-actual indices are checked by the caller on the host.
// On CUDA the kernels are armed with the device's KernelStatusRecord whenever checkIndices is set, whatever the
// indices' residency, so a kernel captured over host-actual indices still records a device-written out-of-range
// index on a later replay (KERNEL_STATUS_GATHER_INDEX). The helper publishes the record only when the indices
// are not host-actual (an armed kernel over host-checked indices cannot record); a replay publishes at the plan
// exit. Out-of-range indices gather a zero slice either way (ADR 0128). CPU indices are always host-actual, so
// the caller's host check is the whole CPU check.
SD_LIB_HIDDEN void gather(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output,
                          const std::vector<LongType>& intArgs, const bool checkIndices = false);

}
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_GATHER_H
