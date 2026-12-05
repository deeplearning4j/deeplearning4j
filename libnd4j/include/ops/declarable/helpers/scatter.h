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
//  @author raver119@gmail.com
//

#ifndef DEV_TESTS_SCATTER_H
#define DEV_TESTS_SCATTER_H
#include <array/NDArray.h>

namespace sd {
namespace ops {
namespace helpers {
// checkIndices: the op was asked to check its indices. Host-actual indices are checked by the caller on the host
// (checkIndices() below). On CUDA the kernels are armed with the device's KernelStatusRecord whenever checkIndices
// is set, whatever the indices' residency, so a kernel captured over host-actual indices still records a
// device-written out-of-range index on a later replay (KERNEL_STATUS_SCATTER_INDEX / KERNEL_STATUS_SCATTER_ND_INDEX).
// The helper publishes the record only when the indices are not host-actual; a replay publishes at the plan exit.
// An out-of-range row's update is dropped either way. CPU indices are always host-actual, so the caller's host
// check is the whole CPU check.
SD_LIB_HIDDEN void scatter(LaunchContext* context, pairwise::Ops op, NDArray& indices, NDArray& updates,
                           NDArray& output, const bool lock, const bool checkIndices = false);

SD_LIB_HIDDEN void scatterND(LaunchContext* context, pairwise::Ops op, NDArray& indices,
                             NDArray& updates, NDArray& output, const bool lock, const bool checkIndices = false);

SD_LIB_HIDDEN void scatterForLoss(LaunchContext* context, NDArray& indices, NDArray& updates, NDArray& output,
                                  const bool calcGrad);

// Host count of out-of-range indices. `indices` must be host-actual (callers test isActualOnHostSide() first): it
// reads the host buffer only, never device memory, and never synchronizes.
SD_LIB_HIDDEN LongType checkIndices(LaunchContext* context, NDArray& indices, NDArray& output,
                                        const int axis = -1);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // DEV_TESTS_SCATTER_H
