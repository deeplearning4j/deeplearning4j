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
// Process-lifetime failure counters for persistent device allocations.
//
// allocateDirect() and the per-plan cuBLAS capture workspace both degrade
// instead of throwing when the device is out of memory (callers fall back or
// retry). These counters make every such failure observable through
// NativeOps (getDirectAllocationFailureCount / getCublasWorkspaceAllocation-
// FailureCount) without depending on bounded log output or DSP diagnostics
// being enabled. Kept out of CudaMemoryPool.h on purpose: that header is
// reached from op_boilerplate.h, so touching it rebuilds the whole library.
//
// Definitions live in CudaMemoryPool.cu.
//

#ifndef LIBND4J_DEVICEALLOCATIONFAILURECOUNTERS_H
#define LIBND4J_DEVICEALLOCATIONFAILURECOUNTERS_H

#include <cstdint>

namespace sd {
namespace memory {

/** Record one failed CudaMemoryPool::allocateDirect on deviceId. */
void recordDirectAllocationFailure(int deviceId);

/** Failed allocateDirect calls on deviceId; deviceId < 0 sums every device. */
uint64_t directAllocationFailureCount(int deviceId);

/** Record one failed per-plan cuBLAS capture-workspace allocation on deviceId. */
void recordCublasWorkspaceAllocationFailure(int deviceId);

/** Failed cuBLAS workspace allocations on deviceId; deviceId < 0 sums every device. */
uint64_t cublasWorkspaceAllocationFailureCount(int deviceId);

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_DEVICEALLOCATIONFAILURECOUNTERS_H
