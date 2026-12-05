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
//  @author raver119@gmail.com
//
#include <array/CudaPointerDeallocator.h>
#include <array/DataBuffer.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>

namespace sd {

void CudaPointerDeallocator::release(void *ptr) {
  if (ptr == nullptr) return;

  // Check if this pointer is within an active capture workspace before doing anything.
  // Capture workspace interior pointers can't be freed individually — the workspace
  // is a single cudaMalloc block used as a bump allocator during CUDA graph capture.
  // This guard catches frees AFTER capture ends (when tl_graphExecutionActive is false).
  if (memory::CudaMemoryPool::getInstance().isInCaptureWorkspace(ptr)) {
    return;  // No-op — managed by workspace lifecycle
  }

  // During CUDA graph capture, cudaPointerGetAttributes() is a synchronous
  // driver query that invalidates the capture (error 901). Skip the attributes
  // check and free directly through CudaMemoryPool. cudaFreeAsync() is
  // stream-ordered and safe during capture in relaxed mode.
  if (tl_graphExecutionActive) {
    int dev;
    cudaGetDevice(&dev);
    memory::CudaMemoryPool::getInstance().free(ptr, dev, nullptr);
    return;
  }

  // Check if this is a valid device pointer before freeing
  cudaPointerAttributes attributes;
  cudaError_t result = cudaPointerGetAttributes(&attributes, ptr);

  if (result == cudaSuccess) {
    if (attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged) {
      // CRITICAL FIX: Use the device ID from attributes, not the current device!
      // The pointer was allocated on attributes.device, not necessarily the current device.
      // Using the wrong device ID can cause heap corruption when freeing cross-device pointers.
      int deviceId = attributes.device;
      memory::CudaMemoryPool::getInstance().free(ptr, deviceId, nullptr);
    } else if (attributes.type == cudaMemoryTypeHost) {
      // Pinned host memory from CudaMemoryPool::allocateFailover()'s cudaMallocHost fallback.
      // CudaMemoryPool::free() checks hostAllocations_ and routes to cudaFreeHost().
      // Without this, pinned host pointers would be silently leaked here.
      int dev;
      cudaGetDevice(&dev);
      memory::CudaMemoryPool::getInstance().free(ptr, dev, nullptr);
    }
    // Don't free other types (unregistered host, constant memory, etc.)
  } else {
    // Clear the error and don't try to free this pointer. Deallocator-reachable -> noexcept.
    DebugHelper::clearExpectedCudaErrorNoexcept(result, "CudaPointerDeallocator::release: cudaPointerGetAttributes failed");
  }
}
}  // namespace sd
