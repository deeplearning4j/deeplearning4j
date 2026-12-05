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

#ifndef LIBND4J_EXECUTION_CUDA_VENDORWORKSPACE_H
#define LIBND4J_EXECUTION_CUDA_VENDORWORKSPACE_H

#include <execution/LaunchContext.h>
#include <helpers/PointersManager.h>

namespace sd {

// ADR-0159 B6 item (A). RAII scratch-buffer allocation for vendor backends that share
// CudaMemoryPool's ZLUDA-registered allocation domain (cuDNN, cuSOLVER). Wraps
// PointersManager::allocateDevMem -- NOT a new allocator -- so every call site gets the SAME
// policy that one already implements: stream-ordered allocation from CudaMemoryPool when no
// capture is active, a bump allocator over the capture workspace when one is (so device pointers
// baked into graph nodes stay valid on replay), and a closed failure when a capture is active with
// no capture workspace set (helpers/cuda/PointersManager.cu's allocateDevMem). cuDNN's call sites
// (cudnnPrimitives.cu) already got this policy by constructing a PointersManager directly.
// cuSOLVER's poolScratch (lup.cu, svd.cu) calls
// memory::CudaMemoryPool::getInstance().allocate() directly instead of going through
// PointersManager -- NOT a capture-safety gap (CudaMemoryPool::allocate() itself already has the
// identical capture-workspace bump-allocator branch, verified by reading it: memory/cuda/
// CudaMemoryPool.cu ~780-839; PointersManager::allocateDevMem's non-capture branch calls this same
// pool.allocate() underneath). The real justification for routing cuSOLVER through this type is
// EXCEPTION SAFETY: poolScratch's manual pool.allocate()+pool.free() pairing leaks the scratch
// buffer whenever a cuSOLVER status check THROWs between the two calls (several call sites check
// status and throw immediately after allocating, before the matching free is reached). RAII
// release on scope exit -- normal return or exception unwind alike -- closes that leak. The release
// stays stream-ordered on both paths: ~PointersManager() frees every tracked pointer via the same
// pool.free(ptr, deviceId, stream) a manual pairing would have called, never a synchronous free
// (a synchronous free racing in-flight async solver work was the historical err700 root).
//
// Does NOT cover MIOpen: MIOpen's own Workspace (ops/declarable/platform/miopen/miopenBridge.cpp)
// is HIP-native (hipMallocAsync / an event-guarded cache / fail-closed under capture when neither
// is available) by design, not an oversight -- its own doc comment explains why it cannot route
// through CudaMemoryPool: those pointers never reach a ZLUDA kernel launch, so they need no
// registration in ZLUDA's allocation map, the reason CudaMemoryPool allocates via cudaMalloc in the
// first place. MIOpen keeps its own implementation; it already satisfies the same RAII/stream-
// ordered/fail-closed-under-capture contract this type expresses for the CUDA family.
class VendorWorkspace {
 public:
  // `what` is forwarded to PointersManager for its own diagnostics (exception messages, etc.);
  // pass a short label describing the call site (e.g. "LU workspace", matching cuSOLVER's existing
  // poolScratch labels).
  // `context` is `const` to match PointersManager's own constructor (PointersManager.h) --
  // every existing call site passes a non-const `LaunchContext*` (NDArray::getContext() / the op's
  // own context argument), which converts to `const LaunchContext*` for free, but at least one
  // call site (cudnnPrimitives.cu's reduceTensorCUDNN, whose own `context` parameter is `const
  // LaunchContext*`) only has a const pointer to give. Mutable here would have rejected it.
  VendorWorkspace(const LaunchContext* context, size_t byteCount, const char* what)
      : _manager(context, what), _data(byteCount > 0 ? _manager.allocateDevMem(byteCount) : nullptr) {}

  VendorWorkspace(const VendorWorkspace&) = delete;
  VendorWorkspace& operator=(const VendorWorkspace&) = delete;

  void* data() const { return _data; }

 private:
  PointersManager _manager;
  void* _data;
};

}  // namespace sd

#endif  // LIBND4J_EXECUTION_CUDA_VENDORWORKSPACE_H
