/******************************************************************************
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
// Capture-safe helper functions for ExtraArguments.
//
// ExtraArguments.cpp is compiled by GCC but needs access to NVCC-defined
// thread_local variables (tl_graphExecutionActive, tl_captureWorkspace, etc.).
// GCC and NVCC have incompatible TLS models on Linux, so direct extern access
// from .cpp files causes linker errors. These thin wrappers live in a .cu file
// (compiled by NVCC) and provide the same functionality via function calls.
//

#include <array/ExtraArguments_cuda.h>
#include <cuda_runtime.h>
#include <array/DataBuffer.h>
#include <execution/AffinityManager.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/op_boilerplate.h>

#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace sd {

// Forward declarations — definitions follow after the backend-owned provider.
bool extraArgsCaptureActive();
void extraArgsCaptureH2D(void* dst, const void* src, size_t bytes);

}  // namespace sd

SD_BACKEND_ABI_NAMESPACE_BEGIN
namespace extra_args_detail {

namespace {

// The stream an extra-args buffer is used on, recorded when it is allocated. Its consumers are
// the kernels of the op that owns the ExtraArguments, launched on the same LaunchContext launch
// stream the upload (extraArgsCaptureH2D) is enqueued on, so a stream-ordered free on that
// stream is ordered after its last use. A null-stream free let the pool pick the stream
// (tl_dspExecutionStream first, then the default context stream), which is not the launch
// stream during DSP gap execution or under a composite capture scope.
struct ExtraArgsDeviceUse {
  cudaStream_t stream;
  int deviceId;
};

std::mutex& extraArgsUseMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<void*, ExtraArgsDeviceUse>& extraArgsUses() {
  static std::unordered_map<void*, ExtraArgsDeviceUse> uses;
  return uses;
}

cudaStream_t extraArgsLaunchStream() {
  auto* sp = sd::LaunchContext::defaultContext()->getCudaStream();
  cudaStream_t fallback = (sp != nullptr) ? *sp : nullptr;
  return sd::DebugHelper::captureSafeStream(fallback);
}

}  // namespace

void* extraArgsAllocDevice(size_t bytes) {
  int deviceId = sd::AffinityManager::currentDeviceId();
  auto ptr = sd::memory::CudaMemoryPool::getInstance().allocate(bytes, deviceId);
  if (!ptr) THROW_EXCEPTION("ExtraArguments: CudaMemoryPool::allocate failed");
  const cudaStream_t launchStream = extraArgsLaunchStream();
  std::lock_guard<std::mutex> lock(extraArgsUseMutex());
  extraArgsUses()[ptr] = ExtraArgsDeviceUse{launchStream, deviceId};
  return ptr;
}

void extraArgsFreeDevice(void* ptr) {
  if (ptr == nullptr) return;
  ExtraArgsDeviceUse use{nullptr, -1};
  bool recorded = false;
  {
    std::lock_guard<std::mutex> lock(extraArgsUseMutex());
    auto it = extraArgsUses().find(ptr);
    if (it != extraArgsUses().end()) {
      use = it->second;
      recorded = true;
      extraArgsUses().erase(it);
    }
  }
  if (!recorded) {
    // Not allocated through extraArgsAllocDevice in this backend: free on the current launch stream.
    use.deviceId = sd::AffinityManager::currentDeviceId();
    use.stream = extraArgsLaunchStream();
  }
  sd::memory::CudaMemoryPool::getInstance().free(ptr, use.deviceId, use.stream);
}

void extraArgsCopyH2DDispatch(void* dst, const void* src, size_t bytes) {
  // extraArgsCaptureH2D is defined in namespace sd (below, in the same TU), not in
  // extra_args_detail. One path for capture and eager execution, and no host wait:
  //  - the copy is enqueued on the launch stream the kernels consuming dst run on
  //    (captureSafeStream of the LaunchContext stream, which is the DSP gap stream during
  //    replay), so stream order publishes dst to them;
  //  - dst is freed through CudaMemoryPool on that same launch stream (stream-ordered free);
  //  - an eager pageable H2D source is staged by cudaMemcpyAsync before it returns, so the
  //    caller may delete[] src right away; a RECORDED copy is staged in the pinned capture host
  //    workspace by extraArgsCaptureH2D.
  // Nothing reads dst on the host, so the former stream sync here was not a readback barrier
  // (and under composite capture it hit a capturing stream).
  ::sd::extraArgsCaptureH2D(dst, src, bytes);
}

}  // namespace extra_args_detail
SD_BACKEND_ABI_NAMESPACE_END

namespace sd {

bool extraArgsCaptureActive() {
  // True during per-group CUDA graph capture, where extra-args device memory comes from the
  // capture workspace. tl_compositeCaptureStream is not included: that scope only routes async
  // work onto the composite stream (DebugHelper::captureSafeStream).
  return tl_graphExecutionActive;
}

void* extraArgsCaptureDevAlloc(size_t bytes) {
  if (!tl_graphExecutionActive || tl_captureWorkspace == nullptr) return nullptr;
  size_t aligned = (bytes + 255) & ~255ULL;
  if (tl_captureWorkspaceOffset + aligned > tl_captureWorkspaceSize) return nullptr;
  void* ptr = static_cast<char*>(tl_captureWorkspace) + tl_captureWorkspaceOffset;
  tl_captureWorkspaceOffset += aligned;
  tl_captureWorkspaceExtraArgsBytes += aligned;
  return ptr;
}

void* extraArgsCaptureHostAlloc(size_t bytes) {
  if (!tl_graphExecutionActive || tl_captureHostWorkspace == nullptr) return nullptr;
  size_t aligned = (bytes + 255) & ~255ULL;
  if (tl_captureHostWorkspaceOffset + aligned > tl_captureHostWorkspaceSize) return nullptr;
  void* ptr = static_cast<char*>(tl_captureHostWorkspace) + tl_captureHostWorkspaceOffset;
  tl_captureHostWorkspaceOffset += aligned;
  return ptr;
}

void extraArgsCaptureH2D(void* dst, const void* src, size_t bytes) {
  // Record onto the active capture stream (per-group / composite / ground-truth), else the
  // LaunchContext default — never cudaStreamPerThread here. Authority: DebugHelper::
  // captureSafeStream. Routing through it also avoids a STALE tl_graphCaptureStream between
  // merged groups (per-group flag cleared but the pointer may linger).
  auto* sp = LaunchContext::defaultContext()->getCudaStream();
  cudaStream_t fallback = (sp != nullptr) ? *sp : nullptr;
  cudaStream_t stream = DebugHelper::captureSafeStream(fallback);
  if (stream == nullptr) {
    THROW_EXCEPTION("extraArgsCaptureH2D: no launch stream is available for the extra-args upload");
  }
  if (bytes == 0) return;

  const void* h2dSrc = src;
  // A copy on a capturing stream is RECORDED (src baked into the graph), whichever capture scope
  // is active; the per-group flag alone missed a capturing composite stream.
  const bool recorded = tl_graphExecutionActive || DebugHelper::streamIsCapturing(&stream);
  if (recorded) {
    // Under per-group capture this cudaMemcpyAsync is recorded as a graph node with `src`
    // baked in as the source address — it is NOT executed now. The only caller,
    // ExtraArguments::convertAndCopy(), heap-allocates `src` with `new T[]` and calls
    // `delete[]` immediately after extraArgsCopyH2DDispatch() returns, i.e. before this
    // capture is ever replayed. Every replay therefore read freed/reused heap memory for
    // the op's extra args. extraArgsCaptureHostAlloc() bump-allocates from the plan's
    // pinned capture host workspace, which the replay handle adopts and which outlives
    // this call — the same hazard and the same fix already applied in
    // PointersManager::replicatePointer() and the ConstantHelper capture H2D path.
    void* staged = extraArgsCaptureHostAlloc(bytes);
    if (staged == nullptr) {
      THROW_EXCEPTION(
          "extraArgsCaptureH2D: capture host workspace unavailable or exhausted while staging "
          "extra-args bytes; refusing to record a copy with a short-lived host source");
    }
    std::memcpy(staged, src, bytes);
    h2dSrc = staged;
  }
  // Through CudaMemoryPool: dst is pool memory (extraArgsAllocDevice), so the copy honours its
  // allocation readiness on this stream.
  cudaError_t res = memory::CudaMemoryPool::memcpyAsync(dst, h2dSrc, bytes, cudaMemcpyHostToDevice, stream);
  if (res != cudaSuccess) {
    std::string message = std::string("extraArgsCaptureH2D: extra-args upload failed: ") + cudaGetErrorString(res);
    THROW_EXCEPTION(message.c_str());
  }
}

}  // namespace sd
