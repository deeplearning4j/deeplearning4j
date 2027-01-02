/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_CAPTUREDDEVICESCRATCH_H
#define LIBND4J_CAPTUREDDEVICESCRATCH_H

#include <algorithm>
#include <array/DataBuffer.h>
#include <cuda_runtime.h>
#include <graph/gpu/CapturedModuleRegistry.h>
#include <helpers/DebugHelper.h>

namespace sd {
namespace cuda {

/**
 * Release callback invoked by `sd::graph::modreg::retireResource` once no live
 * CUDA graph handle bakes `ptr`.
 */
inline void freeRetiredDeviceScratch(void* ptr) noexcept {
  if (ptr == nullptr) return;
  const cudaError_t err = cudaFree(ptr);
  if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
    (void)cudaGetLastError();
  }
}

/**
 * Pin a cached device scratch allocation whose raw pointer is about to be
 * baked into a CUDA graph kernel node while stream capture is active.
 *
 * Inside a DSP capture region (`DebugHelper::inCaptureRegion()`), the retain
 * is registered in `tl_capturedModules` so `NativeDynamicShapePlan` transfers
 * ownership to the resulting `CudaGraphReplayHandle`(s). When a subsequent
 * non-capturing call grows the scratch slot and calls
 * `retireCapturedDeviceScratch(oldPtr, stream)`, `cudaFree(oldPtr)` is
 * deferred until every graph that baked `oldPtr` has drained and destroyed its
 * `cudaGraphExec_t` (preventing use-after-free `cudaErrorIllegalAddress` on
 * graph replay without leaking VRAM after plan retirement).
 *
 * Outside a DSP capture region (raw `cudaStreamBeginCapture`), the pointer is
 * retained directly in `modreg` without touching `tl_capturedModules`, so
 * later non-capturing growth never frees memory baked into that graph.
 */
inline void retainCapturedDeviceScratch(void* ptr, bool capturing) {
  if (ptr == nullptr || !capturing) return;
  if (DebugHelper::inCaptureRegion()) {
    auto& mods = tl_capturedModules;
    if (std::find(mods.begin(), mods.end(), ptr) == mods.end()) {
      mods.reserve(mods.size() + 1);
      sd::graph::modreg::retainForHandle(ptr);
      mods.push_back(ptr);
    }
  } else {
    sd::graph::modreg::retainForHandle(ptr);
  }
}

inline void retainCapturedDeviceScratch(void* ptr, cudaStream_t* stream) {
  if (ptr == nullptr || stream == nullptr) return;
  if (!DebugHelper::streamIsBeingCaptured(stream)) return;
  retainCapturedDeviceScratch(ptr, true);
}

/**
 * Retire a previously cached device scratch buffer that is being replaced by a
 * larger allocation on a non-capturing stream.
 *
 * Synchronizes `stream` (when non-null) so any in-flight non-captured kernel
 * on that stream completes before `oldPtr` can be freed, then hands `oldPtr`
 * to `modreg::retireResource`: freed immediately if no captured graph holds a
 * retain on `oldPtr`, or deferred until the last owning graph handle dies.
 */
inline void retireCapturedDeviceScratch(void* oldPtr, cudaStream_t* stream) {
  if (oldPtr == nullptr) return;
  if (stream != nullptr) {
    (void)cudaStreamSynchronize(*stream);
  }
  sd::graph::modreg::retireResource(oldPtr, oldPtr, &freeRetiredDeviceScratch);
}

}  // namespace cuda
}  // namespace sd

#endif  // LIBND4J_CAPTUREDDEVICESCRATCH_H
