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

/**
 * Backend primitives behind the DataTransferManager test hooks (dtmTransfer, dtmCopyArray, dtmControl,
 * dtmAllocate, dtmRelease in NativeOps.h).
 *
 * The hooks are backend-neutral (legacy/impl/NativeOps_transfer_shared.cpp). Each backend implements these
 * primitives with its own runtime, in legacy/{cuda,cpu,vulkan}/NativeOps_transfer, and none of them goes
 * through the manager, so the tests can check the manager against them. Internal: the JavaCPP presets do not
 * parse this header.
 */

#ifndef LIBND4J_NATIVE_OPS_TRANSFER_HOOKS_H
#define LIBND4J_NATIVE_OPS_TRANSFER_HOOKS_H

#include <cstddef>
#include <functional>

namespace sd {
namespace transferhooks {

/**
 * Copies `bytes` from `src` to `dst` and waits for the copy, bypassing the manager. CUDA copies on a new
 * non-blocking stream of `device` (the current device when negative); Vulkan copies through the memory pool on
 * the copy stream of the device that owns the allocation, treating pinned host memory as host memory; CPU moves
 * host memory. Throws on failure.
 */
void rawCopy(int device, void* dst, const void* src, size_t bytes);

/**
 * Runs `body` inside a thread-local stream capture and discards what was recorded. The capture is ended even
 * when `body` throws; the body's exception is rethrown once the capture has ended cleanly, and a capture that
 * cannot begin or end cleanly is an error. A backend without stream capture throws without running `body`.
 */
void runInStreamCapture(const char* hook, const std::function<void()>& body);

/** Clears the runtime's sticky error for the calling thread and returns it (0 when there was none). */
int takeRuntimeError();

/**
 * How the runtime classifies `pointer`: `type` uses CUDA's cudaMemoryType values (0 = unknown to the runtime,
 * 1 = host, 2 = device, 3 = managed) and `device` is the owning device as the runtime reports it. Pinned host
 * memory is host memory, including on a Vulkan device whose only memory type is device-local.
 */
void pointerAttributes(const void* pointer, int* type, int* device);

/** Waits for all work queued on `device` (the current device when negative). Throws on failure. */
void synchronizeDevice(int device);

/** The device the runtime has current on the calling thread. */
int currentRuntimeDevice();

/**
 * Allocates and frees device memory on `device` directly from the runtime. Both throw on failure; Vulkan also
 * refuses to release pinned host memory.
 */
void* rawAllocate(int device, size_t bytes);
void rawRelease(int device, void* pointer);

}  // namespace transferhooks
}  // namespace sd

#endif  // LIBND4J_NATIVE_OPS_TRANSFER_HOOKS_H
