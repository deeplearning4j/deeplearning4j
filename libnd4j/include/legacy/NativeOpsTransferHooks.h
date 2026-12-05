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

/**
 * dtmControl operation 23 (INC-d7726c13d4fd): a pool stream-capture hold for the dirty-free-stream tests. `action`:
 * 0 begins an own hold on `device` (a private stream gets a pool free, then a ThreadLocal capture of it is opened with a
 * plain begin and left open on the calling thread); 1 ends the calling thread's hold and reports result[0] = 1 when the
 * capture survived, result[1] = the cudaStreamEndCapture code, result[2] and result[3] = pool bytes in use at begin
 * and after the owner's reclaim, result[5] = the claim depth the release left (0 = released, -1 = the hold was
 * unclaimed); 2 abandons an open hold; 3 publishes a private stream that carries a pool free, for other threads; 4 begins
 * a capture of the published stream the way the capture guard does: claim FIRST (it waits for pool host syncs in flight
 * on the stream), then begin; result[1] = 1 when the stream gate (7) was blocking when the begin returned; 5 reports
 * result[1] = published stream still tracked, [2] claimed streams, [3] pool host syncs in flight, [4] claimed-stream
 * skips, [5] capture-query skips, [6] the gate is blocking, [7] pool bytes in use, [8] refused re-entrant claims;
 * 6 destroys the published stream; 7 holds the published stream at a host function until 8 opens it. Slot 0 of
 * actions 4 and 5 is unused. 9 holds the calling thread's launch stream on `device` at a host function until 10 opens
 * it; 11 reports result[0] = 1 while that gate is blocking (a call that returns then did not host-wait for work queued
 * behind it). Valid actions are 0 to 11. CUDA only: the other backends throw.
 */
void poolCaptureHold(int device, int action, double* result);

}  // namespace transferhooks
}  // namespace sd

#endif  // LIBND4J_NATIVE_OPS_TRANSFER_HOOKS_H
