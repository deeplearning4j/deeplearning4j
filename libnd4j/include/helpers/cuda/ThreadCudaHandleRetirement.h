/* ******************************************************************************
 *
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
// Thread-exit-safe retirement queue for CUDA driver handles owned by thread_local objects.
//
// THE PROBLEM: a thread_local C++ object's destructor runs during the exiting thread's own TLS
// teardown (glibc's __call_tls_dtors), which runs BEFORE glibc invokes pthread-key destructors
// (__nptl_deallocate_tsd) — the mechanism libcuda uses to register its own per-thread cleanup.
// Calling back into the CUDA driver (cudaSetDevice, cudaEventDestroy, cudaStreamDestroy, ...)
// from a thread_local destructor can leave libcuda's per-thread state in a condition that
// libcuda's OWN later-run pthread-key destructor then deadlocks on.
//
// Confirmed live with gdb on a hung CudaDataBufferCopyTest fork
// (asyncCopyFromViewSurvivesSourceOwnerClose's short-lived "cuda-copy-source-owner-close" closer
// thread, which calls deleteDataBuffer and exits immediately after, formerly destroying CUDA
// events/streams directly from thread_local destructors in DataBuffer.cu/CudaMemoryPool.cu): the
// exiting thread's stack was __nptl_deallocate_tsd -> an unsymbolized libcuda per-thread
// destructor -> sem_wait, permanently blocked waiting on a second, libcuda-spawned worker thread
// that was itself spinning forever in sched_yield inside libcuda (R state, 1000+s CPU) — and that
// pair then wedged a global libcuda lock that every other thread touching CUDA in the process
// (including the next closer thread's plain cudaSetDevice, and the main thread's unrelated
// cudaStreamCreateWithFlags) piled up behind. Both GPUs stayed at 0% utilization throughout: this
// is a host-side driver deadlock, not a stuck kernel.
//
// THE FIX: a thread_local object's destructor must never call a CUDA API. Instead it calls
// retireEvent/retireStream/retirePinnedHostPointer below — a plain mutex + vector push, zero CUDA
// calls, safe during TLS teardown — then returns. A separate, bounded drainRetiredThreadCudaHandles()
// performs the actual cudaEventDestroy/cudaStreamDestroy/pool free on a thread that is guaranteed
// not to be mid-exit. CUDA documents destroying an event/stream before its last recorded work
// completes as well-defined (the resource is released once that work finishes), so deferring to a
// later live thread doesn't change correctness, only which thread performs the call.
//
// CALL DISCIPLINE:
//   - retireEvent / retireStream / retirePinnedHostPointer: call ONLY from a thread_local
//     destructor (or anywhere a raw handle must survive uncertain thread-exit timing). These do
//     no CUDA work at all — just a mutex-guarded push — so they are always safe, including during
//     TLS teardown and during CUDA graph capture.
//   - drainRetiredThreadCudaHandles(callerStream): call ONLY from a hot, always-live call site
//     reached by threads actively doing real CUDA work on `callerStream` (e.g. DataBuffer's
//     tryOrderOn(), NativeDynamicShapePlan's cross-device order/relay acquisition,
//     PointersManager's PinnedUploadRing::stage()) — NEVER from a thread_local destructor, and
//     NEVER from CudaMemoryPool::orderStreamAfter()/free(): the pinned-pointer branch below calls
//     back into CudaMemoryPool::getInstance().free(), which free()'s only other caller
//     (CudaMemoryPool::free() itself, via orderStreamAfter()) reaches while already holding
//     CudaMemoryPool's own directAllocMutex_ — a self-deadlock on that non-recursive mutex if the
//     retired pointer is not in hostAllocations_. The retirement queue is global, so DataBuffer /
//     PointersManager / NativeDynamicShapePlan drain it just as well; CudaMemoryPool.cu must never
//     call this function.
//   - It is cheap when nothing is retired (a single relaxed atomic load, no mutex), re-entrancy
//     safe (a thread_local guard makes a recursive call on the same thread — e.g. drain -> pool
//     free -> some future call path back into drain — a no-op instead of corrupting state or
//     deadlocking), and capture-safe: it is a no-op while the calling thread is mid-capture with
//     respect to `callerStream`, per callerStreamCaptures() below (built on
//     sd::DebugHelper::inGraphCapture, the single capture-state authority) — destroying/freeing
//     while capturing is illegal, so retired handles simply wait for a later non-capturing call.
//     A call site with more than one relevant stream (e.g. tryOrderOn's signaller/waiter) must
//     check callerStreamCaptures() on EACH stream itself and skip the drain call entirely if
//     either reports true, since drainRetiredThreadCudaHandles(stream) only gates on the one
//     stream it is given.
//
#ifndef LIBND4J_HELPERS_CUDA_THREAD_CUDA_HANDLE_RETIREMENT_H_
#define LIBND4J_HELPERS_CUDA_THREAD_CUDA_HANDLE_RETIREMENT_H_

#include <cuda_runtime.h>

#include <cstddef>

namespace sd {
namespace memory {

// Retire a CUDA event for later cudaEventDestroy on `device`. No-op if event is nullptr.
void retireEvent(cudaEvent_t event, int device);

// Retire a CUDA stream for later cudaStreamDestroy on `device`. No-op if stream is nullptr.
void retireStream(cudaStream_t stream, int device);

// Retire a pinned-host pointer for later CudaMemoryPool free. `device` is only used to select
// the device to cudaSetDevice to before freeing (matches the original call sites' behavior); the
// pool itself is told device=-1 (host memory, not device-specific), matching prior behavior.
// If `waitOnEvent` is non-null, ownership of that event transfers here too: the drain waits on
// it (cudaStreamWaitEvent on the legacy stream) before freeing the pointer, then destroys it —
// preserving the original "free only after the last recorded upload completes" ordering without
// any CUDA call from the retiring (possibly exiting) thread.
void retirePinnedHostPointer(void* pointer, int device, cudaEvent_t waitOnEvent);

// Retire a CudaMemoryPool-allocated DEVICE pointer (e.g. ContextBuffers' _allocationPointer /
// _reductionPointer, both allocated via CudaMemoryPool::allocateLocalAsync) for later
// CudaMemoryPool::free(pointer, device, releaseStream) on `device` — the exact call the original
// synchronous call sites made directly, just performed later by a live thread instead of from a
// thread_local destructor. Unlike retirePinnedHostPointer, `device` IS passed through to the pool
// as the owning device (this is device memory, not host memory). `releaseStream` is captured by
// value only — this facility never destroys/dereferences it, only hands the value to
// CudaMemoryPool::free() for ordering, so it is safe to pass a stream the caller leaks/retires
// separately (e.g. ContextBuffers' exec stream, which this facility does NOT destroy — see
// retireStream's contract — because ContextBuffers deliberately never destroys that stream at
// all, only untracks it via CudaMemoryPool::removeDirtyStream(), itself a mutex-only call safe to
// make directly from a thread_local destructor). No-op if pointer is nullptr.
void retireDevicePoolPointer(void* pointer, int device, cudaStream_t releaseStream);

// Retire a RAW cudaHostAlloc'd pointer (NOT allocated via CudaMemoryPool::allocatePinnedHost, so
// it must NOT be routed through retirePinnedHostPointer/CudaMemoryPool::free: that path only
// recognizes pointers present in the pool's own hostAllocations_ map, and silently mis-handles
// anything else) for a later raw cudaFreeHost(pointer) on a live thread. `device` matches the
// original call site's behavior of cudaSetDevice'ing there first out of caution before freeing.
// No-op if pointer is nullptr.
void retireRawPinnedHostPointer(void* pointer, int device);

// Whether `stream` should be treated as currently capturing for the purposes of gating the
// drain below. `nullptr` and cudaStreamLegacy are never queried directly (querying either while
// an unrelated stream captures can itself raise cudaErrorStreamCaptureImplicit — see
// sd::streamCaptures() in array/cuda/DataBuffer.cu for the established precedent); for those two,
// this falls back to sd::DebugHelper::inGraphCapture(nullptr) (the DSP thread_local flags only).
// For any other stream, this calls sd::DebugHelper::inGraphCapture(&stream), which also queries
// the stream itself via cudaStreamIsCapturing. Callers with more than one relevant stream must
// call this once per stream and skip the drain entirely if any of them report true.
bool callerStreamCaptures(cudaStream_t stream);

// Bounded, capture-safe, re-entrancy-safe drain of retired handles. `callerStream` is the stream
// the caller is actively using (gates via callerStreamCaptures() above); pass nullptr only when
// no single stream is more relevant than another (the drain still falls back to the DSP-flags
// check via callerStreamCaptures(nullptr)). See CALL DISCIPLINE above.
void drainRetiredThreadCudaHandles(cudaStream_t callerStream, size_t maxPerCall = 8);

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_THREAD_CUDA_HANDLE_RETIREMENT_H_
