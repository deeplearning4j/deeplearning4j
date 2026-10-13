/* ******************************************************************************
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
// Generation ledger for reusable CUDA workspace storage.
//
// A workspace hands out sub-ranges of one physical backing and reuses the same
// bytes after every outermost scopeOut. Allocation readiness only orders the
// first use of a fresh allocation; it does not keep a backing's earlier readers
// alive across reuse. This ledger closes that gap without any host
// synchronization:
//
//  - Every stream access to a registered backing that goes through the pool's
//    copy wrappers, and every borrowed DataBuffer release, records an event on
//    the accessing stream (noteAccess).
//  - Ending a generation (workspace scopeOut) turns those events, plus an event
//    on the scope owner's stream, into fences.
//  - A stream that touches the backing in a later generation first waits on
//    every fence (orderBeforeAccess); workspace bump allocation orders the
//    allocating stream and the copy wrappers order the copy stream.
//  - Device storage is returned to the pool on a stream ordered after every
//    access and fence. Pinned host storage is parked until its events complete
//    and is then released through the pool's ordered pinned-host free.
//  - An address baked into a CUDA graph holds a capture lease on its backing.
//    A leased backing is never reused: the workspace swaps in fresh storage at
//    scopeOut and the old storage stays alive until the last lease is released.
//
// The first writer of a fresh backing on a stream other than the allocation
// stream follows the same contract as pool allocation readiness: the copy
// wrappers and the workspace bump allocator enforce it, so a fresh backing
// needs no host barrier.
//
// Included only by CUDA translation units.
//
#ifndef LIBND4J_MEMORY_CUDA_BACKINGLEASES_H
#define LIBND4J_MEMORY_CUDA_BACKINGLEASES_H

#include <cuda_runtime.h>
#include <system/common.h>

#include <cstddef>

namespace sd {
namespace memory {
namespace leases {

enum class BackingKind { DEVICE, PINNED_HOST };

// Registers [base, base + bytes) as reusable storage owned by one workspace.
// Overlapping a live or retired backing is a bookkeeping error and throws.
SD_LIB_HIDDEN void registerBacking(void* base, size_t bytes, int device, BackingKind kind);

// True when ptr lies inside a registered (live or retired) backing.
SD_LIB_HIDDEN bool tracks(const void* ptr);

// Records that `stream` has enqueued an access to [ptr, ptr + bytes). Pointers
// outside every backing are ignored. A capturing stream is ignored: accesses
// recorded into a graph are protected by capture leases, not generations.
SD_LIB_HIDDEN cudaError_t noteAccess(const void* ptr, size_t bytes, cudaStream_t stream);

// Makes `stream` wait for every access of earlier generations of the backing
// containing ptr. A capturing stream waits through external event nodes.
SD_LIB_HIDDEN cudaError_t orderBeforeAccess(const void* ptr, size_t bytes, cudaStream_t stream);

// Ends the backing's current generation: its recorded accesses and an event on
// scopeStream (when non-null and not capturing) become fences for the next
// generation. Returns true when the backing holds a capture lease and must not
// be reused; the caller then swaps in fresh storage and passes the old base to
// releaseBacking(), which keeps it alive until the last lease is released.
SD_LIB_HIDDEN bool endGeneration(void* base, cudaStream_t scopeStream);

// Host-side reuse check for pinned host storage: true when every fence and
// access recorded against the backing has completed. Polls events without
// blocking. Throws during graph capture when completion cannot be observed.
SD_LIB_HIDDEN bool hostReusable(void* base);

// Releases a backing whose owner no longer uses it. Device storage is freed to
// the pool on `freeStream` after it waits for every access and fence; pinned
// host storage is freed once its events complete. While a capture lease is
// held the storage stays alive and is released by the last lease release.
SD_LIB_HIDDEN void releaseBacking(void* base, cudaStream_t freeStream);

// Capture leases for graph-baked addresses. Each acquire that lands inside a
// backing is matched by exactly one release of the same pointer.
SD_LIB_HIDDEN void acquireCaptureLease(const void* ptr);
SD_LIB_HIDDEN void releaseCaptureLease(const void* ptr, cudaStream_t stream);

// Releases parked backings whose events have completed. Never blocks.
SD_LIB_HIDDEN void reap();

}  // namespace leases
}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_MEMORY_CUDA_BACKINGLEASES_H
