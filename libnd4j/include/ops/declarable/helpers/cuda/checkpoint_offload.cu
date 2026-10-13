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
// CUDA implementation of checkpoint offload helpers.
//
// D2H (checkpointOffloadD2H):
//   Issues cudaMemcpyAsync device→host on the launch-context stream so the
//   copy overlaps with subsequent device compute in the forward pass.
//
// H2D (checkpointPrefetchH2D):
//   Issues cudaMemcpyAsync host→device on the launch-context stream so the
//   prefetch overlaps with backward compute in earlier layers.
//
// Both helpers use the launch context's CUDA stream to preserve ordering with
// surrounding ops — no explicit stream synchronisation is needed here.
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <array/NDArray.h>
#include <system/common.h>
#include <ops/declarable/helpers/checkpoint_offload.h>

namespace sd {
namespace ops {
namespace helpers {

// -----------------------------------------------------------------------
// D2H: device → host
// -----------------------------------------------------------------------

void checkpointOffloadD2H(LaunchContext* context,
                           NDArray* src,
                           NDArray* dst,
                           int /*usePinned*/,
                           int /*streamId*/) {
    // src is device-resident; dst is the host-side output allocated by the op.
    //
    // src->specialBuffer() = device pointer
    // dst->buffer()        = host pointer (allocated when dst was created)
    //
    // We do NOT call src->syncToHost() because that would block and defeat
    // the purpose of async offload.  Instead we issue an async memcpy on the
    // execution stream and mark the host buffer valid afterwards.

    const LongType nbytes = static_cast<LongType>(src->lengthOf()) *
                            static_cast<LongType>(src->sizeOfT());

    // Make sure the device buffer reflects the most recent writes
    // (this is a host-side flag update only, no CUDA call)
    if (!src->isActualOnDeviceSide()) {
        // src is authoritative on host — sync it to device first so we have
        // a valid specialBuffer to copy from.
        src->syncToDevice();
    }

    cudaStream_t stream = *(context->getCudaStream());

    // Device-backend outputs may carry no host buffer yet (CUDA allocates the primary lazily);
    // this op's whole purpose is the host copy, so give it one before taking its address.
    if (dst->buffer() == nullptr) dst->dataBuffer()->allocatePrimary();
    if (dst->buffer() == nullptr) {
        THROW_EXCEPTION("checkpointOffloadD2H: the output has no host buffer to offload into");
    }

    // An earlier offload into the same host bytes may still be landing: order this copy after it
    // on the GPU (no host wait) so the two DMAs can never interleave.
    dst->dataBuffer()->orderStreamAfterPrimaryPending(reinterpret_cast<void*>(stream));

    // src->specialBuffer() is pool memory: copy through the readiness-aware pool path on the
    // launch stream.
    auto cudaErr = sd::memory::CudaMemoryPool::memcpyAsync(
            dst->buffer(),            // host destination
            src->specialBuffer(),     // device source
            static_cast<size_t>(nbytes),
            cudaMemcpyDeviceToHost,
            stream);

    if (cudaErr != cudaSuccess) {
        THROW_EXCEPTION(("checkpointOffloadD2H: memcpyAsync D2H failed: "
                         + std::string(cudaGetErrorString(cudaErr))).c_str());
    }

    // The copy is still in flight on `stream`. Record the primary-pending event right behind it,
    // then mark the host buffer of dst as the authoritative copy: every host read goes through
    // DataBuffer::syncToPrimary, which waits on that one event (only when the host actually reads),
    // and frees/reallocations of the primary retire it first. GPU consumers of the host bytes
    // (checkpointPrefetchH2D, H2D syncs) order their stream after it instead of blocking. On a
    // capturing stream no event is recorded: the copy runs at replay, not now.
    dst->dataBuffer()->recordPrimaryPendingEvent(reinterpret_cast<void*>(stream));
    dst->tickWriteHost();
    dst->tickReadHost();
}

// -----------------------------------------------------------------------
// H2D: host → device
// -----------------------------------------------------------------------

void checkpointPrefetchH2D(LaunchContext* context,
                            NDArray* src,
                            NDArray* dst,
                            int /*targetDeviceId*/) {
    // src is host-resident (the offloaded checkpoint).
    // dst is the device-side output allocated by the op.
    //
    // src->buffer()         = host pointer
    // dst->specialBuffer()  = device pointer

    const LongType nbytes = static_cast<LongType>(src->lengthOf()) *
                            static_cast<LongType>(src->sizeOfT());

    // Ensure host buffer is readable (it was written by the D2H phase)
    if (!src->isActualOnHostSide()) {
        src->syncToHost();
    }

    cudaStream_t stream = *(context->getCudaStream());

    // The host bytes may still be landing from the offload (checkpointOffloadD2H ticks the host
    // current as soon as it enqueues the copy, and records a primary-pending event behind it).
    // Order this H2D after that copy on the GPU: no host wait, the prefetch stays asynchronous.
    // syncToHost above returns at once for a host-actual offload, so it does not cover this.
    src->dataBuffer()->orderStreamAfterPrimaryPending(reinterpret_cast<void*>(stream));

    // dst->specialBuffer() is pool memory: copy through the readiness-aware pool path on the
    // launch stream.
    auto cudaErr = sd::memory::CudaMemoryPool::memcpyAsync(
            dst->specialBuffer(),     // device destination
            src->buffer(),            // host source
            static_cast<size_t>(nbytes),
            cudaMemcpyHostToDevice,
            stream);

    if (cudaErr != cudaSuccess) {
        THROW_EXCEPTION(("checkpointPrefetchH2D: memcpyAsync H2D failed: "
                         + std::string(cudaGetErrorString(cudaErr))).c_str());
    }

    // Mark the device buffer of dst as the authoritative copy.
    dst->tickWriteDevice();
    dst->tickReadDevice();
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
