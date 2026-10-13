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

#include <array/InteropDataBuffer.h>
#include <array/DataBuffer.h>
#include <array/DataTypeUtils.h>
#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <legacy/NativeOps.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>

/**
 * DEPRECATED: Device synchronization is now handled directly in dbClose
 * (see NativeOpsHelpers_DataBuffers_close.cu).
 *
 * This function is kept as a no-op for backwards compatibility in case
 * anything still references it.
 */
void syncBeforeDeallocation() {
    // No-op - synchronization now handled in platform-specific dbClose
}

namespace {
void syncBuffersSequentially(OpaqueDataBuffer **buffers, int bufferCount) {
    for (int b = 0; b < bufferCount; b++) {
        if (buffers[b] != nullptr && buffers[b]->dataBuffer() != nullptr) {
            buffers[b]->dataBuffer()->syncToSpecial();
        }
    }
}
}  // namespace

/**
 * Batched asynchronous synchronization of multiple data buffers from host to device.
 * Uses multiple CUDA streams to transfer data in parallel, providing better performance
 * than individual synchronous transfers for model loading.
 *
 * This implementation:
 * 1. Creates the specified number of CUDA streams
 * 2. Issues readiness-aware pool copies (CudaMemoryPool::memcpyAsync) round-robin across streams
 * 3. Joins every transfer stream into this thread's launch stream with an event wait — no host
 *    wait. Consumers (kernels, readbacks, the stream-ordered free of each buffer, which
 *    writeSpecial() pins to the launch stream) are therefore ordered after the uploads on the GPU.
 *    A pageable primary is staged by the driver before cudaMemcpyAsync returns; a pinned primary
 *    is only rewritten by the host after DataBuffer's own readback/sync protocol, which runs on
 *    the launch stream and so after the joined uploads.
 *
 * Under CUDA graph capture the private streams cannot join the capture, so the sequential,
 * capture-aware DataBuffer::syncToSpecial path is used instead.
 *
 * @param buffers Array of OpaqueDataBuffer pointers to sync
 * @param bufferCount Number of buffers in the array
 * @param streamCount Number of CUDA streams to use for parallel transfers (typically 2-8)
 */
void batchSyncToSpecialAsync(OpaqueDataBuffer **buffers, int bufferCount, int streamCount) {
    if (buffers == nullptr || bufferCount <= 0) {
        return;
    }

    // Clamp stream count to reasonable range
    streamCount = std::max(1, std::min(streamCount, 16));

    // The stream every later launch / readback / free of these buffers on this thread uses.
    auto *launchStreamPtr = sd::LaunchContext::defaultContext()->getCudaStream();
    cudaStream_t launchStream = launchStreamPtr != nullptr ? *launchStreamPtr : cudaStreamPerThread;
    if (sd::DebugHelper::inGraphCapture(&launchStream)) {
        syncBuffersSequentially(buffers, bufferCount);
        return;
    }

    // Create CUDA streams
    std::vector<cudaStream_t> streams(streamCount);
    for (int i = 0; i < streamCount; i++) {
        auto status = cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
        if (status != cudaSuccess) {
            // If stream creation fails, fall back to sequential sync
            cudaGetLastError();
            for (int j = 0; j < i; j++) {
                cudaStreamDestroy(streams[j]);
            }
            syncBuffersSequentially(buffers, bufferCount);
            return;
        }
    }

    // Fork: every transfer stream starts after the work already queued on the launch stream
    // (kernels still reading or writing these special buffers), so an upload never overwrites a
    // special that an earlier launch is still using. Allocation readiness is the pool copy's job.
    {
        cudaEvent_t launchReady = nullptr;
        cudaError_t status = cudaEventCreateWithFlags(&launchReady, cudaEventDisableTiming);
        if (status == cudaSuccess) status = cudaEventRecord(launchReady, launchStream);
        for (int i = 0; status == cudaSuccess && i < streamCount; i++) {
            status = cudaStreamWaitEvent(streams[i], launchReady, 0);
        }
        if (launchReady != nullptr) cudaEventDestroy(launchReady);
        if (status != cudaSuccess) {
            cudaGetLastError();
            for (int i = 0; i < streamCount; i++) {
                cudaStreamDestroy(streams[i]);
            }
            syncBuffersSequentially(buffers, bufferCount);
            return;
        }
    }

    // Buffers whose upload was issued; marked device-actual only after the join below, so the
    // launch stream the mark records (noteSpecialUse) already waits on the upload.
    std::vector<sd::DataBuffer *> uploaded;
    uploaded.reserve(static_cast<size_t>(bufferCount));

    // Issue async transfers round-robin across streams
    for (int i = 0; i < bufferCount; i++) {
        OpaqueDataBuffer *buffer = buffers[i];
        if (buffer == nullptr || buffer->dataBuffer() == nullptr) {
            continue;
        }

        sd::DataBuffer *db = buffer->dataBuffer();
        if (db->getNumElements() == 0) {
            continue;
        }

        // Get the appropriate stream
        cudaStream_t stream = streams[i % streamCount];

        // Get pointers
        void *primary = db->primary();
        void *special = db->special();

        if (primary == nullptr || special == nullptr) {
            // Need to allocate special buffer first
            db->allocateSpecial();
            special = db->special();
        }

        if (primary != nullptr && special != nullptr) {
            size_t bytesToCopy = db->getNumElements() * sd::DataTypeUtils::sizeOf(db->getDataType());

            // special is pool memory: readiness-aware pool copy (waits for its allocation event).
            auto status = sd::memory::CudaMemoryPool::memcpyAsync(special, primary, bytesToCopy,
                                                                  cudaMemcpyHostToDevice, stream);
            if (status != cudaSuccess) {
                cudaGetLastError();
                // Never mark a failed upload device-actual; take the regular capture-aware path.
                sd_printf("batchSyncToSpecialAsync: async upload failed for buffer %d: %s; using syncToSpecial\n",
                         i, cudaGetErrorString(status));
                db->syncToSpecial();
                continue;
            }
            uploaded.push_back(db);
        }
    }

    // Join every transfer stream into the launch stream on the GPU (no host wait), then retire the
    // private streams: cudaStreamDestroy on a stream with queued work releases it once that work
    // completes.
    for (int i = 0; i < streamCount; i++) {
        cudaEvent_t done = nullptr;
        cudaError_t status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
        if (status == cudaSuccess) status = cudaEventRecord(done, streams[i]);
        if (status == cudaSuccess) status = cudaStreamWaitEvent(launchStream, done, 0);
        if (done != nullptr) cudaEventDestroy(done);
        if (status != cudaSuccess) {
            // The GPU join could not be expressed: the only remaining way to order this stream's
            // uploads before their consumers is to drain it (scoped to that private stream).
            cudaGetLastError();
            sd_printf("batchSyncToSpecialAsync: event join failed for stream %d: %s; draining it\n",
                     i, cudaGetErrorString(status));
            status = cudaStreamSynchronize(streams[i]);
            if (status != cudaSuccess) {
                cudaGetLastError();
                sd_printf("batchSyncToSpecialAsync: stream %d failed: %s\n", i, cudaGetErrorString(status));
            }
        }
        cudaStreamDestroy(streams[i]);
    }

    // Mark the buffers as synced; writeSpecial pins their later free/readback to the launch stream.
    for (auto *db : uploaded) {
        db->writeSpecial();
    }
}
