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
#include <legacy/NativeOps.h>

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

/**
 * Uploads every buffer whose host copy is newer than its device copy, through the lifecycle's own
 * per-buffer upload (DataBuffer::syncToSpecial): on this thread's stream, after the buffer's
 * allocation and ahead of the kernels that read it, with no host wait. Under capture the same call
 * records the copy into the graph.
 *
 * The uploads are not spread over private streams: copies from pageable host memory are staged by
 * the calling thread, so copies issued from one thread run one after another anyway, and
 * host-to-device copies share one copy direction on the device.
 *
 * @param buffers Array of OpaqueDataBuffer pointers to sync
 * @param bufferCount Number of buffers in the array
 * @param streamCount Accepted for the NativeOps signature; uploads do not use private streams
 */
void batchSyncToSpecialAsync(OpaqueDataBuffer **buffers, int bufferCount, int streamCount) {
    (void)streamCount;
    if (buffers == nullptr || bufferCount <= 0) {
        return;
    }
    for (int b = 0; b < bufferCount; b++) {
        if (buffers[b] != nullptr && buffers[b]->dataBuffer() != nullptr) {
            buffers[b]->dataBuffer()->syncToSpecial();
        }
    }
}
