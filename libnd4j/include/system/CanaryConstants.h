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

#ifndef LIBND4J_CANARY_CONSTANTS_H
#define LIBND4J_CANARY_CONSTANTS_H

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <system/common.h>

namespace sd {

/**
 * Sentinel values written into padding regions to detect buffer overruns.
 * Used by DataBuffer (host allocations) and shape buffer creators.
 */
struct CanaryConstants {
    /** Written into HOST_ALLOC_PADDING after data buffers. */
    static constexpr uint64_t DATA_BUFFER_CANARY = 0xDEADBEEFCAFEBABEULL;

    /** Written into SD_SHAPE_ALLOC_PADDING after shape info buffers. */
    static constexpr LongType SHAPE_BUFFER_CANARY = static_cast<LongType>(0x5AFE5AFE5AFE5AFELL);

    /**
     * Bytes at the start of DataBuffer::HOST_ALLOC_PADDING that carry DATA_BUFFER_CANARY words.
     *
     * The padding stays HOST_ALLOC_PADDING bytes long so that an overrun is still absorbed by owned
     * memory, but only this prefix is written and verified. Writing the whole padding made every
     * host buffer resident for length + 64 KB (a 1 KB array cost ~66 KB RSS), memory that the JVM's
     * allocation accounting never sees, so GC was never triggered to release it.
     *
     * One 4 KiB page (the same size as memory::Workspace::CANARY_SIZE): an overrun immediately past
     * the data lands in this prefix and is detected, while the fill commits at most one extra page
     * per buffer. It must be a multiple of sizeof(uint64_t) and no larger than HOST_ALLOC_PADDING.
     */
    static constexpr LongType HOST_CANARY_FILL_BYTES = 4096;
    static_assert(HOST_CANARY_FILL_BYTES % sizeof(uint64_t) == 0,
                  "HOST_CANARY_FILL_BYTES must be a whole number of canary words");

    /** Writes the host canary prefix at `padding` (the first byte past a buffer's data). */
    static SD_INLINE void fillHostCanary(void* padding) {
        auto* words = static_cast<uint64_t*>(padding);
        for (size_t i = 0; i < static_cast<size_t>(HOST_CANARY_FILL_BYTES) / sizeof(uint64_t); i++)
            words[i] = DATA_BUFFER_CANARY;
    }

    /**
     * Verifies the host canary prefix at `padding`. Returns the index of the first corrupted canary
     * word, or -1 when the whole prefix is intact.
     */
    static SD_INLINE LongType firstCorruptedHostCanary(const void* padding) {
        auto* words = static_cast<const uint64_t*>(padding);
        for (size_t i = 0; i < static_cast<size_t>(HOST_CANARY_FILL_BYTES) / sizeof(uint64_t); i++)
            if (words[i] != DATA_BUFFER_CANARY) return static_cast<LongType>(i);
        return -1;
    }
};

/**
 * Heap allocation for a host data buffer of `dataBytes` followed by `paddingBytes` of overrun
 * padding (DataBuffer::HOST_ALLOC_PADDING; at least CanaryConstants::HOST_CANARY_FILL_BYTES).
 * The data is zeroed and only the canary prefix of the padding is written. Requesting the padding
 * through ALLOCATE instead zeroed all of it (internal_alloc_host zero-fills the whole request), so
 * every allocation paid a memset of length + 64 KB and committed every page of the padding.
 *
 * The allocator and its sizing are internal_alloc_host's heap branch (system/op_boilerplate.h), so
 * RELEASE / internal_release_host frees the result. Returns nullptr when the allocation fails.
 */
static SD_INLINE int8_t* allocateCanaryPaddedHostBuffer(size_t dataBytes, size_t paddingBytes) {
    const size_t requestedBytes = dataBytes + paddingBytes;
#if defined(SD_ALIGNED_ALLOC)
    const size_t allocBytes = requestedBytes + SD_ALLOC_PADDING;
    auto* buffer = static_cast<int8_t*>(
        aligned_alloc(SD_DESIRED_ALIGNMENT, (allocBytes + SD_DESIRED_ALIGNMENT - 1) & (-SD_DESIRED_ALIGNMENT)));
    if (buffer == nullptr) return nullptr;
#else
    auto* buffer = new int8_t[requestedBytes + SD_ALLOC_PADDING + 1];
#endif
    std::memset(buffer, 0, dataBytes);
    CanaryConstants::fillHostCanary(buffer + dataBytes);
    return buffer;
}

}  // namespace sd

#endif  // LIBND4J_CANARY_CONSTANTS_H
