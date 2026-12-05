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
#include <helpers/logger.h>
#include <system/env_functions.h>
#include <atomic>
#include <thread>
#include <legacy/NativeOps.h>

#if defined(SD_GCC_FUNCTRACE)
#include <array/DataBufferLifecycleTracker.h>
#endif

// These counters are defined in NativeOpsHelpers_DataBuffers.cpp
extern std::atomic<size_t> g_dataBufferCount;
extern std::atomic<size_t> g_dataBufferBytes;

using OpaqueDataBuffer = sd::InteropDataBuffer;

// Diagnostic counters for dbClose path analysis. Mirrors the CUDA/Vulkan
// layout (see NativeOpsHelpers_DataBuffers_close.cu / the Vulkan variant) so
// callers (and tests) can read index 7 (deleted) / 8 (freedBytes) the same
// way across all three backends -- previously these were CPU no-op stubs,
// which made "did the native free actually happen" unobservable from Java
// on CPU. Also tracks how many releases were deferred because a frozen DSP
// plan still pinned the buffer (see DataBuffer::releaseForOwner).
namespace {
std::atomic<int64_t> g_dbClose_total{0};
std::atomic<int64_t> g_dbClose_null{0};
std::atomic<int64_t> g_dbClose_constant{0};
std::atomic<int64_t> g_dbClose_alreadyClosed{0};
std::atomic<int64_t> g_dbClose_noDataBuffer{0};
std::atomic<int64_t> g_dbClose_notOwner{0};
std::atomic<int64_t> g_dbClose_deviceError{0};
std::atomic<int64_t> g_dbClose_deleted{0};
std::atomic<int64_t> g_dbClose_freedBytes{0};
std::atomic<int64_t> g_dbClose_deferredFrozen{0};
}  // namespace

void dbCloseGetDiagnostics(sd::LongType* outStats) {
  outStats[0] = g_dbClose_total.load(std::memory_order_relaxed);
  outStats[1] = g_dbClose_null.load(std::memory_order_relaxed);
  outStats[2] = g_dbClose_constant.load(std::memory_order_relaxed);
  outStats[3] = g_dbClose_alreadyClosed.load(std::memory_order_relaxed);
  outStats[4] = g_dbClose_noDataBuffer.load(std::memory_order_relaxed);
  outStats[5] = g_dbClose_notOwner.load(std::memory_order_relaxed);
  outStats[6] = g_dbClose_deviceError.load(std::memory_order_relaxed);
  // A release deferred past this wrapper's own call (a frozen DSP plan still
  // pinned the buffer when the owner let go of it) is counted by
  // DataBuffer::recordOwnerRelease() once the plan's last removeFrozenRef()
  // actually performs it -- fold that in here so index 7/8 report every
  // owner-released buffer, not just the ones that happened to be unpinned
  // already. See the doc comment on DataBuffer::recordOwnerRelease().
  outStats[7] = g_dbClose_deleted.load(std::memory_order_relaxed)
                + sd::DataBuffer::ownerReleaseDeletedCount();
  outStats[8] = g_dbClose_freedBytes.load(std::memory_order_relaxed)
                + sd::DataBuffer::ownerReleaseFreedBytes();
}

void dbCloseResetDiagnostics() {
  g_dbClose_total.store(0, std::memory_order_relaxed);
  g_dbClose_null.store(0, std::memory_order_relaxed);
  g_dbClose_constant.store(0, std::memory_order_relaxed);
  g_dbClose_alreadyClosed.store(0, std::memory_order_relaxed);
  g_dbClose_noDataBuffer.store(0, std::memory_order_relaxed);
  g_dbClose_notOwner.store(0, std::memory_order_relaxed);
  g_dbClose_deviceError.store(0, std::memory_order_relaxed);
  g_dbClose_deleted.store(0, std::memory_order_relaxed);
  g_dbClose_freedBytes.store(0, std::memory_order_relaxed);
  g_dbClose_deferredFrozen.store(0, std::memory_order_relaxed);
  sd::DataBuffer::resetOwnerReleaseStats();
}

/**
 * CPU implementation of dbClose - closes and frees a DataBuffer.
 * On CPU, no device synchronization is needed.
 *
 * THREAD SAFETY: This function uses atomic compare-and-swap on _closed
 * to ensure only ONE thread can close a buffer, preventing double-free
 * in multi-threaded environments like Spring DeallocatorService.
 */
void dbClose(OpaqueDataBuffer *dataBuffer) {
  g_dbClose_total.fetch_add(1, std::memory_order_relaxed);

  if(dataBuffer == nullptr) {
    g_dbClose_null.fetch_add(1, std::memory_order_relaxed);
    THROW_EXCEPTION("dbClose: dataBuffer is null");
  }

  if(sd::env_isLogNativeNDArrayCreation()) {
    auto tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
    sd_printf("dbClose: called on buffer at %p, isConstant=%d, cachedLen=%lld, cachedPrimary=%p, cachedSpecial=%p, threadId=%llu\n",
              dataBuffer, dataBuffer->isConstant.load() ? 1 : 0, (long long)dataBuffer->_cachedLenInBytes,
              dataBuffer->_cachedPrimaryPtr, dataBuffer->_cachedSpecialPtr,
              (unsigned long long)tid);
    fflush(stdout);
  }

  // Check constant flag FIRST (public field, safe to access)
  // Constant buffers should never be freed
  if(dataBuffer->isConstant.load(std::memory_order_acquire)) {
    g_dbClose_constant.fetch_add(1, std::memory_order_relaxed);
    if(sd::env_isVerbose() || sd::env_isLogNativeNDArrayCreation()) {
      sd_printf("dbClose: skipping constant buffer at %p\n", dataBuffer);
      fflush(stdout);
    }
    return;
  }

  if(!dataBuffer->tryClose()) {
    g_dbClose_alreadyClosed.fetch_add(1, std::memory_order_relaxed);
    // Another thread already closed this buffer - do nothing
    if(sd::env_isVerbose() || sd::env_isLogNativeNDArrayCreation()) {
      sd_printf("dbClose: buffer at %p already closed by another thread\n", dataBuffer);
      fflush(stdout);
    }
    return;
  }

  // From here on, we are the ONLY thread that will execute this code for this buffer
  // because tryClose() succeeded (atomically set _closed from false to true)

  // Check if we even have a DataBuffer pointer
  if(!dataBuffer->hasValidDataBuffer()) {
    g_dbClose_noDataBuffer.fetch_add(1, std::memory_order_relaxed);
    // No DataBuffer to delete, but we already marked as closed via tryClose()
    return;
  }

  // If we don't own it, don't close it
  if(!dataBuffer->isOwner()) {
    g_dbClose_notOwner.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  // Track deallocation using cached size - DO NOT touch the DataBuffer as it may be freed
  // Use the cached size from InteropDataBuffer instead of accessing potentially freed memory
  size_t bytes = dataBuffer->_cachedLenInBytes;
  g_dataBufferCount.fetch_sub(1, std::memory_order_relaxed);
  g_dataBufferBytes.fetch_sub(bytes, std::memory_order_relaxed);

  if(sd::env_isVerbose()) {
    sd_printf("dbClose: deallocating buffer at %p, count=%zu, total_bytes=%zu, freed_bytes=%zu\n",
              dataBuffer, g_dataBufferCount.load(), g_dataBufferBytes.load(), bytes);
  }

#if defined(SD_GCC_FUNCTRACE)
  // Record deallocation using cached pointers (safe even if DataBuffer is freed)
  if(dataBuffer->_cachedPrimaryPtr != nullptr) {
    sd::array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
        dataBuffer->_cachedPrimaryPtr, sd::array::BufferType::PRIMARY);
  }
  if(dataBuffer->_cachedSpecialPtr != nullptr) {
    sd::array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
        dataBuffer->_cachedSpecialPtr, sd::array::BufferType::SPECIAL);
  }
#endif

  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();

  dataBuffer->waitForNoReaders();

  // Invalidate the DataBuffer pointer BEFORE deleting to prevent concurrent access
  // Note: We already marked _closed = true via tryClose() at the start
  dataBuffer->invalidateDataBuffer();

  // Release + delete the DataBuffer if we have one and we own it. This is
  // safe because:
  // 1. We passed the isOwner() check above
  // 2. tryClose() ensures only ONE thread executes this code
  // 3. We waited for all in-flight accesses to complete
  //
  // DataBuffer::releaseForOwner() replaces a direct `delete db`: if a frozen
  // DSP plan still pins this buffer (addFrozenRef'd, not yet torn down), the
  // free AND the delete below are deferred until the plan's last
  // removeFrozenRef() drains the pin count to zero, instead of either (a)
  // freeing storage a still-replayable frozen plan's baked-in addresses
  // depend on, or (b) throwing a LIFECYCLE VIOLATION that poisons this
  // thread's native error context for the next op. See DataBuffer.h.
  if(db != nullptr) {
    if(sd::env_isLogNativeNDArrayCreation()) {
      sd_printf("dbClose: about to release DataBuffer %p (primary=%p, special=%p, lenInBytes=%lld, isConstant=%d) for InteropDataBuffer %p\n",
                db, db->primary(), db->special(), (long long)db->getLenInBytes(),
                db->isConstant ? 1 : 0, dataBuffer);
      fflush(stdout);
    }
    if (db->releaseForOwner(sd::DataBuffer::ReleaseKind::CLOSE)) {
      g_dbClose_deleted.fetch_add(1, std::memory_order_relaxed);
      g_dbClose_freedBytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
      delete db;
      if(sd::env_isLogNativeNDArrayCreation()) {
        sd_printf("dbClose: successfully deleted DataBuffer for InteropDataBuffer %p\n", dataBuffer);
        fflush(stdout);
      }
    } else {
      g_dbClose_deferredFrozen.fetch_add(1, std::memory_order_relaxed);
      if(sd::env_isLogNativeNDArrayCreation()) {
        sd_printf("dbClose: deferred release of frozen DataBuffer for InteropDataBuffer %p\n", dataBuffer);
        fflush(stdout);
      }
    }
  }
}

void dbFreeBuffersOnly(OpaqueDataBuffer *dataBuffer) {
  // CPU implementation: uses freeGpuOnly() which on CPU just abandons the buffer.
  // On CUDA, this frees GPU memory via deleteSpecial() and abandons host memory.
  if (dataBuffer == nullptr) return;
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) return;
  if (!dataBuffer->tryClose()) return;
  if (!dataBuffer->hasValidDataBuffer()) return;
  if (!dataBuffer->isOwner()) return;

  size_t bytes = dataBuffer->_cachedLenInBytes;
  g_dataBufferCount.fetch_sub(1, std::memory_order_relaxed);
  g_dataBufferBytes.fetch_sub(bytes, std::memory_order_relaxed);

  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();
  if (db == nullptr) return;

  // Drain in-flight readers before invalidating, same as dbClose() above. The actual free
  // goes through releaseForOwner() below, NOT a direct freeGpuOnly() call here: freeGpuOnly()
  // throws on a still-frozen buffer (throwIfFrozen), which would poison this thread's native
  // error context instead of deferring the free past the pinning DSP plan's last unpin.
  dataBuffer->waitForNoReaders();
  dataBuffer->invalidateDataBuffer();
  // See dbClose() above: releaseForOwner() defers the free + delete instead
  // of throwing/freeing out from under a still-pinning frozen DSP plan.
  if (db->releaseForOwner(sd::DataBuffer::ReleaseKind::FREE_GPU_ONLY)) {
    g_dbClose_deleted.fetch_add(1, std::memory_order_relaxed);
    g_dbClose_freedBytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
    delete db;
  } else {
    g_dbClose_deferredFrozen.fetch_add(1, std::memory_order_relaxed);
  }
}

void dbFreeBuffersOnStream(OpaqueDataBuffer *dataBuffer, void *stream) {
  // CPU: stream parameter is ignored, just delegates to dbFreeBuffersOnly
  dbFreeBuffersOnly(dataBuffer);
}

bool dbIsOwner(OpaqueDataBuffer *dataBuffer) {
  // True when closing this wrapper frees the memory dbPrimaryBuffer reports.
  // Owning the DataBuffer object is not enough: an external buffer's
  // DataBuffer borrows its pointers.
  if (dataBuffer == nullptr || !dataBuffer->isOwner()) return false;
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) return false;
  if (!dataBuffer->acquireAccess()) return false;
  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();
  const bool ownsMemory = db != nullptr && db->_isOwnerPrimary;
  dataBuffer->releaseAccess();
  return ownsMemory;
}
