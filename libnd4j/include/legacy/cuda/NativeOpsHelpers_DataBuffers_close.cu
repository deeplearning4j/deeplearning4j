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
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <system/env_functions.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <legacy/NativeOps.h>

#if defined(SD_GCC_FUNCTRACE)
#include <array/DataBufferLifecycleTracker.h>
#endif

// These counters are defined in NativeOpsHelpers_DataBuffers.cpp
extern std::atomic<size_t> g_dataBufferCount;
extern std::atomic<size_t> g_dataBufferBytes;

// Diagnostic counters for dbClose path analysis
static std::atomic<int64_t> g_dbClose_total{0};
static std::atomic<int64_t> g_dbClose_null{0};
static std::atomic<int64_t> g_dbClose_constant{0};
static std::atomic<int64_t> g_dbClose_alreadyClosed{0};
static std::atomic<int64_t> g_dbClose_noDataBuffer{0};
static std::atomic<int64_t> g_dbClose_notOwner{0};
static std::atomic<int64_t> g_dbClose_deviceError{0};
static std::atomic<int64_t> g_dbClose_deleted{0};
static std::atomic<int64_t> g_dbClose_freedBytes{0};
// Owner-release calls that arrived while a frozen DSP plan still pinned the
// buffer; not exposed via the 9-slot public diagnostics array (kept for
// internal visibility, mirrors the CPU backend's counter of the same name).
static std::atomic<int64_t> g_dbClose_deferredFrozen{0};

void dbCloseGetDiagnostics(int64_t* outStats) {
  // outStats must have space for 9 int64_t values
  outStats[0] = g_dbClose_total.load();
  outStats[1] = g_dbClose_null.load();
  outStats[2] = g_dbClose_constant.load();
  outStats[3] = g_dbClose_alreadyClosed.load();
  outStats[4] = g_dbClose_noDataBuffer.load();
  outStats[5] = g_dbClose_notOwner.load();
  outStats[6] = g_dbClose_deviceError.load();
  // A release deferred past this wrapper's own call (a frozen DSP plan still
  // pinned the buffer when the owner let go of it) is counted by
  // DataBuffer::recordOwnerRelease() once the plan's last removeFrozenRef()
  // actually performs it -- fold that in here so index 7/8 report every
  // owner-released buffer, not just the ones that happened to be unpinned
  // already. See the doc comment on DataBuffer::recordOwnerRelease().
  outStats[7] = g_dbClose_deleted.load() + sd::DataBuffer::ownerReleaseDeletedCount();
  outStats[8] = g_dbClose_freedBytes.load() + sd::DataBuffer::ownerReleaseFreedBytes();
}

void dbCloseResetDiagnostics() {
  g_dbClose_total.store(0);
  g_dbClose_null.store(0);
  g_dbClose_constant.store(0);
  g_dbClose_alreadyClosed.store(0);
  g_dbClose_noDataBuffer.store(0);
  g_dbClose_notOwner.store(0);
  g_dbClose_deviceError.store(0);
  g_dbClose_deleted.store(0);
  g_dbClose_freedBytes.store(0);
  g_dbClose_deferredFrozen.store(0);
  sd::DataBuffer::resetOwnerReleaseStats();
}

void dbClose(OpaqueDataBuffer *dataBuffer) {
  g_dbClose_total.fetch_add(1, std::memory_order_relaxed);

  if(dataBuffer == nullptr) {
    g_dbClose_null.fetch_add(1, std::memory_order_relaxed);
    THROW_EXCEPTION("dbClose: dataBuffer is null");
  }

  // Check constant flag FIRST (public field, safe to access)
  // Constant buffers should never be freed
  if(sd::env_isLogNativeNDArrayCreation()) {
    auto tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
    sd_printf("dbClose: called on buffer at %p, isConstant=%d, cachedLen=%lld, cachedPrimary=%p, cachedSpecial=%p, threadId=%llu\n",
              dataBuffer, dataBuffer->isConstant.load() ? 1 : 0, (long long)dataBuffer->_cachedLenInBytes,
              dataBuffer->_cachedPrimaryPtr, dataBuffer->_cachedSpecialPtr,
              (unsigned long long)tid);
    fflush(stdout);
  }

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

  // Get the DataBuffer before marking closed
  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();

  int bufferDeviceId = dataBuffer->deviceId();

  // Hygiene sweep (no single checked call precedes it): peek instead of consuming so the
  // existing sd_debug visibility is unchanged, then run the actual clear through the
  // canonical helper so an unrelated non-benign error is recorded, not silently dropped.
  cudaError_t pendingErr = cudaPeekAtLastError();
  if (pendingErr != cudaSuccess) {
    sd_debug("dbClose: Cleared pending CUDA error: %s\n", cudaGetErrorString(pendingErr));
  }
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "dbClose: entry hygiene clear");

  int currentDevice = 0;
  cudaGetDevice(&currentDevice);

  cudaError_t setDevErr = cudaSetDevice(bufferDeviceId);
  if (setDevErr != cudaSuccess) {
    // Can't set device - this is CRITICAL. We cannot safely free this buffer
    // because we can't sync the correct device. This would cause use-after-free
    // corruption if async CUDA operations are still using the buffer.
    sd::DebugHelper::clearExpectedCudaError(setDevErr, "dbClose: cudaSetDevice failed");
    g_dbClose_deviceError.fetch_add(1, std::memory_order_relaxed);
    sd_printf("dbClose: CRITICAL - Failed to set device %d: %s. Cannot safely free buffer, deferring.\n",
              bufferDeviceId, cudaGetErrorString(setDevErr));
    // Do NOT delete the buffer - it's safer to leak than to corrupt memory
    // Note: _closed was already set to true via tryClose() at the start
    return;
  }

  dataBuffer->waitForNoReaders();

  // No host wait on in-flight GPU work: DataBuffer::deleteSpecial frees the device storage
  // stream-ordered (prepareSpecialFree makes the free stream wait on the write event and on every
  // recorded use stream), so the pool cannot hand the memory out before that work has finished.

  // Invalidate the DataBuffer pointer BEFORE deleting to prevent concurrent access
  // Note: _closed was already set to true via tryClose() at the start
  dataBuffer->invalidateDataBuffer();

  // Release + delete the DataBuffer if we have one and we own it. This is
  // safe because:
  // 1. We passed the isOwner() check above
  // 2. tryClose() ensures only ONE thread executes this code
  // 3. We waited for all in-flight host-side accesses to complete
  // 4. The device free is ordered on the GPU after the buffer's last write and uses
  //
  // DataBuffer::releaseForOwner() replaces a direct `delete db`: if a frozen
  // DSP plan still pins this buffer, the free AND the delete below are
  // deferred until the plan's last removeFrozenRef() drains the pin count to
  // zero, instead of freeing storage a still-replayable frozen plan's
  // baked-in device addresses depend on. See DataBuffer.h.
  if(db != nullptr) {
    if(sd::env_isLogNativeNDArrayCreation()) {
      sd_printf("dbClose: about to release DataBuffer %p (primary=%p, special=%p, lenInBytes=%lld, isConstant=%d) for InteropDataBuffer %p\n",
                db, db->primary(), db->special(), (long long)db->getLenInBytes(),
                db->isConstant ? 1 : 0, dataBuffer);
      fflush(stdout);
    }
    if (db->releaseForOwner(sd::DataBuffer::ReleaseKind::CLOSE)) {
      g_dbClose_deleted.fetch_add(1, std::memory_order_relaxed);
      g_dbClose_freedBytes.fetch_add(bytes, std::memory_order_relaxed);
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

  // Restore original device context if we switched devices
  if (currentDevice != bufferDeviceId) {
    cudaSetDevice(currentDevice);
  }
}

void dbFreeBuffersOnly(OpaqueDataBuffer *dataBuffer) {
  // Free both GPU and host buffers via freeGpuOnly() → deleteSpecial() + deletePrimary().
  if (dataBuffer == nullptr) return;
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) return;
  if (!dataBuffer->tryClose()) return;  // Another thread already claimed this
  if (!dataBuffer->hasValidDataBuffer()) return;
  if (!dataBuffer->isOwner()) return;

  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();
  if (db == nullptr) return;

  int bufferDeviceId = dataBuffer->deviceId();
  int currentDevice = 0;
  cudaGetDevice(&currentDevice);
  cudaError_t setDevErr = cudaSetDevice(bufferDeviceId);
  if (setDevErr != cudaSuccess) {
    // Can't set device - this is CRITICAL. We cannot safely free this buffer because we
    // can't sync the correct device. This would cause use-after-free corruption if async
    // CUDA operations are still using the buffer. Same tradeoff as dbClose(): leak rather
    // than risk corrupting memory. tryClose() above already marked this buffer closed, so
    // it will never be retried.
    sd::DebugHelper::clearExpectedCudaError(setDevErr, "dbFreeBuffersOnly: cudaSetDevice failed");
    sd_printf("dbFreeBuffersOnly: CRITICAL - Failed to set device %d: %s. Cannot safely free buffer, leaking.\n",
              bufferDeviceId, cudaGetErrorString(setDevErr));
    return;
  }

  size_t bytes = dataBuffer->_cachedLenInBytes;

  // Invalidate the ODB pointer BEFORE releasing to prevent concurrent access,
  // mirroring dbClose(). DataBuffer::releaseForOwner() replaces the direct
  // `db->freeGpuOnly(); delete db;` pair: if a frozen DSP plan still pins
  // this buffer, both the free and the delete are deferred until the plan's
  // last removeFrozenRef() drains the pin count to zero, instead of freeing
  // storage a still-replayable frozen plan's baked-in device addresses
  // depend on. See DataBuffer.h.
  //
  // Drain in-flight readers before invalidating, same as dbClose(). The actual free still
  // goes through releaseForOwner() below rather than a direct freeGpuOnly() call here:
  // freeGpuOnly() throws on a still-frozen buffer (throwIfFrozen) instead of deferring
  // past the pinning DSP plan's last unpin, and counting the free here too would double it.
  dataBuffer->waitForNoReaders();
  dataBuffer->invalidateDataBuffer();

  if (db->releaseForOwner(sd::DataBuffer::ReleaseKind::FREE_GPU_ONLY)) {
    g_dataBufferCount.fetch_sub(1, std::memory_order_relaxed);
    g_dataBufferBytes.fetch_sub(bytes, std::memory_order_relaxed);
    g_dbClose_deleted.fetch_add(1, std::memory_order_relaxed);
    g_dbClose_freedBytes.fetch_add(bytes, std::memory_order_relaxed);
    delete db;
  } else {
    g_dbClose_deferredFrozen.fetch_add(1, std::memory_order_relaxed);
  }

  if (currentDevice != bufferDeviceId) {
    cudaSetDevice(currentDevice);
  }
}

void dbFreeBuffersOnStream(OpaqueDataBuffer *dataBuffer, void *stream) {
  // Same as dbFreeBuffersOnly but frees GPU memory on the specified CUDA stream.
  // When the execution stream is passed, cudaFreeAsync frees on that stream,
  // allowing the pool to reuse memory for subsequent allocations on the same stream
  // without cross-stream synchronization. This prevents pool "used" from growing
  // across DSP execute() calls within the same vision encoder chunked processing.
  if (dataBuffer == nullptr) return;
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) return;
  if (!dataBuffer->tryClose()) return;
  if (!dataBuffer->hasValidDataBuffer()) return;
  if (!dataBuffer->isOwner()) return;

  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();
  if (db == nullptr) return;

  int bufferDeviceId = dataBuffer->deviceId();
  int currentDevice = 0;
  cudaGetDevice(&currentDevice);
  cudaError_t setDevErr = cudaSetDevice(bufferDeviceId);
  if (setDevErr != cudaSuccess) {
    // Same leak-over-corruption tradeoff as dbClose()/dbFreeBuffersOnly(): we cannot
    // safely free this buffer without the correct device current. tryClose() above
    // already marked this buffer closed, so it will never be retried.
    sd::DebugHelper::clearExpectedCudaError(setDevErr, "dbFreeBuffersOnStream: cudaSetDevice failed");
    sd_printf("dbFreeBuffersOnStream: CRITICAL - Failed to set device %d: %s. Cannot safely free buffer, leaking.\n",
              bufferDeviceId, cudaGetErrorString(setDevErr));
    return;
  }

  size_t bytes = dataBuffer->_cachedLenInBytes;

  // Free GPU memory on the specified stream.
  // If the buffer is on a different device than the caller's stream, the stream
  // is invalid for that device. Use nullptr (default stream) for cross-device frees.
  //
  // This `freeStream` value is only ever used on the SYNCHRONOUS release path
  // below (no frozen plan pinning the buffer) -- releaseForOwner() never
  // replays a caller-supplied stream pointer on the deferred path, since by
  // the time a frozen plan's last removeFrozenRef() drains the pin count to
  // zero this stream handle may no longer be live. See DataBuffer.h.
  void* freeStream = (currentDevice != bufferDeviceId) ? nullptr : stream;

  // Drain in-flight readers before invalidating, same as dbClose(). The actual free goes
  // through releaseForOwner() below, not a direct freeGpuOnStream() call here (see the
  // dbFreeBuffersOnly comment above for why).
  dataBuffer->waitForNoReaders();

  // Invalidate ODB pointer BEFORE releasing to prevent concurrent access.
  dataBuffer->invalidateDataBuffer();

  g_dataBufferCount.fetch_sub(1, std::memory_order_relaxed);
  g_dataBufferBytes.fetch_sub(bytes, std::memory_order_relaxed);

  // DataBuffer::releaseForOwner() replaces the direct
  // `db->freeGpuOnStream(freeStream); delete db;` pair: if a frozen DSP plan
  // still pins this buffer, both the free and the delete are deferred until
  // the plan's last removeFrozenRef() drains the pin count to zero.
  if (db->releaseForOwner(sd::DataBuffer::ReleaseKind::FREE_GPU_ON_STREAM, freeStream)) {
    g_dbClose_deleted.fetch_add(1, std::memory_order_relaxed);
    g_dbClose_freedBytes.fetch_add(bytes, std::memory_order_relaxed);
    // freeGpuOnStream() freed GPU, didn't set closed=true.
    // Destructor runs deletePrimary() → free() to release host buffer.
    delete db;
  } else {
    g_dbClose_deferredFrozen.fetch_add(1, std::memory_order_relaxed);
  }

  if (currentDevice != bufferDeviceId) {
    cudaSetDevice(currentDevice);
  }
}

bool dbIsOwner(OpaqueDataBuffer *dataBuffer) {
  // True when closing this wrapper frees the device memory dbSpecialBuffer
  // reports. Owning the DataBuffer object is not enough: an external
  // buffer's DataBuffer borrows its pointers, and DSP dedups frees by device
  // address on this answer, so a borrower must not claim the owner's address.
  if (dataBuffer == nullptr || !dataBuffer->isOwner()) return false;
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) return false;
  if (!dataBuffer->acquireAccess()) return false;
  sd::DataBuffer* db = dataBuffer->getDataBufferDirect();
  const bool ownsDeviceMemory = db != nullptr && db->_isOwnerSpecial;
  dataBuffer->releaseAccess();
  return ownsDeviceMemory;
}
