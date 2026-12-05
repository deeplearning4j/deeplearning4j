/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/InteropDataBuffer.h>
#include <legacy/NativeOps.h>

#include <atomic>
#include <cstdint>

#if defined(SD_GCC_FUNCTRACE)
#include <array/DataBufferLifecycleTracker.h>
#endif


extern std::atomic<size_t> g_dataBufferCount;
extern std::atomic<size_t> g_dataBufferBytes;

namespace {

std::atomic<int64_t> g_dbCloseTotal{0};
std::atomic<int64_t> g_dbCloseNull{0};
std::atomic<int64_t> g_dbCloseConstant{0};
std::atomic<int64_t> g_dbCloseAlreadyClosed{0};
std::atomic<int64_t> g_dbCloseNoDataBuffer{0};
std::atomic<int64_t> g_dbCloseNotOwner{0};
std::atomic<int64_t> g_dbCloseDeviceError{0};
std::atomic<int64_t> g_dbCloseDeleted{0};
std::atomic<int64_t> g_dbCloseFreedBytes{0};
// Owner-release calls that arrived while a frozen DSP plan still pinned the
// buffer; not exposed via the 9-slot public diagnostics array (kept for
// internal visibility, mirrors the CPU/CUDA backends' counter of the same
// name).
std::atomic<int64_t> g_dbCloseDeferredFrozen{0};

void recordSuccessfulFree(size_t bytes) {
  g_dataBufferCount.fetch_sub(1, std::memory_order_relaxed);
  g_dataBufferBytes.fetch_sub(bytes, std::memory_order_relaxed);
  g_dbCloseDeleted.fetch_add(1, std::memory_order_relaxed);
  g_dbCloseFreedBytes.fetch_add(static_cast<int64_t>(bytes),
                               std::memory_order_relaxed);
}

void recordDeferredFrozenRelease() {
  g_dbCloseDeferredFrozen.fetch_add(1, std::memory_order_relaxed);
}

void restoreOpenAfterReleaseFailure(OpaqueDataBuffer* dataBuffer) {
  // tryClose() is the ownership claim for this close attempt. If native
  // retirement throws, the InteropDataBuffer still owns its DataBuffer and
  // must become accessible/retryable again. CAS avoids overwriting a state
  // transition not owned by this attempt.
  bool expected = true;
  dataBuffer->_closed.compare_exchange_strong(
      expected, false, std::memory_order_acq_rel, std::memory_order_acquire);
}

bool claimOwnedBuffer(OpaqueDataBuffer* dataBuffer, sd::DataBuffer*& buffer,
                      size_t& bytes) {
  if (dataBuffer == nullptr) return false;
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) return false;
  if (!dataBuffer->tryClose()) return false;
  if (!dataBuffer->hasValidDataBuffer()) return false;
  if (!dataBuffer->isOwner()) return false;

  buffer = dataBuffer->getDataBufferDirect();
  if (buffer == nullptr) return false;
  bytes = dataBuffer->_cachedLenInBytes;
  dataBuffer->waitForNoReaders();
  return true;
}

}  // namespace

void dbCloseGetDiagnostics(sd::LongType* outStats) {
  if (outStats == nullptr) return;
  outStats[0] = g_dbCloseTotal.load(std::memory_order_relaxed);
  outStats[1] = g_dbCloseNull.load(std::memory_order_relaxed);
  outStats[2] = g_dbCloseConstant.load(std::memory_order_relaxed);
  outStats[3] = g_dbCloseAlreadyClosed.load(std::memory_order_relaxed);
  outStats[4] = g_dbCloseNoDataBuffer.load(std::memory_order_relaxed);
  outStats[5] = g_dbCloseNotOwner.load(std::memory_order_relaxed);
  outStats[6] = g_dbCloseDeviceError.load(std::memory_order_relaxed);
  // A release deferred past this wrapper's own call (a frozen DSP plan still
  // pinned the buffer when the owner let go of it) is counted by
  // DataBuffer::recordOwnerRelease() once the plan's last removeFrozenRef()
  // actually performs it -- fold that in here so index 7/8 report every
  // owner-released buffer, not just the ones that happened to be unpinned
  // already. See the doc comment on DataBuffer::recordOwnerRelease().
  outStats[7] = g_dbCloseDeleted.load(std::memory_order_relaxed)
                + sd::DataBuffer::ownerReleaseDeletedCount();
  outStats[8] = g_dbCloseFreedBytes.load(std::memory_order_relaxed)
                + sd::DataBuffer::ownerReleaseFreedBytes();
}

void dbCloseResetDiagnostics() {
  g_dbCloseTotal.store(0, std::memory_order_relaxed);
  g_dbCloseNull.store(0, std::memory_order_relaxed);
  g_dbCloseConstant.store(0, std::memory_order_relaxed);
  g_dbCloseAlreadyClosed.store(0, std::memory_order_relaxed);
  g_dbCloseNoDataBuffer.store(0, std::memory_order_relaxed);
  g_dbCloseNotOwner.store(0, std::memory_order_relaxed);
  g_dbCloseDeviceError.store(0, std::memory_order_relaxed);
  g_dbCloseDeleted.store(0, std::memory_order_relaxed);
  g_dbCloseFreedBytes.store(0, std::memory_order_relaxed);
  g_dbCloseDeferredFrozen.store(0, std::memory_order_relaxed);
  sd::DataBuffer::resetOwnerReleaseStats();
}

void dbClose(OpaqueDataBuffer* dataBuffer) {
  g_dbCloseTotal.fetch_add(1, std::memory_order_relaxed);

  if (dataBuffer == nullptr) {
    g_dbCloseNull.fetch_add(1, std::memory_order_relaxed);
    THROW_EXCEPTION("dbClose: dataBuffer is null");
  }
  if (dataBuffer->isConstant.load(std::memory_order_acquire)) {
    g_dbCloseConstant.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (!dataBuffer->tryClose()) {
    g_dbCloseAlreadyClosed.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (!dataBuffer->hasValidDataBuffer()) {
    g_dbCloseNoDataBuffer.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (!dataBuffer->isOwner()) {
    g_dbCloseNotOwner.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  sd::DataBuffer* buffer = dataBuffer->getDataBufferDirect();
  if (buffer == nullptr) {
    g_dbCloseNoDataBuffer.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  const size_t bytes = dataBuffer->_cachedLenInBytes;
  dataBuffer->waitForNoReaders();

#if defined(SD_GCC_FUNCTRACE)
  if (dataBuffer->_cachedPrimaryPtr != nullptr) {
    sd::array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
        dataBuffer->_cachedPrimaryPtr, sd::array::BufferType::PRIMARY);
  }
#endif

  // DataBuffer::releaseForOwner() replaces the direct
  // `buffer->freeGpuOnly(); delete buffer;` pair. If a frozen DSP plan still
  // pins this buffer, throwIfFrozen() inside freeGpuOnly() would otherwise
  // fire a LIFECYCLE VIOLATION here -- on this backend that exception used to
  // propagate straight out of dbClose() (the GC-driven deallocator thread),
  // poisoning the thread's native error context for whatever op runs next on
  // it. Instead, releaseForOwner() defers the free + delete until the plan's
  // last removeFrozenRef() drains the pin count to zero. Any OTHER exception
  // (e.g. a genuine Vulkan device/queue error) still propagates via the
  // catch block below exactly as before -- note invalidateDataBuffer() is
  // only called AFTER releaseForOwner() returns normally (see comment at the
  // bottom of this function), so a genuine exception still leaves the
  // InteropDataBuffer retryable via restoreOpenAfterReleaseFailure(), same
  // as before this change.
  try {
    // The public Vulkan lifecycle entry resolves the owning device from
    // VulkanMemoryPool, waits for its write event, retires the allocation in
    // queue order, and releases any primary storage before object deletion.
    bool released = buffer->releaseForOwner(sd::DataBuffer::ReleaseKind::FREE_GPU_ONLY);
    // Only reached if releaseForOwner() didn't throw -- safe to invalidate
    // now regardless of `released`: on `false` (deferred), the owner is
    // still gone for good, ownership of the eventual free/delete has just
    // transferred to removeFrozenRef(); on `true` the free already ran.
    dataBuffer->invalidateDataBuffer();
    if (released) {
      delete buffer;
      recordSuccessfulFree(bytes);
    } else {
      recordDeferredFrozenRelease();
    }
  } catch (...) {
    g_dbCloseDeviceError.fetch_add(1, std::memory_order_relaxed);
    restoreOpenAfterReleaseFailure(dataBuffer);
    throw;
  }
}

void dbFreeBuffersOnly(OpaqueDataBuffer* dataBuffer) {
  sd::DataBuffer* buffer = nullptr;
  size_t bytes = 0;
  if (!claimOwnedBuffer(dataBuffer, buffer, bytes)) return;

  // See dbClose() above: releaseForOwner() defers the free + delete instead
  // of throwing/freeing out from under a still-pinning frozen DSP plan;
  // invalidateDataBuffer() only runs once releaseForOwner() returns
  // normally, preserving the retry-on-genuine-exception contract.
  try {
    bool released = buffer->releaseForOwner(sd::DataBuffer::ReleaseKind::FREE_GPU_ONLY);
    dataBuffer->invalidateDataBuffer();
    if (released) {
      delete buffer;
      recordSuccessfulFree(bytes);
    } else {
      recordDeferredFrozenRelease();
    }
  } catch (...) {
    g_dbCloseDeviceError.fetch_add(1, std::memory_order_relaxed);
    restoreOpenAfterReleaseFailure(dataBuffer);
    throw;
  }
}

void dbFreeBuffersOnStream(OpaqueDataBuffer* dataBuffer, void* stream) {
  sd::DataBuffer* buffer = nullptr;
  size_t bytes = 0;
  if (!claimOwnedBuffer(dataBuffer, buffer, bytes)) return;

  // See dbClose() above. The real `stream` is used only on the synchronous
  // (not-frozen) path; releaseForOwner() never replays a caller-supplied
  // stream pointer on the deferred path, since it may no longer be live by
  // the time a frozen plan's last removeFrozenRef() drains the pin count to
  // zero. invalidateDataBuffer() only runs once releaseForOwner() returns
  // normally, preserving the retry-on-genuine-exception contract.
  try {
    // Vulkan validates that the opaque stream belongs to the allocation's
    // owning device and retires the allocation in that stream's queue order.
    bool released = buffer->releaseForOwner(sd::DataBuffer::ReleaseKind::FREE_GPU_ON_STREAM, stream);
    dataBuffer->invalidateDataBuffer();
    if (released) {
      delete buffer;
      recordSuccessfulFree(bytes);
    } else {
      recordDeferredFrozenRelease();
    }
  } catch (...) {
    g_dbCloseDeviceError.fetch_add(1, std::memory_order_relaxed);
    restoreOpenAfterReleaseFailure(dataBuffer);
    throw;
  }
}

bool dbIsOwner(OpaqueDataBuffer* dataBuffer) {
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


#endif  // SD_VULKAN && HAVE_VULKAN
