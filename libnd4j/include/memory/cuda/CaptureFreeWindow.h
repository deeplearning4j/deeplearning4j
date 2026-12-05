/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_CAPTURE_FREE_WINDOW_H
#define LIBND4J_CAPTURE_FREE_WINDOW_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sd {
namespace memory {

class CudaMemoryPool;

/**
 * The window between a capture's endCapture and the seal that pins the addresses the captured graph baked (D4).
 *
 * A window watches a BOUNDED set of device addresses (the plan's to-be-pinned candidates, never unrelated frees) and
 * records which of them the pool was asked to release while the window is open. The release is the OWNER's request
 * (CudaMemoryPool::free called with the address, or the workspace ledger returning the backing that contains it), not the
 * later physical free, so a free another plan's pin defers still counts: the seal must not publish a graph over storage
 * its owner already gave up.
 *
 * Open/extend with watch(); close() or the destructor deregisters (RAII: exception safe, idempotent, noexcept). The
 * flags stay readable after close(). Nothing here allocates or locks on a path where no window is open: the pool's
 * hooks test an empty registry inside a lock the free path already holds.
 *
 * Thread-safety: watch()/close() are for the owning (capturing) thread only; releasedCount()/copyReleased() may run
 * on any thread (they take the pool's pin mutex, the same mutex the release hooks write the flags under).
 */
class CaptureFreeWindow {
 public:
  CaptureFreeWindow() = default;
  ~CaptureFreeWindow() { close(); }

  CaptureFreeWindow(const CaptureFreeWindow&) = delete;
  CaptureFreeWindow& operator=(const CaptureFreeWindow&) = delete;
  CaptureFreeWindow(CaptureFreeWindow&&) = delete;
  CaptureFreeWindow& operator=(CaptureFreeWindow&&) = delete;

  /**
   * Adds `addresses` to the watch set, registering the window with the pool on the first call. Addresses released
   * BEFORE they are added are not seen (they were not baked yet, or their release was skipped by the capture rules).
   * Strong guarantee: on allocation failure nothing is registered or changed and the exception propagates.
   */
  void watch(std::vector<std::uintptr_t>&& addresses);

  /** Deregisters from the pool. Idempotent, noexcept. The recorded flags remain readable. */
  void close() noexcept;

  bool isOpen() const noexcept { return open_; }

  /** Watched addresses released since they joined the set. */
  std::size_t releasedCount() const;

  /** Copies up to `max` released addresses (ascending) into `out`; returns how many were copied. */
  std::size_t copyReleased(void** out, std::size_t max) const;

 private:
  friend class CudaMemoryPool;
  // Sorted, unique. Immutable for readers once registered except through watch() (swap under the pool mutex).
  std::vector<std::uintptr_t> watched_;
  // Parallel to watched_; written ONLY under the pool's graphBakedMutex_.
  std::vector<std::uint8_t> released_;
  std::size_t releasedCount_ = 0;
  bool open_ = false;
};

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_CAPTURE_FREE_WINDOW_H
