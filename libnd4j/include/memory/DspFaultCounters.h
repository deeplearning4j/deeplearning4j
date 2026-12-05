/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Process-lifetime DSP FAULT counters (always on).
//
// A fault is an invariant violation that the DSP failed closed on: a plan torn down under another plan's capture or as its own replay owner (TeardownFault),
// a graph-baked address released between endCapture and the seal (D4), a capture-stream claim/release violation (F). Each is also written to DSP_DIAG, which is
// a no-op with diagnostics off, and to an error context that the next successful execute erases. These counters are what never goes away: one relaxed atomic
// increment at record time, readable through NativeOps (getDspFaultCount / getDspLastFaultReason) and logged at ERROR by the Java shutdown hook when non-zero.
//
// Same intent and shape as memory/cuda/DeviceAllocationFailureCounters.h. Header-only and CUDA-free so every backend and every producer can include it; a NEW header, so
// no existing translation unit recompiles until a producer adds the include. No allocation, no lock, no sync, no CUDA call, no printf: callable from a destructor and from
// noexcept teardown.
//

#ifndef LIBND4J_DSPFAULTCOUNTERS_H
#define LIBND4J_DSPFAULTCOUNTERS_H

#include <atomic>
#include <cstdint>

namespace sd {
namespace memory {

/** The numbering is part of the NativeOps contract (Java mirrors it: NativeOpsHolder.DSP_FAULT_*). Append only. */
enum class DspFaultKind : int { TEARDOWN = 0, SEAL_WINDOW = 1, CAPTURE_CLAIM = 2 };
constexpr int kDspFaultKindCount = 3;

namespace dsp_fault_detail {
struct Cell {
  std::atomic<std::uint64_t> count{0};
  std::atomic<const char*> lastReason{nullptr};
};
// One table per shared library. Trivially destructible members: a fault recorded while the process is exiting touches no destroyed object.
inline Cell* cells() noexcept {
  static Cell table[kDspFaultKindCount];
  return table;
}
}  // namespace dsp_fault_detail

/**
 * Records one fault. `reasonLiteral` MUST have static storage duration (a string literal): that is what makes the last-reason pointer race-free without a copy.
 * Dynamic detail (plan pointer, addresses, segment range) belongs in DSP_DIAG and the exception text, not here.
 */
inline void recordDspFault(DspFaultKind kind, const char* reasonLiteral) noexcept {
  const int index = static_cast<int>(kind);
  if (index < 0 || index >= kDspFaultKindCount) return;
  dsp_fault_detail::Cell& cell = dsp_fault_detail::cells()[index];
  cell.count.fetch_add(1, std::memory_order_relaxed);
  if (reasonLiteral != nullptr) cell.lastReason.store(reasonLiteral, std::memory_order_relaxed);
}

/** Faults of `kind` since process start; a negative kind sums every kind. */
inline std::uint64_t dspFaultCount(int kind) noexcept {
  if (kind >= 0) {
    return kind < kDspFaultKindCount ? dsp_fault_detail::cells()[kind].count.load(std::memory_order_relaxed) : 0;
  }
  std::uint64_t total = 0;
  for (int i = 0; i < kDspFaultKindCount; ++i) total += dsp_fault_detail::cells()[i].count.load(std::memory_order_relaxed);
  return total;
}

/** Reason literal of the most recent fault of `kind`; never null, empty when there is none or the kind is out of range (a negative kind has no single last reason). */
inline const char* dspLastFaultReason(int kind) noexcept {
  if (kind < 0 || kind >= kDspFaultKindCount) return "";
  const char* reason = dsp_fault_detail::cells()[kind].lastReason.load(std::memory_order_relaxed);
  return reason != nullptr ? reason : "";
}

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_DSPFAULTCOUNTERS_H
