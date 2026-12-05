/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_TEARDOWN_FAULT_H
#define LIBND4J_TEARDOWN_FAULT_H

#include <cstddef>
#include <cstdio>
#include <graph/DspDiagnostics.h>
#include <graph/DspThreadState.h>
#include <memory/DspFaultCounters.h>

namespace sd {
namespace graph {

/**
 * A fault found while a plan is being destroyed. Destructors cannot throw, and an error context set
 * from one is erased by the success path of the enclosing JNI call, so the fault is parked here (per
 * thread: the state it protects is per thread) until the outer execution's platformEndExecution or the
 * next JNI/C-API boundary turns it into a failure. Never throws, never allocates (the DSP_DIAG ring is
 * preallocated; the call is wrapped so a diagnostics failure cannot escape a destructor).
 */
class TeardownFault {
 public:
  static constexpr size_t kCapacity = 384;

  /**
   * Records a fault. The first record on a thread keeps its text; later ones are only counted.
   * Every record also bumps the always-on process counter (memory::DspFaultKind::TEARDOWN, readable through NativeOps
   * getDspFaultCount and logged at ERROR by the Java shutdown hook) and is emitted to DSP_DIAG(MEMORY) at record time, so a fault
   * raised by the last plan free before process exit (no later boundary on this thread to consume it) is still visible.
   * Ring only: no sync, no CUDA call.
   */
  static void record(const void* plan, const char* detail) noexcept {
    memory::recordDspFault(memory::DspFaultKind::TEARDOWN, "plan_teardown_fault");
    State& state = current();
    if (state.count++ == 0) {
      std::snprintf(state.text, kCapacity, "plan teardown fault (plan=%p): %s",
                    plan, detail != nullptr ? detail : "");
    }
    try {
      DSP_DIAG(MEMORY, "TEARDOWN_FAULT plan=%p count=%u: %s", plan, state.count, detail != nullptr ? detail : "");
    } catch (...) {
      // a destructor must not throw because a diagnostic did
    }
  }

  /**
   * Records a fault when `plan` is the plan whose execution scope is open on this thread (the replay owner marker,
   * DspThreadState.h). Returns true when it recorded. Header-only so the free path and the injection hook share ONE predicate.
   */
  static bool recordIfReplayOwner(const void* plan) noexcept {
    if (!DspReplayOwner::isCurrent(plan)) return false;
    record(plan, "plan was torn down while it is the replay owner of this thread (its own execution scope is still open)");
    return true;
  }

  /** True when this thread has an unconsumed fault. */
  static bool pending() noexcept { return current().count != 0; }

  /** Copies the pending fault text without consuming it. Returns false when none is pending. */
  static bool peek(char* out, size_t capacity) noexcept { return copy(out, capacity, false); }

  /** Consumes the pending fault. Returns false when none was pending. */
  static bool take(char* out, size_t capacity) noexcept { return copy(out, capacity, true); }

 private:
  struct State {
    unsigned count = 0;
    char text[kCapacity] = {0};
  };

  static State& current() noexcept {
    static thread_local State state;
    return state;
  }

  static bool copy(char* out, size_t capacity, bool consume) noexcept {
    State& state = current();
    if (state.count == 0) return false;
    if (out != nullptr && capacity > 0) {
      if (state.count > 1) {
        std::snprintf(out, capacity, "%s (+%u more)", state.text, state.count - 1);
      } else {
        std::snprintf(out, capacity, "%s", state.text);
      }
    }
    if (consume) {
      state.count = 0;
      state.text[0] = '\0';
    }
    return true;
  }
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_TEARDOWN_FAULT_H
