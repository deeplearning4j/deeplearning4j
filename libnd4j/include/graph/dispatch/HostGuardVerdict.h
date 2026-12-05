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

#ifndef LIBND4J_DISPATCH_HOSTGUARDVERDICT_H
#define LIBND4J_DISPATCH_HOSTGUARDVERDICT_H

#include <cstdint>
#include <string>
#include <utility>

namespace sd {
namespace kernelspec {

// The outcome of an ADR-0145 host runtime guard over one call's operands. One
// rule for every guard: a value whose host copy is current
// (NDArray::isActualOnHostSide()) is checked on the host; a device-resident
// value is never read there (no preparePrimaryUse, no sync, no tick), and the
// device kernel that consumes it validates it and records a refusal in the
// kernel status record (execution/KernelStatusRecord.h), surfaced at the next
// op or the plan exit. Neither path syncs.
//   HOLDS            every value the guards read obeys them, or the slot
//                    carries no guard;
//   DEVICE_RESIDENT  a value a guard needs is device-resident and no
//                    host-actual value broke a guard. `message` names the
//                    operand, for the caller's DSP_DIAG line; the call
//                    proceeds;
//   VIOLATED         a host-actual value breaks a guard. `message` is the op's
//                    own refusal text; the caller rejects the call.
// The order is the severity foldVerdict keeps.
enum class HostGuardOutcome : uint8_t {
  HOLDS = 0,
  DEVICE_RESIDENT = 1,
  VIOLATED = 2,
};

struct HostGuardVerdict {
  HostGuardOutcome outcome = HostGuardOutcome::HOLDS;
  std::string message;

  bool violated() const { return outcome == HostGuardOutcome::VIOLATED; }
  bool deviceResident() const { return outcome == HostGuardOutcome::DEVICE_RESIDENT; }

  static HostGuardVerdict holds() { return HostGuardVerdict{}; }
  static HostGuardVerdict violation(std::string text) {
    return HostGuardVerdict{HostGuardOutcome::VIOLATED, std::move(text)};
  }
  static HostGuardVerdict onDevice(std::string text) {
    return HostGuardVerdict{HostGuardOutcome::DEVICE_RESIDENT, std::move(text)};
  }
};

// Folds `next` into `acc`: the more severe outcome wins (VIOLATED over
// DEVICE_RESIDENT over HOLDS); on a tie the first message stays.
inline void foldVerdict(HostGuardVerdict& acc, HostGuardVerdict next) {
  if (static_cast<uint8_t>(next.outcome) > static_cast<uint8_t>(acc.outcome)) acc = std::move(next);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_HOSTGUARDVERDICT_H
