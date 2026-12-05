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

#ifndef LIBND4J_CORE_DISPATCH_EPOCH_H
#define LIBND4J_CORE_DISPATCH_EPOCH_H

// ADR-0168 section 3 "DispatchEpoch". A leaf header (same discipline as RoutingPolicy.h): it includes
// nothing but system/common.h and the standard library, so the config classes whose setters report into
// it, the plan/segment cache keys that read it and the census can all include it without a cycle.
//
// What it is: for every class of MUTABLE routing input that admission reads live (the per-op routing
// policy, the numerics permissions, the helper configuration, the Triton compile scope), a hash of that
// input's current VALUE, plus one combined fingerprint over all of them and a monotonic generation.
//
//   - The OWNER of an input reports its value when it is initialized and whenever it changes (the
//     setter), never on a read path.
//   - Cache keys use fingerprint(), the FNV-1a of the VALUES: deterministic across processes and
//     builds, so it may be part of a persisted identity, and returning an input to an earlier value
//     legitimately finds the artifacts compiled under that value again.
//   - generation() exists only to detect "something changed" cheaply.
//   - Nothing is cleared when an input changes (ADR-0167 "Plan caching"): a change affects plans and
//     segments compiled afterwards because their key now differs.

#include <system/common.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace sd {
namespace config {

// One entry per input class. The order is the order of the combined fingerprint and of describe().
enum class DispatchInput : uint8_t {
  ROUTING_POLICY = 0,     // RoutingPolicy: the three levels' rule text
  NUMERICS_PERMISSION,    // approximate transcendentals, TF32 opt-ins, FP16-compute (contraction reading), reassociated folds
  HELPER_CONFIG,          // helper enable switches, disabled-engine mask, engine priority order
  COMPILE_SCOPE,          // Triton compile scope: compileAll / includeTypes / graphCapture
  DEVICE_PROFILE,         // the device-profile override (ADR-0189): the capabilities removed from the device every lane sees
  COUNT_
};

// Stable display name of an input ("ROUTING_POLICY", ...), used by describe() and the census JSON.
SD_LIB_EXPORT const char* dispatchInputName(DispatchInput input);

// FNV-1a 64-bit over the bytes of `canonicalText`. Never std::hash: the fingerprint is persisted, so the
// value must be identical across processes, standard libraries and builds.
SD_LIB_EXPORT uint64_t dispatchValueHash(const std::string& canonicalText);

class SD_LIB_EXPORT DispatchEpoch {
 public:
  static DispatchEpoch& getInstance();

  // Reports the hash of one input's current value. A hash equal to the stored one changes nothing; a
  // different one recomputes the combined fingerprint under a mutex and bumps the generation.
  void report(DispatchInput input, uint64_t valueHash);

  // Reports one named COMPONENT of an input whose value is owned by several classes (the numerics
  // permissions live in CoreConfig, DspConfig and TritonConfig; the routing policy has three levels).
  // The input's canonical text lists every component of the input in a fixed order
  // ("<name>=<length>:<value>;" each), so it is identical whichever owner reported last; the input hash
  // is dispatchValueHash of that text. `component` must be one of the names declared for `input` in
  // DispatchEpoch.cpp: an unknown name throws, so a typo cannot silently create a second input.
  // A component nobody has reported yet reads as "?".
  void reportComponent(DispatchInput input, const char* component, const std::string& canonicalValue);

  // The combined fingerprint: FNV-1a over the per-input hashes in enum order. ONE lock-free atomic load:
  // it is on the DSP plan-acquire path, executed every graph run.
  uint64_t fingerprint() const { return _fingerprint.load(std::memory_order_acquire); }

  // Monotonic count of fingerprint-changing reports.
  uint64_t generation() const { return _generation.load(std::memory_order_acquire); }

  // The stored value hash of one input.
  uint64_t inputHash(DispatchInput input) const;

  // The canonical text behind a component-reported input (empty for an input only ever fed through
  // report()). For reports and diagnostics.
  std::string canonicalText(DispatchInput input) const;

  // "<INPUT>=<16 hex digits>;..." in enum order, for reports and the census JSON.
  std::string describe() const;

 private:
  DispatchEpoch();
  DispatchEpoch(const DispatchEpoch&) = delete;
  DispatchEpoch& operator=(const DispatchEpoch&) = delete;

  // Both require _mutex held.
  void storeInputHashLocked(int index, uint64_t valueHash);
  void recomputeFingerprintLocked();

  static constexpr int kInputCount = static_cast<int>(DispatchInput::COUNT_);
  static constexpr int kMaxComponents = 8;

  mutable std::mutex _mutex;
  std::atomic<uint64_t> _inputHash[kInputCount];
  std::string _componentValue[kInputCount][kMaxComponents];
  std::string _canonicalText[kInputCount];
  std::atomic<uint64_t> _fingerprint{0};
  std::atomic<uint64_t> _generation{0};
};

}  // namespace config
}  // namespace sd

#endif  // LIBND4J_CORE_DISPATCH_EPOCH_H
