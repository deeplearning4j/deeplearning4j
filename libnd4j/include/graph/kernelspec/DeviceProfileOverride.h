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

// The device-profile override (ADR-0189): the ONE way to make a lane lower for a device that has LESS than the
// hardware under it.
//
// A device limit is legalized exactly in the lowering (ADR-0184, TypeLegalization), but the legalizing paths --
// VulkanSoftFloat64Pass, VulkanWideIntegerPass, the packed 8- / 16-bit storage, the FP8 widen / narrow -- run only on
// a device that really lacks the feature, so on a capable host they were never executed against native. The override
// removes capabilities from the profile every lane sees, so a capable device runs the exact soft path and the result
// is compared with native on the same machine.
//
// What it is NOT: it never adds a capability. A device cannot be made more capable than it is, and an override that
// would say so (a '+CAP' assertion or a canonical profile that claims a capability a registered device lacks) is
// rejected when it is set, and again when a device registers later.
//
// Spec grammar (whitespace is ignored, capability names are case-insensitive):
//
//   spec   := '' | entry (';' entry)*
//   entry  := engine '=' item (',' item)*     engine := a lane engine name (KernelExprEmitter.h kEngine*) | '*'
//   item   := '-' CAP    remove CAP from every registered device of the engine
//           | '+' CAP    assert CAP: every registered device of the engine already has it, else the spec is rejected
//           | NAME       a canonical device profile of that engine ("vulkan:mali"): remove whatever the hardware
//                        has and the profile lacks; rejected when the profile claims what a device lacks
//   CAP    := FP16 | BF16 | FP8 | FP64 | INT64 | INT8 | STORAGE16 | SUBGROUP | ATOMICS | MATRIX_UNIT | STORAGE8 |
//             INT8_DOT
//
// Where it is applied (never per engine):
//   - registeredDeviceProfiles() returns restrictDeviceProfile() of every registered (live) profile, so every
//     admission, the coverage census and GraphBackend::slotDeviceProfile see the effective device. Canonical
//     offline samples are other devices and are never restricted.
//   - A lowering that reads the raw hardware features instead of the profile asks deviceProfileOverrideRemoves()
//     (Vulkan's SPIR-V pipeline, which inserts the soft passes from its raw caps).
//   - A lane whose live profile is not in the registry restricts its measurement with restrictDeviceProfile()
//     (Level Zero, before the tier classification).
//
// Caches: the normalized spec is the DEVICE_PROFILE input of the DispatchEpoch (every plan / segment / Triton /
// delegation key already carries the epoch fingerprint), and a restricted profile has its own profileKey(), so every
// key built from the profile differs. Nothing is cleared when the override changes; a key built under an earlier
// override simply is not found, and returning to it finds its artifacts again.
//
// Thread-safety: the state is one process-wide value guarded by one mutex; readers that find no override active take
// one atomic load. It is NOT thread-local: admission and compiled plans are shared, so a graph that runs on another
// thread while an override is set sees it.

#ifndef LIBND4J_KERNELSPEC_DEVICE_PROFILE_OVERRIDE_H
#define LIBND4J_KERNELSPEC_DEVICE_PROFILE_OVERRIDE_H

#include <graph/kernelspec/DeviceProfile.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// Replaces the process-wide override with `spec` (an empty spec removes it) and returns the previous NORMALIZED spec
// (what a caller passes back to restore it). Throws (the previous override stays in force) for an unknown engine,
// capability or canonical-profile name, a malformed item, a '+CAP' or a canonical profile that needs a capability a
// registered device of the engine lacks, and a '+CAP' or canonical profile for an engine with no registered device
// (it cannot be checked against hardware; '-CAP' needs none and may name any known engine, so the JVM-start
// environment variable can set it before a backend has registered its devices).
std::string setDeviceProfileOverride(const std::string& spec);

// The override in force as normalized text (engines sorted, items in capability order, duplicates merged); empty
// when none. The cache-key form: equal overrides in any spelling give equal text.
std::string deviceProfileOverrideSpec();

// True when an override is in force. One atomic load.
bool deviceProfileOverrideActive();

// Whether the override removes `capability` from `engine`'s devices (the engine's own items and the '*' items). For
// a lowering that reads raw hardware features: false when no override is in force.
bool deviceProfileOverrideRemoves(const std::string& engine, DeviceCapability capability);

// The capabilities the override removes from `engine`'s devices as ',' separated names in capability order, empty
// when it removes none: the part of a cache key a raw-feature consumer folds in.
std::string deviceProfileOverrideKey(const std::string& engine);

// `hardware` as the lanes must see it under the override: the removed capabilities cleared and the types they carry
// taken out of the storage and compute lists (an empty list, "every type", is first expanded). `hardware` itself when
// no override applies to it, when it removes nothing the device has, and for an unrestricted profile.
DeviceProfile restrictDeviceProfile(const DeviceProfile& hardware);

// Empty when the override can hold on `hardware` (it asserts nothing, and names no profile, that the device lacks),
// else the reason. registerDeviceProfile asks it before it stores a device.
std::string deviceProfileOverrideRejects(const DeviceProfile& hardware);

// Re-resolves the canonical-profile items against the registered devices after one registered. Cheap when no
// override is in force.
void refreshDeviceProfileOverride();

// "DEVICE_PROFILE_OVERRIDE engine=<e> device=<id> requested=<items> effective=<capabilities> removed=[..]" for every
// registered device of every engine the override names, or the single
// "DEVICE_PROFILE_OVERRIDE engine=* requested=none effective=hardware removed=[]" line when none is in force. Each
// line ends with a newline; no value contains a space.
std::string formatDeviceProfileOverrideReport();

// The registry read without the override: what the hardware is. Defined in DeviceProfile.cpp, where the registry
// lives.
std::vector<DeviceProfile> registeredHardwareDeviceProfiles(const std::string& engine);

// The canonical offline sample profiles of `engine` (never restricted). Defined in DeviceProfile.cpp.
std::vector<DeviceProfile> canonicalDeviceProfiles(const std::string& engine);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DEVICE_PROFILE_OVERRIDE_H
