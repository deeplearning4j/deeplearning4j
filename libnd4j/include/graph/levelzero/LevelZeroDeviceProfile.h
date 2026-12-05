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

// What one Level Zero device measurably provides (ADR-0160), mirroring
// graph/hexagon/HexagonGraphBackend.cpp's measureHexagonDevice /
// hexagonDeviceProfile exactly -- a pattern kernelspec::DeviceProfile.h's own
// doc comment on unmetClaim() already names Level Zero as the intended
// second caller of (the shared comparator Hexagon's unmetCanonicalClaim
// used to hand-write). Declared in a header (unlike Hexagon's file-local
// functions) because the device-profile report (NativeOps_dsp_shared.cpp's
// levelZeroDeviceProfileReport) and the Level Zero producer's admission both
// need to call these without duplicating the measurement.

#ifndef LIBND4J_LEVELZERO_DEVICE_PROFILE_H
#define LIBND4J_LEVELZERO_DEVICE_PROFILE_H

#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfile.h>

#include <level_zero/ze_api.h>

#include <string>

namespace sd {
namespace graph {

// zeDeviceGetProperties + zeDeviceGetComputeProperties +
// zeDeviceGetModuleProperties for `device`, reduced to the one
// kernelspec::DeviceProfile every lane/engine answers capability queries
// from. Empty when `profile` is set; otherwise why the device cannot be
// described (a failed zeDeviceGet*Properties call, named with its
// ze_result_t). Never synthesizes a field the L0 API did not report.
std::string measureLevelZeroDevice(ze_device_handle_t device, kernelspec::DeviceProfile* profile);

// What the two property structs report, in the shape kernelspec::applyLevelZeroDeviceFacts takes (DeviceClassFacts.h):
// the FP16 / FP64 / DP4A / INT64_ATOMICS module flags, the widest of subGroupSizes, maxTotalGroupSize,
// maxGroupCountX and maxSharedLocalMemory. Pure, no ze call.
kernelspec::LevelZeroReportedFacts levelZeroReportedFacts(const ze_device_compute_properties_t& computeProps,
                                                          const ze_device_module_properties_t& moduleProps);

// The pure half of measureLevelZeroDevice: every property->DeviceProfile
// field derivation (deviceId, then the capability facts through
// kernelspec::applyLevelZeroDeviceFacts -- the one definition a canonical
// tier's sample is built by as well), with NO ze_device_handle_t
// and NO zeDeviceGet*Properties call. measureLevelZeroDevice calls this with
// the three structs it just queried; a test calls it directly with a
// hand-built stub property set -- no Level Zero driver/device needed, since
// ze_device_properties_t/ze_device_compute_properties_t/
// ze_device_module_properties_t are plain structs the vendored ze_api.h
// defines unconditionally. Requires deviceProps.type == ZE_DEVICE_TYPE_GPU
// (see measureLevelZeroDevice's own doc) before calling; this function does
// not re-check it.
kernelspec::DeviceProfile deviceProfileFromLevelZeroProperties(const ze_device_properties_t& deviceProps,
                                                               const ze_device_compute_properties_t& computeProps,
                                                               const ze_device_module_properties_t& moduleProps);

// The canonical capability tier a measured device is classified into: the highest of
// kernelspec::artifactExportProfiles(kEngineLevelZero) (the Intel Xe-LP / Xe-HPG / Xe-HPC tiers,
// DeviceClassFacts.h's LevelZeroGpuClass) whose claims the device's queries report meeting
// (DeviceProfile::unmetClaim), never by the device's PCI identity -- so a later generation that reports at least a
// tier's facts classifies into it. Empty when `profile` is set (ordinal 0); otherwise why the device meets no tier
// (the lowest tier's unmet claim). Pure: no ze call, so a test classifies a hand-built measured profile.
std::string levelZeroCanonicalProfile(const kernelspec::DeviceProfile& measured, kernelspec::DeviceProfile* profile);

// The profile this lane would admit with: the measured device, checked
// against the canonical export tiers for kEngineLevelZero
// (levelZeroCanonicalProfile), the same way HexagonGraphBackend.cpp's
// hexagonDeviceProfile checks Hexagon's. Empty when `profile` is set
// (ordinal 0); otherwise why the device has no profile -- a failed property
// query, or a device that reports less than the lowest tier claims. Fails
// closed rather than measuring the device and admitting it anyway with no
// canonical claim to check against.
std::string levelZeroDeviceProfile(ze_device_handle_t device, kernelspec::DeviceProfile* profile);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO

#endif  // LIBND4J_LEVELZERO_DEVICE_PROFILE_H
