/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The identity of a precompiled lowering-lane artifact: the central range
// admission it was compiled from. An exporter writes `<artifact>.meta`
// (key=value lines) next to every precompiled `<artifact>.bin`; a device that
// runs precompiled kernels (Hexagon strict AOT, Vulkan precompiled-only)
// recomputes every identity key from its own laneSegmentAdmission and imports
// the artifact only when all of them match, failing closed with both sides
// otherwise. Nothing here names an engine: the lane supplies only its ABI
// values.
//
// This header is the value half (the record, its keys, how it is read and
// compared, the export profiles). Everything that reads a live admission or
// the export-lane registry -- admittedArtifactIdentity, the export-lane
// registrars, the segment identity JSON -- is the runtime half,
// graph/dispatch/ArtifactIdentitySlot.h (ADR-0192).

#ifndef LIBND4J_KERNELSPEC_ARTIFACT_IDENTITY_H
#define LIBND4J_KERNELSPEC_ARTIFACT_IDENTITY_H

#include <graph/kernelspec/DeviceProfile.h>
#include <system/common.h>

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

using ArtifactRecord = std::map<std::string, std::string>;

// The keys every artifact identity carries, in record order. `rows` is the
// admitted members' KernelSpec row names (RowDispatch::row), comma-joined in
// slot order; `shapeKey` is the plan shape key as 16 lower-case hex digits;
// `loweringContract` is what those rows lower to (LoweringContractIdentity.h,
// 64 lower-case hex digits), so an artifact baked by an earlier lowering of the
// same rows never matches.
inline constexpr const char* kArtifactIdentityKeys[] = {"cacheAbi",  "adapterAbi", "engine", "profileKey",      "startSlot",
                                                        "endSlot",   "shapeKey",   "rows",   "loweringContract"};

// The lane's artifact ABI values (its cache-format and kernel-adapter ABI).
struct ArtifactAbi {
  std::string cacheAbi;
  std::string adapterAbi;
};

std::string shapeKeyHex(LongType shapeKey);

// The key=value lines of an identity record (blank and '#' lines skipped).
// Empty when `record` is set; otherwise why it cannot be read (absent,
// unreadable, malformed, a duplicate key).
std::string readArtifactRecord(const std::string& path, ArtifactRecord* record);

// Empty iff `record` carries every identity key with the admitted value and
// its byteSize equals `artifactBytes`; otherwise the first difference, naming
// both sides.
std::string artifactIdentityMismatch(const ArtifactRecord& admitted, const ArtifactRecord& record,
                                     size_t artifactBytes);

// `<artifact>.meta` for `<artifact>.<ext>`.
std::string artifactRecordPath(const std::string& artifactPath);

// The device profiles `engine`'s artifacts are exported for: each canonical
// coverage profile (coverageDeviceProfiles, ordinal -1) with its engine set and
// placed on device ordinal 0 -- the profile the lane's device registers for
// its one device, so an export admission's profileKey is the device's.
std::vector<DeviceProfile> artifactExportProfiles(const std::string& engine);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ARTIFACT_IDENTITY_H
