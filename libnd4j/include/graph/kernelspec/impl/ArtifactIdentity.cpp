/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/kernelspec/ArtifactIdentity.h>
#include <graph/CanonicalBindingLayout.h>

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace sd {
namespace kernelspec {

std::string shapeKeyHex(LongType shapeKey) {
  std::ostringstream key;
  key << std::hex << std::setw(16) << std::setfill('0') << static_cast<uint64_t>(shapeKey);
  return key.str();
}

std::string readArtifactRecord(const std::string& path, ArtifactRecord* record) {
  std::ifstream input(path);
  if (!input.is_open()) return "the identity record " + path + " is absent";
  std::string line;
  int number = 0;
  while (std::getline(input, line)) {
    ++number;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const size_t equals = line.find('=');
    if (equals == std::string::npos || equals == 0)
      return path + ":" + std::to_string(number) + ": expected key=value";
    if (!record->emplace(line.substr(0, equals), line.substr(equals + 1)).second)
      return path + ":" + std::to_string(number) + ": duplicate key " + line.substr(0, equals);
  }
  if (input.bad()) return "the identity record " + path + " could not be read";
  return "";
}

std::string artifactIdentityMismatch(const ArtifactRecord& admitted, const ArtifactRecord& record,
                                     size_t artifactBytes) {
  for (const char* key : kArtifactIdentityKeys) {
    const auto live = admitted.find(key);
    if (live == admitted.end()) return std::string("the admitted identity has no ") + key;
    const auto recorded = record.find(key);
    if (recorded == record.end())
      return std::string("the artifact records no ") + key + " (admitted: " + live->second + ")";
    if (recorded->second != live->second)
      return std::string(key) + " differs: artifact " + recorded->second + ", admitted " + live->second;
  }
  const auto size = record.find("byteSize");
  if (size == record.end()) return "the artifact records no byteSize";
  if (size->second != std::to_string(artifactBytes))
    return "byteSize differs: record " + size->second + ", artifact " + std::to_string(artifactBytes);
  // ADR-0194 R4 (ruling 0156b929 (B)): what the artifact bakes, a field outside the identity keys.
  // Absent is every(); present but unreadable is never served.
  const auto baked = record.find(graph::kBakedExtentsRecordField);
  if (baked != record.end()) {
    graph::BakedExtentDeclaration declaration;
    const std::string unreadable = graph::decodeBakedExtents(baked->second, &declaration);
    if (!unreadable.empty())
      return std::string("the artifact's ") + graph::kBakedExtentsRecordField + " record is unreadable: " + unreadable;
  }
  return "";
}

std::string artifactRecordPath(const std::string& artifactPath) {
  const size_t slash = artifactPath.find_last_of("/\\");
  const size_t dot = artifactPath.find_last_of('.');
  const bool hasExtension = dot != std::string::npos && (slash == std::string::npos || dot > slash);
  return (hasExtension ? artifactPath.substr(0, dot) : artifactPath) + ".meta";
}

std::vector<DeviceProfile> artifactExportProfiles(const std::string& engine) {
  std::vector<DeviceProfile> profiles;
  for (DeviceProfile profile : coverageDeviceProfiles(engine)) {
    if (profile.ordinal >= 0) continue;
    profile.engine = engine;
    profile.ordinal = 0;
    profiles.push_back(profile);
  }
  return profiles;
}

}  // namespace kernelspec
}  // namespace sd
