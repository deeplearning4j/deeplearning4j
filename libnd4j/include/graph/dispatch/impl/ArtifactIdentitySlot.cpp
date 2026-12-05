/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/kernelspec/LoweringContractIdentity.h>
// kEngineStableHlo's tables register through ensureStableHloLaneTables(), never a file-scope static
// initializer (see that header). SD_TPU-only: this .cpp is shared by every backend.
#ifdef SD_TPU
#include <graph/tpu/StableHloKernelExprEmitter.h>
#endif

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace sd {
namespace kernelspec {
namespace {

std::string jsonString(const std::string& value) {
  std::string out = "\"";
  for (const char c : value) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char escaped[8];
          std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += escaped;
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

struct ExportLane {
  std::string engine;
  ArtifactLaneTablesRegistrar registrar;
};

struct ExportLaneRegistry {
  std::mutex mutex;
  std::vector<ExportLane> lanes;
};

ExportLaneRegistry& exportLaneRegistry() {
  static ExportLaneRegistry registry;
  return registry;
}

// The admitted identity members ("profileKey", "rows" and "loweringContract"), or the "admission" rejection.
std::string admissionJson(const graph::LaneSegmentAdmission& admission, int start, int end) {
  std::vector<std::string> rows;
  const std::string noRows = admittedRowNames(admission, start, end, &rows);
  if (!noRows.empty()) return ",\"admission\":" + jsonString(noRows);
  std::string json = ",\"profileKey\":" + jsonString(admission.device.profileKey()) + ",\"rows\":[";
  for (size_t i = 0; i < rows.size(); ++i) json += (i > 0 ? "," : "") + jsonString(rows[i]);
  return json + "],\"loweringContract\":" + jsonString(loweringContractFingerprint(admission.members));
}

}  // namespace

std::string admittedRowNames(const graph::LaneSegmentAdmission& admission, int start, int end,
                             std::vector<std::string>* rows) {
  if (!admission.admitted()) return "the range is not admitted: " + admission.rejection;
  if (end < start || admission.members.size() != static_cast<size_t>(end - start + 1))
    return "the admission holds " + std::to_string(admission.members.size()) + " members for slots " +
           std::to_string(start) + "-" + std::to_string(end);
  std::vector<std::string> names;
  for (size_t i = 0; i < admission.members.size(); ++i) {
    const KernelSpec* row = admission.members[i].row;
    const std::string slot = std::to_string(start + static_cast<int>(i));
    if (row == nullptr) return "slot " + slot + " resolves no KernelSpec row";
    if (row->name.empty() || row->name.find_first_of(",=\r\n") != std::string::npos)
      return "row '" + row->name + "' of slot " + slot + " has no record-safe name";
    names.push_back(row->name);
  }
  *rows = std::move(names);
  return "";
}

std::string admittedArtifactIdentity(const ArtifactAbi& abi, const graph::LaneSegmentAdmission& admission,
                                     int start, int end, LongType shapeKey, ArtifactRecord* identity) {
  std::vector<std::string> names;
  const std::string noRows = admittedRowNames(admission, start, end, &names);
  if (!noRows.empty()) return noRows;
  if (admission.device.engine.empty()) return "the admission names no lane engine";
  std::string rows;
  for (const std::string& name : names) rows += (rows.empty() ? "" : ",") + name;
  *identity = {{"cacheAbi", abi.cacheAbi},
               {"adapterAbi", abi.adapterAbi},
               {"engine", admission.device.engine},
               {"profileKey", admission.device.profileKey()},
               {"startSlot", std::to_string(start)},
               {"endSlot", std::to_string(end)},
               {"shapeKey", shapeKeyHex(shapeKey)},
               {"rows", rows},
               {"loweringContract", loweringContractFingerprint(admission.members)}};
  return "";
}

bool registerArtifactExportLane(const char* engine, ArtifactLaneTablesRegistrar registrar) {
  if (engine == nullptr || *engine == '\0' || registrar == nullptr) return false;
  ExportLaneRegistry& registry = exportLaneRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const ExportLane& lane : registry.lanes)
    if (lane.engine == engine) return true;
  registry.lanes.push_back({engine, registrar});
  return true;
}

std::vector<std::pair<std::string, std::string>> ensureArtifactExportLanesRegistered() {
  std::vector<ExportLane> lanes;
  {
    ExportLaneRegistry& registry = exportLaneRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    lanes = registry.lanes;
  }
  std::vector<std::pair<std::string, std::string>> results;
  results.reserve(lanes.size());
  for (const ExportLane& lane : lanes) results.emplace_back(lane.engine, lane.registrar());
  return results;
}

std::vector<std::string> registeredLaneEngineNames() {
  // The exact preparation KernelLaneCoverage.cpp runs before it walks registeredLaneTables(): lanes
  // that register lazily (export lanes, StableHLO) enter the registry only once their registrar runs.
  (void)ensureArtifactExportLanesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  std::vector<std::string> names;
  for (const RegisteredLaneTables& lane : registeredLaneTables()) {
    if (std::find(names.begin(), names.end(), lane.engine) == names.end()) names.push_back(lane.engine);
  }
  return names;
}

std::string segmentAdmissionIdentityJson(const graph::GraphBackend* backend,
                                         const graph::GraphBackendRequest& request, const graph::NativeSlot* slots,
                                         int start, int end) {
  // Admission reads shape records only; the admission API takes the plan's slot table mutable.
  graph::NativeSlot* slotTable = const_cast<graph::NativeSlot*>(slots);
  std::string json;
  if (backend == nullptr) {
    json = ",\"admission\":" + jsonString("the segment resolved no graph backend");
  } else if (backend->kernelLaneEngine() == nullptr || *backend->kernelLaneEngine() == '\0') {
    json = ",\"admission\":" + jsonString(std::string(backend->name()) + " is not a KernelSpec lowering lane");
  } else {
    json = ",\"engine\":" + jsonString(backend->kernelLaneEngine()) +
           admissionJson(graph::laneSegmentAdmission(*backend, request, slotTable, start, end, request.totalSlots),
                         start, end);
  }

  const std::vector<std::pair<std::string, std::string>> lanes = ensureArtifactExportLanesRegistered();
  if (lanes.empty()) return json;
  json += ",\"exportTargets\":[";
  bool first = true;
  for (const auto& lane : lanes) {
    const std::string& engine = lane.first;
    const std::string& noTables = lane.second;
    for (const DeviceProfile& device : artifactExportProfiles(engine)) {
      json += std::string(first ? "" : ",") + "{\"engine\":" + jsonString(engine) +
              ",\"deviceId\":" + jsonString(device.deviceId);
      first = false;
      json += noTables.empty()
                  ? admissionJson(graph::laneSegmentAdmission(engine.c_str(), device, request, slotTable, start,
                                                              end, request.totalSlots),
                                  start, end)
                  : ",\"admission\":" + jsonString(noTables);
      json += "}";
    }
  }
  return json + "]";
}

}  // namespace kernelspec
}  // namespace sd
