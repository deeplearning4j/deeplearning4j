/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include <graph/kernelspec/LaneReRegistration.h>

namespace sd {
namespace kernelspec {

// AdmissionLaneTraitsScope (RowDispatch.h): lives with re-registration because
// a re-registration's traits override is what this binding carries into a
// borrowed lane's own admission callbacks.
namespace {
thread_local const LaneTableTraits* tlAdmissionLaneTraits = nullptr;
}  // namespace

const LaneTableTraits* activeAdmissionLaneTraits() { return tlAdmissionLaneTraits; }

AdmissionLaneTraitsScope::AdmissionLaneTraitsScope(const LaneTableTraits& traits)
    : previous_(tlAdmissionLaneTraits) {
  tlAdmissionLaneTraits = &traits;
}

AdmissionLaneTraitsScope::~AdmissionLaneTraitsScope() { tlAdmissionLaneTraits = previous_; }

std::string reRegisterLaneTablesAs(const char* source, const char* target,
                                   LaneTableTraits (*traitOverride)(ErasedLaneAccessor)) {
  if (source == nullptr || *source == '\0') return "reRegisterLaneTablesAs: no source engine named";
  if (target == nullptr || *target == '\0') return "reRegisterLaneTablesAs: no target engine named";
  RegisteredLaneTables tables;
  if (!findLaneTables(source, tables))
    return std::string("lane ") + source + " registered no compiler-independent KernelLane metadata";
  tables.engine = target;
  if (traitOverride != nullptr) tables.traits = traitOverride;
  registerErasedLaneTables(tables);
  return "";
}

}  // namespace kernelspec
}  // namespace sd
