/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The runtime half of a precompiled artifact's identity (ADR-0192): the
// identity of a LIVE range admission, the registry of lanes a host exports
// artifacts for, and the admission identity a plan's segment report carries.
// The record itself, its keys and how two records compare are the value half,
// kernelspec/ArtifactIdentity.h.

#ifndef LIBND4J_DISPATCH_ARTIFACT_IDENTITY_SLOT_H
#define LIBND4J_DISPATCH_ARTIFACT_IDENTITY_SLOT_H

#include <graph/kernelspec/ArtifactIdentity.h>
#include <graph/dispatch/LaneSegmentAdmission.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// The admitted members' row names in slot order. Empty when `rows` is set;
// otherwise why the admission names no row set (rejected, a member with no
// row, or a row name a record cannot carry).
std::string admittedRowNames(const graph::LaneSegmentAdmission& admission, int start, int end,
                             std::vector<std::string>* rows);

// Every key of kArtifactIdentityKeys for the admitted range [start, end].
// Empty when `identity` is set; otherwise why the admission has no identity.
std::string admittedArtifactIdentity(const ArtifactAbi& abi, const graph::LaneSegmentAdmission& admission,
                                     int start, int end, LongType shapeKey, ArtifactRecord* identity);

// A lane a host exports precompiled artifacts for, for a device the host need
// not have (Hexagon AOT). `registrar` registers the lane's compiler-free
// KernelLane tables: empty, or why they are unavailable. Registering the same
// engine again is a no-op.
using ArtifactLaneTablesRegistrar = std::string (*)();
bool registerArtifactExportLane(const char* engine, ArtifactLaneTablesRegistrar registrar);

// Runs every registered export lane's registrar once, so a lane compiled into
// this artifact (Hexagon, Level Zero, Metal, ...) enters registeredLaneTables()
// even when nothing has called getPlanSegmentsSummaryJson yet -- the only other
// path that reaches a registrar. Idempotent (registerErasedLaneTables already
// no-ops a repeat engine registration) and safe to call from multiple threads
// (the registry snapshot is taken under its own mutex, released before any
// registrar runs). One (engine, rejection) pair per registered export lane, in
// registration order; `rejection` is empty when the lane's tables registered.
std::vector<std::pair<std::string, std::string>> ensureArtifactExportLanesRegistered();

// The admission identity fields getPlanSegmentsSummaryJson reports for one
// segment, as a JSON member list starting with ',':
//  - the segment's own lane ("engine"), and either its admitted "profileKey",
//    "rows" and "loweringContract" or the lane's "admission" rejection; only
//    "admission" when the segment resolved no KernelSpec lowering lane;
//  - "exportTargets": per registered export lane and export profile, the same
//    admission of the range on that device ("engine", "deviceId", and
//    "profileKey" + "rows" + "loweringContract" or "admission").
// Re-runs laneSegmentAdmission with the segment's request, so a reported
// identity is the one an artifact must record.
std::string segmentAdmissionIdentityJson(const graph::GraphBackend* backend,
                                         const graph::GraphBackendRequest& request, const graph::NativeSlot* slots,
                                         int start, int end);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_ARTIFACT_IDENTITY_SLOT_H
