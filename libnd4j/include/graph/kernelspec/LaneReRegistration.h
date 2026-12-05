/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// One shared helper for the "re-register another lane's own tables under a
// new engine name" pattern that graph/hexagon/HexagonLaneTables.cpp and
// graph/levelzero/LevelZeroLaneTables.cpp each hand-wrote separately
// (findLaneTables(source) -> rename .engine -> registerErasedLaneTables):
// copy `source`'s complete RegisteredLaneTables (admission, emission
// primitive translation, traits -- everything the struct holds) and publish
// the identical struct under `target`'s engine name. A new lane that is
// really "the same compiler-independent semantics, under a different engine
// name" (Hexagon and Level Zero both re-register the CPU-MLIR lane's tables
// today) calls this instead of hand-copying the three-line recipe again.

#ifndef LIBND4J_GRAPH_KERNELSPEC_LANEREREGISTRATION_H
#define LIBND4J_GRAPH_KERNELSPEC_LANEREREGISTRATION_H

#include <graph/kernelspec/RowDispatch.h>

#include <string>

namespace sd {
namespace kernelspec {

// Registers `target` with a copy of `source`'s own registered KernelLane
// tables. Returns "" on success, or why `source` had nothing registered
// (e.g. it was never compiled into this build) -- never throws, the same
// fail-closed shape the two callers' own hand-written versions used.
//
// `traitOverride`, when non-null, replaces the copied entry's `.traits`
// function pointer before registering `target` -- for a re-registering lane
// whose own emitter folds or schedules differently than `source`'s (for
// example a future lane that folds in DEVICE_BLOCK order over tables
// borrowed from a HOST_CHUNKS source). Left at its default `nullptr`,
// `target` keeps `source`'s own traits function completely unchanged, which
// is the correct choice whenever the only emitter behind the borrowed
// tables is `source`'s own (today, Hexagon: declaring a different fold order
// here would admit programs the one real emitter behind these tables
// actually refuses -- admission must never claim more than the real emitter
// builds). A lane with no producer of its own is never registered: an
// engine exists in the planner only once its producer registers its tables.
std::string reRegisterLaneTablesAs(const char* source, const char* target,
                                   LaneTableTraits (*traitOverride)(ErasedLaneAccessor) = nullptr);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_LANEREREGISTRATION_H
