/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_LANE_ENGINE_NAMES_H
#define LIBND4J_KERNELSPEC_LANE_ENGINE_NAMES_H

// A leaf header (std::string/std::vector only) so a translation unit that needs just the NAMES of the
// lanes -- ADR-0167's nd4j.dsp.opLaneRoute validator in system/config/ -- does not pull RowDispatch.h
// or the KernelSpec machinery into its includes.

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// Every lane engine name in the one registry the KernelSpec census iterates: RowDispatch.h
// registeredLaneTables(), read after every export lane's registrar has run
// (ensureArtifactExportLanesRegistered) and, on a TPU artifact, after the StableHLO lane's tables have
// registered (ensureStableHloLaneTables) -- the same sequence KernelLaneCoverage.cpp runs before it
// walks that registry, so a lane the census reports is a lane this function names and the reverse.
// These are the strings registerLaneTables() was called with (kEngine*), which are also the
// `laneName()` the row-dispatch route gate compares an `<lane>/<route>` qualifier against. In
// registration order, without duplicates. Defined in graph/dispatch/impl/ArtifactIdentitySlot.cpp.
std::vector<std::string> registeredLaneEngineNames();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LANE_ENGINE_NAMES_H
