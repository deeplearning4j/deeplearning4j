/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// Compiled into every build that compiles graph/cpu/CpuKernelExprLane.cpp --
// the CPU and Hexagon artifacts. CUDA excludes graph/cpu/*.cpp
// (MainBuildFlow.cmake CUDA_FOREIGN_BACKEND_SOURCES) and Vulkan excludes both
// graph/cpu and graph/hexagon (_non_vulkan_graph_sources); on exactly those
// two backends this TU must compile to nothing, or the link fails on the
// undefined ensureCpuKernelLaneMetadata. A host exporting Hexagon AOT
// artifacts is a CPU build: no Hexagon runtime is needed.

#include <system/common.h>

#if defined(SD_CUDA) || defined(SD_VULKAN)

#else

#include <graph/hexagon/HexagonLaneTables.h>

#include <graph/cpu/CpuKernelExprMetadata.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LaneReRegistration.h>
#include <graph/kernelspec/RowDispatch.h>

namespace sd {
namespace graph {

namespace {
// ADR-0144/G1: CPU-MLIR's own fused_kernel ABI now carries a compaction
// dispatch's scratch as host-owned memref arguments the live
// MlirCpuGraphBackend JIT process supplies per invocation
// (CpuIRBuilder::buildModule, MlirCpuGraphBackend::executeSegment's
// DynamicOutputResizer overload) -- that wiring is this process's own, not
// part of the exported module's IR. Hexagon re-registers CPU-MLIR's tables
// to admit the SAME op patterns for its own AOT artifact export
// (registerArtifactExportLane below), but has no persistent scratch ABI or
// host count-readback of its own: a Hexagon-targeted artifact for a
// compaction dispatch would carry the new scratch memref arguments with no
// vendor-runtime caller that knows to supply them. Everything else about
// CPU-MLIR's traits (fold order, kind, FMA policy, ...) is exactly what the
// one real emitter behind these tables (CPU-MLIR's own) builds, so only the
// binder-owned fields are overridden -- never a second, independently-folded
// traits recipe (LaneReRegistration.h's own warning against that). The same
// holds for ADR-0194 R1's range SHAPE_TABLE: CPU-MLIR's executeSegment stages
// it, Hexagon's binder does not yet, so bindsRangeShapeTable is false here and
// admitDispatchRange runs each table-carrying member as its own dispatch, as
// before the range table existed.
kernelspec::LaneTableTraits hexagonTraitsWithoutDataDependentExtents(kernelspec::ErasedLaneAccessor) {
  kernelspec::LaneTableTraits result = CpuLaneTypeMetadata::traits();
  result.dataDependentExtents = false;
  result.bindsRangeShapeTable = false;
  return result;
}
}  // namespace

std::string ensureHexagonLaneTables() {
  ensureCpuKernelLaneMetadata();
  return kernelspec::reRegisterLaneTablesAs(kernelspec::kEngineCpuMlir, kernelspec::kEngineHexagon,
                                            &hexagonTraitsWithoutDataDependentExtents);
}

namespace {

// Hexagon artifacts are exported on a host (getPlanSegmentsSummaryJson "exportTargets"), for
// every canonical "hexagon:v<arch>" profile.
[[maybe_unused]] const bool kHexagonExportLaneRegistered =
    kernelspec::registerArtifactExportLane(kernelspec::kEngineHexagon, &ensureHexagonLaneTables);

}  // namespace

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA || SD_VULKAN
