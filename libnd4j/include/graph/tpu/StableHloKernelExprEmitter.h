/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_TPU_STABLEHLOKERNELEXPREMITTER_H
#define LIBND4J_TPU_STABLEHLOKERNELEXPREMITTER_H

#include <system/common.h>

#ifdef SD_TPU

#include <array/DataType.h>
#include <graph/kernelspec/KernelExprEmitter.h>

#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>

namespace sd {
namespace kernelspec { struct RowDispatch; }
namespace graph {

// Registers kEngineStableHlo's lane tables (RowDispatch.h section 6) if this
// process has not already done so. A bare file-scope static initializer is
// not a reliable registration path -- CpuKernelExprLane.cpp's
// ensureCpuKernelLaneMetadata() and KernelSpecConsistency.cpp's
// ensureCheckableLaneMetadataRegistered() (for Acl/Nnapi) exist precisely
// because a lane whose only cross-TU reference is a runtime-conditional
// device path (TpuGraphBackend::compileSegment, reached only when a real
// PJRT device compiles a segment) can have its own file-scope registration
// never observed by a coverage/catalog walk that constructs no TPU backend
// instance. Callers that need the lane present before reading
// registeredLaneTables() (KernelLaneCoverage.cpp's
// formatKernelLaneCoverageReport) call this first, exactly as the coverage
// report already does for Hexagon/LevelZero/Metal's export-lane registrars.
// Idempotent: a function-local static bool, safe to call from every such
// entry point.
SD_LIB_EXPORT void ensureStableHloLaneTables();

// The type this lane carries a value of `type` as (ADR-0184). A TPU has no f64 execution unit and no FP8 type that
// reproduces types/float8.h, so the lane's lowering carries those instead of declining them
// (registerEngineTypeLegalizations, kEngineStableHlo): DOUBLE as its 64-bit IEEE pattern, a UINT64 word
// (TypeLegalization::FP64_SOFT_EXACT -- every operation on it is the one central soft binary64 algorithm,
// kernelspec/SoftFloat64.h, over stablehlo integer ops, so a DOUBLE is never narrowed and the host's 8 bytes cross the
// program boundary unchanged), FLOAT8 / FLOAT8_E5M2 as their UINT8 code (TypeLegalization::FP8_WIDEN_NARROW --
// converted by the central FP8 compositions). Every other type is its own carrier. The lane's value bookkeeping stays
// in the LOGICAL type; only the spelling and the PJRT buffer element type are the carrier's.
SD_LIB_EXPORT DataType stableHloCarrierType(DataType type);

// StableHLO's element type for `type` (its carrier's, stableHloCarrierType), or empty when it has none.
SD_LIB_EXPORT std::string stableHloElementType(DataType type);

// The one StableHLO tensor type spelling, "tensor<d0xd1x...xelem>" (rank 0: "tensor<elem>"), shared by
// the emitter and the graph lowering. Empty when `type` has no StableHLO element type.
SD_LIB_EXPORT std::string stableHloTensorType(const std::vector<LongType>& shape, DataType type);

/**
 * StableHLO primitive statements for the central RowDispatch programs.
 * The registered ExprOp/TensorOp tables and generic tensor IO are shared by
 * typed admission and production emission. No ND4J operation names, equations,
 * family selection or native-slot delegation are defined here.
 */
class SD_LIB_EXPORT StableHloKernelExprEmitter {
 public:
  // Production consumes the same typed dispatch and tables as admission. Each
  // member emits its central program; SSA tensors connect the members and all
  // outputs retain their own shape/storage type. No backend family selection.
  static std::string emitDispatches(const std::vector<kernelspec::RowDispatch>& members,
                                    const std::vector<LongType>& outputs,
                                    std::unordered_map<LongType, std::string>& values,
                                    int& nextValueId, std::ostringstream& body);

 private:
  StableHloKernelExprEmitter() = delete;
};

}  // namespace graph
}  // namespace sd

#endif  // SD_TPU
#endif  // LIBND4J_TPU_STABLEHLOKERNELEXPREMITTER_H
