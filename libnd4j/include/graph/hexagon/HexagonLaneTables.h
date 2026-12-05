/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The Hexagon lane's KernelLane tables, available to every build that holds
// the CPU-MLIR lane metadata -- the device (HexagonGraphBackend) and a host
// exporting Hexagon AOT artifacts admit on the same tables.

#ifndef LIBND4J_HEXAGON_LANE_TABLES_H
#define LIBND4J_HEXAGON_LANE_TABLES_H

#include <string>

namespace sd {
namespace graph {

// Registers the CPU-MLIR lane's tables again under kernelspec::kEngineHexagon:
// the same accessor and admission, not a copy (Hexagon lowers that module for
// HVX). Idempotent. Empty, or why there are none.
std::string ensureHexagonLaneTables();

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_HEXAGON_LANE_TABLES_H
