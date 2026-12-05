/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

// ADR-0202 / ADR-0167: single emitter for a coverage cell's census identity and
// in-lane routing policy receipt ("<rule>" or "DEFAULT"). This header is internal:
// only KernelLaneCoverage.cpp (the definition and JSON export) and
// NativeOps_dsp_shared.cpp (coverageCensusJson) include it, so a change here
// recompiles two translation units, not every KernelLaneCoverage.h includer.

#ifndef LIBND4J_KERNELSPEC_COVERAGE_CELL_ROUTE_POLICY_H
#define LIBND4J_KERNELSPEC_COVERAGE_CELL_ROUTE_POLICY_H

#include <array/DataType.h>
#include <string>

namespace sd {
namespace kernelspec {

// Strip an optional "@<selector>" suffix (ADR-0194 alternative extent cell token)
// to obtain the base KernelSpec row name.
std::string coverageRowBaseName(const std::string& rowToken);

// Primary census identity ("declarable/<primary>" or "legacy/<FAMILY>/<opNum>") of
// the registered KernelSpec row named by `rowToken` (ignoring any "@<selector>"
// suffix), or "" when the row has no registered declarable or legacy identity.
std::string coverageRowPrimaryIdentity(const std::string& rowToken);

// ADR-0167 in-lane routing policy receipt ("<rule>" or "DEFAULT") for a coverage
// cell, checking `identityKey` first (when non-empty) and then `rowName` -- the
// same identity-then-row order resolveInLaneRouteDecision applies at runtime.
// `routeDtype` is the base cell's short dtype name ("F32", never a keyed "F32>I64"
// token).
std::string resolveCoverageCellRoutePolicy(const std::string& identityKey,
                                           const std::string& rowName,
                                           const std::string& routeDtype,
                                           const std::string& engine);

// Convenience overload for KernelLaneCoverageCell fields: strips any "@<selector>"
// suffix from `rowToken` and normalizes keyed dtype tokens to the base cell's short
// dtype name before delegating to the canonical resolver above.
std::string resolveCoverageCellRoutePolicy(const std::string& identityKey,
                                           const std::string& rowToken,
                                           DataType baseDtype,
                                           DataType targetDtype,
                                           const std::string& keyToken,
                                           const std::string& engine);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_COVERAGE_CELL_ROUTE_POLICY_H
