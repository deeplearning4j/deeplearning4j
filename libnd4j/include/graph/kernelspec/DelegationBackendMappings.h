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

#ifndef LIBND4J_KERNELSPEC_DELEGATIONBACKENDMAPPINGS_H
#define LIBND4J_KERNELSPEC_DELEGATIONBACKENDMAPPINGS_H

#include <execution/Engine.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelLaneTables.h>

#include <vector>

// ADR-0159 B7: a graph-partition lane (OneDnnGraphKernelExprLane,
// OpenVinoKernelExprLane, NnapiKernelExprLane, AclKernelExprLane) must read
// the ProgramApiMapping rows its OWN engine's eager delegation backend
// (registerDelegationBackend / registerDelegationBackendProvider,
// DelegationBackend.h) already registered, rather than re-enumerating a
// second, hand-maintained copy of the same rows inline in the lane's own
// translation unit. Only oneDNN (samediff::Engine::ENGINE_ONEDNN) and ACL
// (samediff::Engine::ENGINE_ARM) currently register an eager B2 table this
// way; OpenVINO and NNAPI have no eager single-op delegation backend at all,
// so their lanes have nothing to resolve this accessor against -- do not
// invent one just to call this function, and do not treat an empty result as
// an error.
namespace sd {
namespace kernelspec {

// Every ProgramApiMapping row registered for `engine` across every
// registerDelegationBackend call that named it, in registration order.
// Forces any still-pending registerDelegationBackendProvider for `engine` to
// run first (the same "first helper lookup" resolution registration already
// relies on), so this never races the backend's own lazy registration -- a
// lane may call it from its own function-local KernelLane initializer with
// no ordering precondition on its caller.
//
// A row this function returns that a graph-partition lane cannot lower into
// a compiled op (or, the other direction, a row only the lane's compiled
// form can express) is distinguished with kGraphPartitionRowDivergesBit on
// that ProgramApiMapping's own `capabilities` mask -- see below -- never by
// the lane keeping a second, private table alongside this one.
std::vector<ProgramApiMapping> delegationBackendMappings(samediff::Engine engine);

// DeviceCapabilityMask (DeviceProfile.h) is a uint32_t; DeviceProfile::lacks
// only ever tests bits [0, kDeviceCapabilityCount) (real hardware
// capabilities), so a lane-local bit above that range is admission-neutral:
// it rides on the same mask field without ever being misread as a missing
// hardware capability. Set on a row (by the eager table that built it, or by
// a lane's own per-row translation function) when that row's graph-partition
// behavior genuinely diverges from its eager behavior -- e.g. a window
// region whose compiled graph op has no dilation attribute and so needs
// rank/dilation pinned narrower than the primitive API requires. A lane
// reads this bit to decide whether to include a row verbatim, translate it,
// or skip it; it must never become the seed of a second private table.
inline constexpr DeviceCapabilityMask kGraphPartitionRowDivergesBit =
    DeviceCapabilityMask{1} << (kDeviceCapabilityCount + 1);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DELEGATIONBACKENDMAPPINGS_H
