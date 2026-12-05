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

#ifndef LIBND4J_KERNELSPEC_LANEKIND_H
#define LIBND4J_KERNELSPEC_LANEKIND_H

#include <cstdint>
#include <string>

// What a registered lane IS (ADR-0141 §4, ADR-0184).
//
// Every lane runs the same central semantic programs (KernelSpec rows, the
// dispatcher's RowDispatch). A lane differs in what it does with a program:
//
//  - LOWERING: the lane compiles the program itself. It walks the central
//    templates (MAP / REDUCE / CONTRACT / ...) through its token tables and
//    emits target IR or source (Triton TTIR, Vulkan SPIR-V, CPU-MLIR,
//    StableHLO, MLX graphs, Hexagon, NVRTC/PTX text), and it implements every
//    TensorOp and ExprOp: its tables are sealed against the whole primitive
//    vocabulary. A lowering lane never calls a vendor ABI for a whole region;
//    a ProgramApiMapping with route DELEGATE is a registration error on it
//    (KernelLane rejects it). Backend detail lives in the lowering: vendor
//    fusion (a oneDNN post-op chain, a cuDNN fused graph) is a lowering rule
//    over consecutive ops the vendor lists, and vendor dispatch variants,
//    devices, placement and streams are the lowering's too. A lowering adds
//    no op semantics.
//
//  - DELEGATION: the lane IS the list of ops the vendor implements, plus the
//    central translation of an op call onto them (oneDNN Graph, OpenVINO,
//    ACL, NNAPI; the eager vendor helper families are backends of the same
//    kind). The core translates operands, attributes, layouts and dtypes
//    centrally (dispatchProgramMetadata / resolveProgramMapping); the lane
//    maps the resolved call onto the vendor op (emitMappedCall). A delegation
//    lane runs no native region, carries no native callback and states no
//    vendor-local composition of its own. An op the vendor does not implement
//    is not on its list: the dispatcher runs it on another lane or as the
//    native op, outside the delegation lane. Its tables are not sealed against
//    the primitive vocabulary as a complete lowering lane, but are sealed as a
//    vendor op list (ExprLaneTable / TensorLaneTable::delegatingVendorOps):
//    every token is still assigned, reject(op, reason) states what the vendor
//    lacks, map() / emit() name the vendor op a token translates to, and any
//    central ExprOp composition or central structural TensorOp expansion over
//    those vendor ops is reported distinctly as DELEGATION_COMPOSED.
//    formatDelegationVendorOpListReport (DelegationVendorOpList.h) prints the
//    list, and KernelLane refuses the seal mode on a lane of any other kind.
//
// UNDECLARED is the value of a registration that has not stated its kind yet.
// It is never a third behavior: the census reports it as a lane-kind failure
// (COVERAGE_LANE_KIND <engine> UNDECLARED, laneKindAuditFailures).
//
// Native supply (a lane running a slot's own native op inside its segment,
// LaneTableTraits::nativeRegions) is not admission: a supplied token is one
// the lane does not implement, and the census reports supply apart from
// translation and delegation, never as a token the lane executes.
namespace sd {
namespace kernelspec {

enum class LaneKind : uint8_t { UNDECLARED = 0, LOWERING = 1, DELEGATION = 2 };

const char* laneKindName(LaneKind kind);

// The kind each engine (KernelExprEmitter.h kEngineXxx) is expected to
// register with. This is the audit reference the census compares a lane's
// registered LaneTableTraits::kind against; the registration itself remains
// the declaration. UNDECLARED for an engine this table does not know.
LaneKind expectedEngineLaneKind(const std::string& engine);

// Empty when a lane of `kind` may register a ProgramApiMapping whose route
// delegates (`delegates` = ProgramRoute::DELEGATE) or translates; otherwise
// the rejection. A LOWERING lane never delegates a region to a vendor ABI.
std::string laneRouteRejection(LaneKind kind, bool delegates);

// Empty when the registered kind of `engine` agrees with its expected kind;
// otherwise the audit failure (UNDECLARED, or a kind mismatch).
std::string laneKindAuditFailure(const std::string& engine, LaneKind registered);

// Where a lane's kernels read and write the plan's arrays (ADR-0145 guard,
// execution/KernelStatusRecord.h):
//  - HOST: the lane binds host memory (a CPU lane, a vendor library or a
//    unified-memory accelerator the backend feeds host buffers). Every index
//    or position it reads is host-actual when it runs, so the plan's one host
//    guard chokepoint (checkSlotRuntimeGuardsOnHost) refuses an out-of-range
//    one before the segment runs, on every execution; its kernels carry no
//    status record.
//  - DEVICE: the lane binds device memory a device op may have written since
//    the host last saw it. No host guard reads such a value without a wait, so
//    a producer refusing an out-of-range request claims the device's kernel
//    status record from its kernel (RowDispatch::kernelStatus; the lane
//    implements LaneKernelStatus).
// UNDECLARED: an engine this table does not know. The catalog gate reports it
// (KERNEL_STATUS_GAP), never a third behavior.
enum class LaneMemoryDomain : uint8_t { UNDECLARED = 0, HOST = 1, DEVICE = 2 };

const char* laneMemoryDomainName(LaneMemoryDomain domain);

// The memory domain each engine (KernelExprEmitter.h kEngineXxx) binds. A
// DEVICE engine compiled for the host CPU (Triton's CPU target) binds host
// memory: dispatchRecordsKernelStatus (RowDispatch.h) reads that from the
// admitting device's DeviceProfile::hostMemory.
LaneMemoryDomain engineMemoryDomain(const std::string& engine);

// Empty when `engine` may register a lane whose LaneKernelStatus is
// `recordsKernelStatus`; otherwise the gap: a DEVICE engine whose lane cannot
// claim the record, or an engine with no declared memory domain.
std::string laneKernelStatusAuditFailure(const std::string& engine, bool recordsKernelStatus);

// How a lane realizes one admitted (row, dtype) cell, reported per lane by the
// census (COVERAGE_LANE_ROUTES). DELEGATED: a resolved DELEGATE mapping;
// MAPPED_TRANSLATE: a resolved TRANSLATE mapping; TRANSLATED: primitive-level
// translation of the central program through the lane's token tables;
// NATIVE_SUPPLY: the lane's native-region mechanism runs the native op.
enum class LaneRouteClass : uint8_t {
  NONE = 0,
  TRANSLATED = 1,
  MAPPED_TRANSLATE = 2,
  DELEGATED = 3,
  NATIVE_SUPPLY = 4,
};

const char* laneRouteClassName(LaneRouteClass route);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LANEKIND_H
