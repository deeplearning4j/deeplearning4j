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

#ifndef LIBND4J_DISPATCH_INDEXMOVEMENTSLOT_H
#define LIBND4J_DISPATCH_INDEXMOVEMENTSLOT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/HostGuardVerdict.h>
#include <graph/kernelspec/IndexMovement.h>

#include <string>

// The INDEX family's slot bindings (ADR-0192): the per-slot IndexCheckGuard
// decode and its host-side checks over a call's live arrays. The row-level
// conventions they read stay value-only in graph/kernelspec/IndexMovement.h.
namespace sd {
namespace kernelspec {

// Decodes this slot's IndexCheckGuard from its KernelSpec row plus its own
// checkIndices bArg (GATHER direction: bArg(0), default true for gather, false
// for gather_nd; SCATTER: bArg(1), lock is bArg(0), default false when absent)
// and, for the single-axis GATHER row (plain `gather`), its axis: the axis
// tensor (axisOperand/axisSrc) when the slot wires one, as gather.cpp reads
// INPUT_VARIABLE(2) whenever block.width() > 2, otherwise its iArgs[0] -- the
// row leaves `axis` at its unused-sentinel default for that one case because
// the axis is not a row-level constant. Returns
// guardCase == NONE whenever there is nothing to guard: checkIndices was
// not requested, the row is not an INDIRECT member of this family, or it
// carries the zero-fill or TAD-IArgs contract instead. Classifies the
// ADR-0145 case of the index operand, and of the axis tensor when one is
// wired (the stricter case wins), from `slot.wiring.inputSourceTypes`, the
// same generic SOURCE_CONSTANT/SOURCE_VARIABLE/SOURCE_PLACEHOLDER/
// SOURCE_OP_OUTPUT mechanism kernelspec/impl/LayoutContract.cpp and
// ScanContract.cpp already use for the band-guard family.
IndexCheckGuard describeIndexCheckGuard(const graph::NativeSlot& slot);

// The ADR-0145 source case of slot input `operand`, from its plan source type:
// a constant is FROZEN_CONSTANT, a placeholder or variable EXTERNAL_INPUT, and
// anything an op of the plan produces DEVICE_PRODUCED. Every per-slot runtime
// guard (the index guard here, CachePositionSlot.h's cache-position guard)
// classifies its operands through it.
IndexCheckGuardCase planSourceCaseOf(const graph::NativeSlot& slot, int operand);

// Host-side evaluation of an already-decoded guard (ADR-0145 cases (i)/(ii)
// only -- callers must decline case (iii) instead of calling this). One rule
// for every value it reads (`indices`, the segment ids, the axis or
// numSegments tensor; HostGuardVerdict.h): a value whose host copy is current
// (NDArray::isActualOnHostSide()) is read on the host with no coherence call
// (no preparePrimaryUse, no sync); a device-resident one is never read here,
// the verdict is DEVICE_RESIDENT, and the consuming kernel validates it and
// records a refusal (execution/KernelStatusRecord.h). Counts how many elements
// of `indices` are out of range for `shapeRef`'s extent per guard.axis, using
// the predicate documented above. HOLDS when guardCase == NONE, `indices` is
// empty, or every index is in range; VIOLATED with native's exact REQUIRE_TRUE
// text, or the axis/tuple-depth precondition native fails first.
// `axisTensor` is the slot's axis tensor (guard.axisOperand) when the guard
// has one; its first element is the checked axis. A segment guard
// (guard.segment != NONE or guard.rowShapedSegments) evaluates the segment
// rules instead: `indices` are
// the ids, `shapeRef` the output, and `axisTensor` the numSegments tensor
// (guard.countOperand) when the guard has one.
HostGuardVerdict checkIndexMovementOnHost(const IndexCheckGuard& guard, NDArray* indices, NDArray* shapeRef,
                                          NDArray* axisTensor = nullptr);

// Convenience overload for a caller that only has the two generic
// plan-source arrays (no `indices`/`shapeRef` pointers in hand yet) --
// resolves guard.indexSrc/shapeRefSrc through them exactly as
// kernelspec::checkLayoutRuntimeGuardsOnHost (LayoutContract.h) resolves
// its own dataSrcs, then evaluates checkIndexMovementOnHost above. Every
// per-replay refresh site (CPU-MLIR's executeSegment, Triton/NVRTC/PTX's
// refreshArgTablesForReplay, Vulkan's refreshExternalInputBindings) already
// holds exactly these two arrays for every other operand, so this is the
// one call a lane's ADR-0145 case (ii) re-check needs.
HostGuardVerdict checkIndexMovementOnHost(const IndexCheckGuard& guard, NDArray** outputSlots, int totalOutputSlots,
                                          NDArray** externalInputs, int numExternalInputs);

// The one ADR-0145 host runtime-guard check of slots[slotIdx] over this call's
// plan-source arrays: its checkIndices index guard (or segment ids), its KV
// cache-position guard (CachePositionSlot.h), then its matrix_band_part
// tensor-bound guard. VIOLATED, with the op's text, at the first host-actual
// violation; otherwise DEVICE_RESIDENT when a value some guard needs is
// device-resident (the consuming kernel's device record holds it), else HOLDS.
// An eager caller passes its single-invocation plan
// (&slot, 0, 1, outputs, numOutputs, inputs, numInputs).
HostGuardVerdict checkSlotRuntimeGuardsOnHost(const graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                              NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                              int numExternalInputs);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_INDEXMOVEMENTSLOT_H
