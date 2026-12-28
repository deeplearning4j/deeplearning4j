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

// The live-slot side of the row dispatcher (RowDispatch.h section 1): the
// describers that read a plan's NativeSlot and its arrays into a
// SlotDescriptor, and the shared-signature dispatchSlot over them. Emission
// reads only the SlotDescriptor / RowDispatch values (RowDispatch.h), so the
// plan and array headers stay out of every emitter's closure.

#ifndef LIBND4J_KERNELSPEC_ROW_DISPATCH_SLOT_H
#define LIBND4J_KERNELSPEC_ROW_DISPATCH_SLOT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/RowDispatch.h>

namespace sd {
namespace kernelspec {

// The shared slot signature every contract describer already takes. Reads
// slots[slotIdx], the recorded output shapes of the slots feeding it, and
// the external inputs (live arrays, or the request's owned shape records).
// This and describeBoundSlot are the only places a live slot is read.
// `device` is the profile of the device the plan layer chose for the slot.
SlotDescriptor describeSlot(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx,
                            int totalSlots, NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                            int numExternalInputs, const LongType* const* externalInputShapeInfos = nullptr,
                            int numExternalInputShapeInfos = 0);

// Zero-allocation fast-path key builder for persistent admission/dispatch cache
// lookups when a slot has zero-offset operands, no keyed/dynamic/value-dependent
// inputs, and no TAD same-input views. Produces the exact byte-for-byte key of
// buildLaneSlotDescKey(describeSlot(...)) without copying DeviceProfile,
// GraphCompilationPolicy strings, or per-operand shape/stride vectors. Returns
// false to fall back to the full describeSlot() path for any complex or unshaped slot.
bool buildSlotDescKeyFast(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx,
                          int totalSlots, const LongType* const* externalInputShapeInfos,
                          int numExternalInputShapeInfos, bool runtimeCompilationAllowed,
                          const std::string& runtimeArtifactDirectory,
                          const std::string& artifactOutputDirectory, std::string& keyOut,
                          NDArray* const* liveOutputSlots = nullptr, int numLiveOutputSlots = 0,
                          const LongType* externalInputOffsets = nullptr);

// An eager slot with its operands already bound (VulkanEagerExecutor,
// TpuEagerExecutor, record-time admission): inputs[i] is tensor input i,
// outputs[k] output k. A null array is described as an unresolved operand.
SlotDescriptor describeBoundSlot(const DeviceProfile& device, const graph::NativeSlot& slot, NDArray* const* inputs,
                                 int numInputs, NDArray* const* outputs, int numOutputs);

// dispatchSlot(describeSlot(...)): the shared slot signature form.
RowDispatch dispatchSlot(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx, int totalSlots,
                         NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                         int numExternalInputs, const LongType* const* externalInputShapeInfos = nullptr,
                         int numExternalInputShapeInfos = 0);

// ADR-0194, segment-key identity == binding identity: slots[slotIdx]'s live IArgs
// through the ONE runtime-IArg projection (compilationIArgs, RowDispatch.h). The
// rule is compilationIArgRule of the slot's own dispatch (dispatchSlot above),
// derived once and held on the slot (graph::SlotPhase::compilationIArgRule) until
// the slot's description is invalidated (SlotPhase::unseal / reset); applying the
// held rule is compilationIArgs by construction. A slot the description rejects
// (no kernelspec dispatch) has no runtime-value IArg: the identity. Every plan and
// artifact key identifies a slot's IArgs through this, never the raw values.
std::vector<LongType> slotCompilationIArgs(graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                           NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                           int numExternalInputs);
// The same held rule over the slot's tArgs (CompilationIArgRule::applyTArgs):
// a BOUND_WORDS bound enters every plan and artifact key as its ordinal only.
std::vector<double> slotCompilationTArgs(graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                         NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                         int numExternalInputs);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROW_DISPATCH_SLOT_H
