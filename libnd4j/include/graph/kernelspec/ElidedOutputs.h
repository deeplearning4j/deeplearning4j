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

// ADR-0141 elided optional outputs: the ONE rule every boundary, lane, publish,
// eager and slot-executor path reads.
//
// The plan's optional-output mask (SlotWiring::optionalOutputMask, mirrored in
// SlotDescriptor::optionalOutputs) marks an output DynamicShapePlanCompiler.java's
// liveness pass found declared but not demanded: no slot consumes it and the
// caller did not request it. The mask alone is not "elided": masks and KV-cache
// placeholders are runtime values, and the aux outputs stay live when one is
// present. An output is ELIDED when the mask marks it AND the slot's operand
// shapes justify omitting it now (attentionAuxOutputsElided). That conjunction,
// planOutputElided, is the authority; every reader below derives from it.
//
// Identity: the mask is a function of the requested output set, and every plan
// tier is keyed by that set (the Java plan cache and disk model identity) or is
// per plan (NativePlanCache's outputSetHash, per-segment-instance artifacts);
// attentionAuxOutputsElided reads only element counts and ranks, and input
// shapes key every compiled variant. A call that requests the output, or whose
// masks turn non-empty, therefore reaches a different plan or variant.
//
// The runtime witness is the array an elided output is bound to: the slot
// executor's payload-less placeholder (makeOptionalOutputPlaceholder). Wherever
// both are available they must agree; a disagreement throws naming both.

#ifndef LIBND4J_KERNELSPEC_ELIDED_OUTPUTS_H
#define LIBND4J_KERNELSPEC_ELIDED_OUTPUTS_H

#include <array/NDArray.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sd {
namespace graph {
struct NativeSlot;
}
namespace kernelspec {

// The authority: output `output` is elided -- `optionalOutputMask` (null: no
// output is optional) marks it and attentionAuxOutputsElided(row, inputLengths,
// inputRanks) holds. Reads the row's static binding, the mask and each input's
// element count (0 when empty or unbound) and rank -- never a value.
bool planOutputElided(const uint8_t* optionalOutputMask, int numOutputs, int output, const KernelSpec* row,
                      const std::vector<LongType>& inputLengths, const std::vector<int>& inputRanks);

// The authority over a slot descriptor: its optionalOutputs, its row and its
// operands' shapes (attentionAuxOutputsElided(slot)). What every lane's
// emission reads: an elided output is one the program never writes.
bool slotOutputElided(const SlotDescriptor& slot, size_t output);

// The authority over a live plan slot: its wiring's mask, its row and the
// element counts and ranks of its bound input arrays, resolved through its
// wiring from externalInputs / outputSlots exactly as the slot executor reads
// them. When the output's own framework array is bound, its form must agree
// (requireElidedOutputAgreement, naming `site`). What every compiled backend's
// boundary reads.
bool liveSlotOutputElided(const graph::NativeSlot& slot, int output, NDArray** externalInputs, int numExternalInputs,
                          NDArray** outputSlots, int totalOutputSlots, const char* site);

// The one constructor of the elided form: a new array over `logicalShape` (its
// extents, order and dtype kept visible to the op) flagged ARRAY_EMPTY and
// ARRAY_ELIDED_OUTPUT, with no data buffer. Every site that binds an elided
// output -- the slot executor and the first-execution shape prepass -- binds
// one of these.
NDArray* makeElidedOutputPlaceholder(const LongType* logicalShape);

// The runtime witness: `array` carries ARRAY_ELIDED_OUTPUT, i.e. it was made by
// makeElidedOutputPlaceholder. A genuinely empty output -- a zero extent, or a
// shape function's ARRAY_EMPTY over positive extents -- carries no such flag and
// is not one; neither is a null array. A flagged array that holds storage or is
// not ARRAY_EMPTY throws: something materialized into the elided form.
// Non-const NDArray*: NDArray::shapeInfo/dataBuffer are not const members.
bool elidedOutputPlaceholder(NDArray* array);

// Throws, naming `site`, `output` and both facts, unless `elided` (the
// authority) equals elidedOutputPlaceholder(array) (the witness). A null array
// (not bound yet) asserts nothing. Callers ask it only for an output the mask
// marks: an unmarked output is never elided.
void requireElidedOutputAgreement(bool elided, NDArray* array, const char* site, int output);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ELIDED_OUTPUTS_H
