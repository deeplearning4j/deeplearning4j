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
 *  SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Post-gap output re-validation for a Triton segment (POST_GAP_RESHAPE), shared by every Triton device launcher
// (TritonGraphBackend_execute.cu on CUDA, graph/levelzero/TritonGraphBackend_levelzero.cpp on Level Zero).
//
// After a native gap executes view-producing ops (reshape_no_copy, permute, ...), the outputs of the next compiled
// sub-kernel may have been pre-allocated with the un-reshaped shape, because the gap had not run when they were
// allocated. Each output of a sub-kernel slot that reads a gap output is re-inferred from its now-current inputs; a
// mismatch is fixed by a view of the same buffer when the element count is unchanged (its device address stays
// valid), otherwise by a fresh array.
//

#ifndef LIBND4J_TRITON_GAP_OUTPUTS_H
#define LIBND4J_TRITON_GAP_OUTPUTS_H

#include <config.h>

#if HAVE_TRITON

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>

#include <functional>
#include <string>

namespace sd {
namespace graph {

// Re-validates the outputs of slots [kernelFirst, kernelLast] that read an output of the gap [gapFirst,
// kernelFirst - 1]. A slot whose output shape depends on input values and has a gap-produced value input it will read
// first calls `drainGapProducer(slot, input)` once per call: the launcher makes the gap's device work visible to the
// host there (empty on success, otherwise why not). Replaced arrays are written to `outputSlots` and, when non-null,
// `slotArrayCache`. A shape function that throws leaves that slot's outputs as they were. Returns false, with
// `failure` set to the drain's reason, only when the drain fails.
bool tritonRevalidateOutputsAfterGap(NativeSlot* slots, int gapFirst, int kernelFirst, int kernelLast,
                                     NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                     int totalOutputSlots, NDArray** slotArrayCache,
                                     const std::function<std::string(int slotIndex, int inputIndex)>& drainGapProducer,
                                     std::string& failure);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_GAP_OUTPUTS_H
