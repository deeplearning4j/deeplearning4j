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

// The live-plan side of AttentionContract (graph/dispatch/AttentionContractSlot.h):
// shape lookups over a plan's NativeSlots and arrays. These read plan state, so
// they are runtime bindings, not part of the emitter (ADR-0192).

#include <graph/dispatch/AttentionContractSlot.h>

namespace sd {
namespace kernelspec {

const LongType* planSourceShapeInfo(const graph::NativeSlot* slots, int totalSlots, int srcIdx,
                                    NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                    int numExternalInputs) {
  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    NDArray* arr = extIdx < numExternalInputs && externalInputs ? externalInputs[extIdx] : nullptr;
    return arr && arr->hasValidShapeInfo() ? arr->shapeInfo() : nullptr;
  }
  NDArray* arr = srcIdx < totalOutputSlots && outputSlots ? outputSlots[srcIdx] : nullptr;
  if (arr && arr->hasValidShapeInfo()) return arr->shapeInfo();
  // O(1) direct hint: single-output slots commonly map outputSlotIndices[0] == s.
  if (srcIdx < totalSlots && slots != nullptr) {
    const auto& cached = slots[srcIdx].shapeCache.cachedOutputShapes;
    for (int o = 0; o < slots[srcIdx].wiring.numOutputs && o < static_cast<int>(cached.size()); o++) {
      if (slots[srcIdx].wiring.outputSlotIndices[o] == srcIdx && cached[o]) return cached[o];
    }
  }
  for (int s = 0; s < totalSlots; s++) {
    if (s == srcIdx) continue;
    const auto& cached = slots[s].shapeCache.cachedOutputShapes;
    for (int o = 0; o < slots[s].wiring.numOutputs && o < static_cast<int>(cached.size()); o++) {
      if (slots[s].wiring.outputSlotIndices[o] == srcIdx && cached[o]) return cached[o];
    }
  }
  return nullptr;
}

// ADR-0141 case-4: admission-safe variant (see the declaration's doc in
// AttentionContractSlot.h). No outputSlots fallback -- internal producers resolve
// only through the shape cache, which is safe between executes.
const LongType* planSourceShapeInfo(const graph::NativeSlot* slots, int totalSlots, int srcIdx,
                                    const LongType* const* externalInputShapeInfos,
                                    int numExternalInputShapeInfos) {
  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    if (extIdx < 0 || extIdx >= numExternalInputShapeInfos || externalInputShapeInfos == nullptr) return nullptr;
    return externalInputShapeInfos[extIdx];
  }
  // O(1) direct hint before linear scan.
  if (srcIdx < totalSlots && slots != nullptr) {
    const auto& cached = slots[srcIdx].shapeCache.cachedOutputShapes;
    for (int o = 0; o < slots[srcIdx].wiring.numOutputs && o < static_cast<int>(cached.size()); o++) {
      if (slots[srcIdx].wiring.outputSlotIndices[o] == srcIdx && cached[o]) return cached[o];
    }
  }
  for (int s = 0; s < totalSlots; s++) {
    if (s == srcIdx) continue;
    const auto& cached = slots[s].shapeCache.cachedOutputShapes;
    for (int o = 0; o < slots[s].wiring.numOutputs && o < static_cast<int>(cached.size()); o++) {
      if (slots[s].wiring.outputSlotIndices[o] == srcIdx && cached[o]) return cached[o];
    }
  }
  return nullptr;
}

}  // namespace kernelspec
}  // namespace sd
