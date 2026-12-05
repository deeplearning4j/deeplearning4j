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

// The live-plan side of AttentionContract.h: shape lookups over a plan's
// NativeSlots and arrays. The contract itself is a value.

#ifndef LIBND4J_KERNELSPEC_ATTENTIONCONTRACTSLOT_H
#define LIBND4J_KERNELSPEC_ATTENTIONCONTRACTSLOT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/AttentionContract.h>

namespace sd {
namespace kernelspec {

// Host shape info of plan source srcIdx (< 0: external input -(srcIdx + 1)) at
// compile time: the live array when its shape info is valid, else the
// producer's cached output shape; nullptr when neither is known.
const LongType* planSourceShapeInfo(const graph::NativeSlot* slots, int totalSlots, int srcIdx,
                                    NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                    int numExternalInputs);

// ADR-0141 case-4: admission-safe variant for callers that only have
// GraphBackendRequest's owned shape-info records, not live NDArray pointers
// (admission can run between executes -- buildSegments() at plan
// construction, setShapesFrozen(true) on a brand-new plan, the frozen
// multi-plan-switch resegment -- where no live array table exists yet).
//
// srcIdx < 0 (external input -(srcIdx + 1)): returns
// externalInputShapeInfos[extIdx], or nullptr if extIdx is out of range or
// the record there is empty (nothing recorded for that index yet).
//
// srcIdx >= 0 (internal, slot-to-slot): resolved ONLY from
// slots[s].shapeCache.cachedOutputShapes, never from a live outputSlots_
// array -- those entries are plan-owned and may be released or recycled
// between executes, unlike the shape cache, which survives warmup.
const LongType* planSourceShapeInfo(const graph::NativeSlot* slots, int totalSlots, int srcIdx,
                                    const LongType* const* externalInputShapeInfos,
                                    int numExternalInputShapeInfos);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ATTENTIONCONTRACTSLOT_H
