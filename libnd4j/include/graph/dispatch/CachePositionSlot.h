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

#ifndef LIBND4J_DISPATCH_CACHEPOSITIONSLOT_H
#define LIBND4J_DISPATCH_CACHEPOSITIONSLOT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/HostGuardVerdict.h>
#include <graph/kernelspec/IndexMovement.h>

#include <cstdint>

// The ADR-0145 runtime guard of the KV in-place attention ops' cache position:
// onnx_multi_head_attention (input 6) and dot_product_attention_v2 (input 7)
// write their current K/V windows into caches at that position. A replay
// re-runs neither op body, so the plan holds a host-actual position to the
// writers' whole-window rule before every call; a device-resident position is
// the writers' device record (execution/KernelStatusRecord.h).
namespace sd {
namespace kernelspec {

enum class CachePositionOp : uint8_t {
  NONE = 0,
  ONNX_MULTI_HEAD_ATTENTION,
  DOT_PRODUCT_ATTENTION_V2,
};

// One slot's cache-position guard, decoded from its op and its wiring alone
// (no live array), so a plan lists the slot once at buildSegments() time.
// guardCase classifies the position operand (planSourceCaseOf); a plan lists
// FROZEN_CONSTANT and EXTERNAL_INPUT positions only: a DEVICE_PRODUCED one
// holds the previous call's value before dispatch, and the writers' device
// record reports it.
struct CachePositionGuard {
  CachePositionOp op = CachePositionOp::NONE;
  IndexCheckGuardCase guardCase = IndexCheckGuardCase::NONE;
  // dot_product_attention_v2's I_ARG(1) (helpers::KVQuantFormat), INT8 when absent.
  LongType kvQuantFormat = 0;
};

// NONE for every slot that is not one of the two ops or does not wire a
// cache position (block.width() <= the position input).
CachePositionGuard describeCachePositionGuard(const graph::NativeSlot& slot);

// Host evaluation over this call's plan-source arrays (the convention of
// IndexMovementSlot.h: >= 0 an output slot, < 0 external input -(src + 1)).
// Whether the call writes in place and the windows it writes come from the
// writers' own decode (helpers/kv_window.h), the decode the op bodies and the
// writers use, so the guard cannot drift from them. HOLDS when the slot
// carries no guard, the call does not write in place, or both windows admit
// the position; VIOLATED with the writer's refusal text (describeKernelStatus);
// DEVICE_RESIDENT when the position's host copy is not current (it is never
// read then: no coherence call, no sync).
HostGuardVerdict checkCachePositionOnHost(const graph::NativeSlot& slot, const CachePositionGuard& guard,
                                          NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                          int numExternalInputs);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_CACHEPOSITIONSLOT_H
