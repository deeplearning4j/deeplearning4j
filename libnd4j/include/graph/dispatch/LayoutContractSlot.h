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

// The live side of LayoutContract.h: storage geometry of bound arrays and the
// host evaluation of a contract's runtime guards over a plan slot. The
// contract itself is a value.

#ifndef LIBND4J_KERNELSPEC_LAYOUTCONTRACTSLOT_H
#define LIBND4J_KERNELSPEC_LAYOUTCONTRACTSLOT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/HostGuardVerdict.h>
#include <graph/kernelspec/LayoutContract.h>

#include <string>

namespace sd {
namespace kernelspec {

// Storage geometry, not an op equation: proves disjoint addressed elements,
// including separated ranges and interleaved same-dtype views of one buffer.
// special selects existing device pointers without allocation/synchronization.
bool layoutStorageDisjoint(NDArray* input, NDArray* output, bool special = false);
// Fully writing a logical view is not fully writing its DataBuffer. A device
// output must preserve backing bytes unless this geometry proves full coverage.
bool layoutCoversDataBuffer(NDArray* array);

// Host-side evaluation of contract.runtimeGuards (ADR-0145), reached through
// kernelspec::checkSlotRuntimeGuardsOnHost (IndexMovementSlot.h). A bound is
// read only when its host copy is current (NDArray::isActualOnHostSide()), with
// no coherence call and no sync, so the check is safe inside or outside capture;
// a device-resident bound is not read and makes the verdict DEVICE_RESIDENT
// (HostGuardVerdict.h). A bound produced on-device by an upstream op is never
// evaluated here: its stale pre-dispatch value is declined at admission, see
// ADR-0145's per-lane surfacing points. Each guard's dataInput names a
// contract.dataSrcs entry, the slot's own input ordinal; `slot` (the live plan
// slot the contract describes) gives that input's plan source (< 0: external
// input -(src + 1); else an output slot). HOLDS when every host-actual bound
// passes; VIOLATED with the first failing guard's exact native message (lower
// before upper, matching matrix_band_part.cpp's own REQUIRE_TRUE order) -- the
// caller must raise it and never invoke the compiled kernel, so a rejected call
// never writes its output.
HostGuardVerdict checkLayoutRuntimeGuardsOnHost(const LayoutContract& contract, const graph::NativeSlot& slot,
                                                NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                                int numExternalInputs);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LAYOUTCONTRACTSLOT_H
