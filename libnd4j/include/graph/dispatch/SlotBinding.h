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

// A descriptor bound to native objects: what a shape function, a helper probe or the reference harness hands
// native code for a SlotDescriptor. Runtime binding (ADR-0192), defined in dispatch/impl/RowDispatchDescribe.cpp.

#ifndef LIBND4J_DISPATCH_SLOTBINDING_H
#define LIBND4J_DISPATCH_SLOTBINDING_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/kernelspec/SlotDescriptor.h>

namespace sd {
namespace kernelspec {

// Binds `slot`'s arguments (iArgs, tArgs, bArgs, dArgs, sArgs) to `ctx` the way a plan slot's are bound
// (setSlotArguments), including the reduction-axis mirror a legacy reduce/broadcast op reads from block.getAxis().
void bindSlotArguments(graph::Context& ctx, const SlotDescriptor& slot);

// The array a description hands a shape function or value-reading describer for an operand whose values it holds
// (SlotOperand::valuesKnown). The array has `operand`'s shape and order at `storage`, and its logical C-order values
// are written on the host through the tick system (preparePrimaryUse/registerPrimaryUse). Nothing is copied to a
// device here: a consumer that reads the device side gets it through its own prepareSpecialUse, on its own stream.
// Owned by the caller. THROWs when the values are not described.
NDArray* describedValueArray(const SlotOperand& operand, DataType storage);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_SLOTBINDING_H
