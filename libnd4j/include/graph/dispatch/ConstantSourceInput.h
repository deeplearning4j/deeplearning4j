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

#ifndef LIBND4J_KERNELSPEC_CONSTANTSOURCEINPUT_H
#define LIBND4J_KERNELSPEC_CONSTANTSOURCEINPUT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <system/common.h>

#include <string>

// Reading the values of a CONSTANT-SOURCE input: an operand whose value
// parameterizes a program (reverse's axes, pad's fill value, clip_by_value's
// tensor bounds, range/lin_space/onehot/eye/broadcast_dynamic_shape/
// sequence_mask operands) whether or not it shapes the output. Its source decides whether a describer may read it:
// constantSourceAdmissionReason (ArithmeticSequenceContract.h) admits a graph
// constant, a frozen-constant slot's output, an external shape-control input,
// and every eager operand (bindEagerWiring wires each as SOURCE_CONSTANT).
// Those are exactly the inputs describeSlot keys by value into the slot
// descriptor (RowDispatchDescribe.cpp: readHostValues on a constantSource
// input), so a value read here and baked into a contract is part of every
// compiled artifact's identity. Any other source stays a runtime DATA operand.
namespace sd {
namespace kernelspec {

// The array behind input `inputIdx` of slots[slotIdx] when its source is
// constant (constantSourceAdmissionReason) and its values are readable on the
// host without a transfer: an empty array, or a non-string one of at most 2^16
// elements whose host copy is current (the conditions readHostValues applies
// when it keys the values, so nothing read here is left unkeyed). nullptr
// otherwise, with the decline in `*reason` when given -- the caller keeps the
// operand as runtime DATA, or (a contract that needs the value) declines.
// Never syncs and never allocates: host currency is asked of the buffer's
// counters and its raw primary pointer, never NDArray::buffer(), so every
// e<T>() read the caller then makes finds the host copy current. A constant
// whose newest copy is on the device is therefore declined, never transferred.
NDArray* constantSourceHostInput(const graph::NativeSlot* slots, int slotIdx, int inputIdx, NDArray** outputSlots,
                                 int totalOutputSlots, NDArray** externalInputs, int numExternalInputs,
                                 std::string* reason = nullptr);

// Whether `array`'s host copy exists and is current, asked of the buffer's
// counters and raw primary pointer, never NDArray::buffer(). The one test every
// describer applies before reading an operand's values through e<T>() (axes,
// scan axes, keyed values, constant sources), so no describe step allocates a
// host copy or reads the device back.
bool hostCurrentValues(NDArray* array);

// Element `index` of `array` as a double when the double holds it exactly: any
// floating type, BOOL, or an integer of magnitude below 2^53. False otherwise
// (the value would be rounded on the way into a baked double constant, where a
// runtime read in the array's own type keeps every bit).
bool constantSourceExactScalar(NDArray* array, LongType index, double& value);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONSTANTSOURCEINPUT_H
