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

// The live-plan side of ArithmeticSequenceContract.h: the source check that
// reads a plan's NativeSlot wiring. The contract itself is a value.

#ifndef LIBND4J_KERNELSPEC_ARITHMETICSEQUENCECONTRACTSLOT_H
#define LIBND4J_KERNELSPEC_ARITHMETICSEQUENCECONTRACTSLOT_H

#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/ArithmeticSequenceContract.h>

#include <string>

namespace sd {
namespace kernelspec {

// Whether inputIdx's wiring source is one every execution of the compiled
// plan shares -- a graph constant, a frozen-constant slot's output, or an
// external shape-control input (addTraits()'s setShapeValueInputs) -- without
// needing a bound array. ConstantSourceInput.h's constantSourceHostInput
// applies exactly this check, once an array is in hand, before reading it; factored
// out here so every CONSTANT_GENERATION *RowAdmissionReason (asked before any
// array exists) reaches the identical verdict build will reach for the same
// input -- the same split ReduceContract.cpp's reduceAxesAdmissionReason
// already uses for a reduction's axes input.
std::string constantSourceAdmissionReason(const graph::NativeSlot* slots, int slotIdx, int inputIdx);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ARITHMETICSEQUENCECONTRACTSLOT_H
