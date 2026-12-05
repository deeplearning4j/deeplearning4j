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

// The live-plan side of CoordinateCompactionContract.h. The contract itself
// is a value.

#ifndef LIBND4J_KERNELSPEC_COORDINATECOMPACTIONCONTRACTSLOT_H
#define LIBND4J_KERNELSPEC_COORDINATECOMPACTIONCONTRACTSLOT_H

#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/CoordinateCompactionContract.h>

#include <vector>

namespace sd {
namespace kernelspec {

// A live plan slot whose operand extents the caller resolved (the runtime
// data-dependent extent path, DynamicOutputExtents.cpp).
CoordinateCompactionContract describeCompactionContract(
    const graph::NativeSlot& slot, const std::vector<CompactionOperand>& inputs,
    const std::vector<CompactionOperand>& outputs);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_COORDINATECOMPACTIONCONTRACTSLOT_H
