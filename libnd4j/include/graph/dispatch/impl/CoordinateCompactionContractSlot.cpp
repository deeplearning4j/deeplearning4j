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

// The live-plan side of CoordinateCompactionContract
// (graph/dispatch/CoordinateCompactionContractSlot.h): the NativeSlot form of the
// one compaction describer. It reads plan state, so it is a runtime binding,
// not part of the emitter (ADR-0192).

#include <graph/dispatch/CoordinateCompactionContractSlot.h>
#include <graph/kernelspec/MetaOpTable.h>

#include <vector>

namespace sd {
namespace kernelspec {

CoordinateCompactionContract describeCompactionContract(
    const graph::NativeSlot& slot, const std::vector<CompactionOperand>& inputs,
    const std::vector<CompactionOperand>& outputs) {
  return describeCompactionContractFor(metaOpRow(slot), slot.args.iArgs, slot.args.numIArgs, inputs, outputs,
                                       slot.args.tArgs, slot.args.numTArgs);
}

}  // namespace kernelspec
}  // namespace sd
