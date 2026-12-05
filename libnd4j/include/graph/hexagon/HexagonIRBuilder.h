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

#ifndef LIBND4J_HEXAGON_IR_BUILDER_H
#define LIBND4J_HEXAGON_IR_BUILDER_H

#include <system/common.h>

#ifdef HAVE_HEXAGON_MLIR

#include <array/NDArray.h>
#include <graph/kernelspec/DeviceProfile.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// Forward declarations — defined in NativeDynamicShapePlan.h
struct NativeSlot;

/**
 * Serializes the CPU-MLIR module to MLIR bytecode for HexagonRuntimeManager::compileKernel.
 * Hexagon defines no op and emits no kernel of its own: CpuIRBuilder::buildModule builds the
 * module from the central row dispatch of every slot on the Hexagon device profile, through the
 * CPU-MLIR lane's tables (CpuKernelExprLane), and re-checks the range's admission over the live
 * arrays. The kernel's arguments are the module's (graph/FusedKernelAbi.h). A build without the
 * CPU-MLIR builder (HAVE_MLIR=0) builds no module.
 *
 * Static utility class — all methods are stateless.
 */
class SD_LIB_EXPORT HexagonIRBuilder {
 public:
  // Non-instantiable static utility
  HexagonIRBuilder() = delete;

  /**
   * The CpuIRBuilder module for [start, end] over the live arrays on `device`, as MLIR bytecode.
   * Empty, with `reason` set, when the builder's admission re-check, the build or the
   * serialization fails, or the build has no CPU-MLIR builder.
   */
  static std::vector<uint8_t> buildModule(const kernelspec::DeviceProfile& device, NativeSlot* slots,
                                          int start, int end, int totalSlots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          std::string* reason,
                                          const int* requestedOutputSlotIndices = nullptr,
                                          int numRequestedOutputs = 0);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_HEXAGON_MLIR
#endif  // LIBND4J_HEXAGON_IR_BUILDER_H
