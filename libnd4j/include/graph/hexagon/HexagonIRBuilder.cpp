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

#ifdef HAVE_HEXAGON_MLIR

#include <config.h>
#include <graph/hexagon/HexagonIRBuilder.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDiagnostics.h>

#if HAVE_MLIR
#include <graph/cpu/CpuIRBuilder.h>
#include <mlir/runtime/MLIREngine.h>

#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#endif

namespace sd {
namespace graph {

std::vector<uint8_t> HexagonIRBuilder::buildModule(const kernelspec::DeviceProfile& device,
                                                    NativeSlot* slots, int start, int end,
                                                    int totalSlots, NDArray** externalInputs,
                                                    int numExternalInputs, NDArray** outputSlots,
                                                    int totalOutputSlots, std::string* reason,
                                                    const int* requestedOutputSlotIndices,
                                                    int numRequestedOutputs) {
#if HAVE_MLIR
  auto& engine = mlir_runtime::MLIREngine::getInstance();
  if (!engine.isInitialized() && !engine.initialize()) {
    *reason = "MLIREngine failed to initialize the MLIR context";
    return {};
  }
  CpuIRBuilder builder;
  // CAST lowers through the one target-independent saturating rule (types/saturating_cast.h), so
  // the module carries no target selection: the DSP runs only the kernel this module becomes.
  //
  // parallelRuntimeAvailable=false: the third-party libhexagon_mlir_runtime.so, dlopen'd
  // on-device with no link-time dependency on this binary (BuildHexagon.cmake), compiles this
  // bytecode. sd_mlir_parallel_for resolves only in this binary's own JIT engine
  // (MLIREngine::createStrictFusionEngine's registerSymbols()), so a call to it in this payload
  // would be an unresolvable external symbol on-device; every row kind is emitted as an inline
  // scf.for instead.
  //
  // Every member's RUNTIME_STATE operands are typed input memrefs after the
  // ordinary inputs (CpuIRBuilder::prepareSegment, the fused ABI CpuIRBuilder::buildModule packs), which
  // HexagonGraphBackend::executeSegment stages each execution in member then operand order, exactly as
  // MlirCpuGraphBackend::executeSegment does. No runtime value is a constant of the module.
  std::string buildFailure;
  const CpuSegmentDispatch segment = CpuIRBuilder::prepareSegment(
      device, slots, start, end, totalSlots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      requestedOutputSlotIndices, numRequestedOutputs);
  auto module = builder.buildModule(engine.getContext(), segment, externalInputs, numExternalInputs,
                                    outputSlots, totalOutputSlots,
                                    /*parallelRuntimeAvailable=*/false, buildFailure);
  if (!module) {
    *reason = "CpuIRBuilder::buildModule produced no module: " + buildFailure;
    return {};
  }
  std::string bytes;
  llvm::raw_string_ostream stream(bytes);
  if (mlir::failed(mlir::writeBytecodeToFile(module->getOperation(), stream))) {
    *reason = "MLIR bytecode serialization failed";
    return {};
  }
  stream.flush();
  DSP_DIAG(COMPILE, "HexagonIRBuilder::buildModule: [%d, %d] -> %zu bytes MLIR bytecode",
           start, end, bytes.size());
  return std::vector<uint8_t>(bytes.begin(), bytes.end());
#else
  (void)device; (void)slots; (void)start; (void)end; (void)totalSlots; (void)externalInputs;
  (void)numExternalInputs; (void)outputSlots; (void)totalOutputSlots;
  (void)requestedOutputSlotIndices; (void)numRequestedOutputs;
  *reason = "this build has no CPU-MLIR builder (HAVE_MLIR=0)";
  return {};
#endif
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_HEXAGON_MLIR
