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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/TriangularSolveContract.h>

namespace sd {
namespace kernelspec {

namespace {
std::string typeName(DataType type) { return DataTypeUtils::asString(type); }

// Shared dtype gate (factored out so a lane with no
// slot descriptor, e.g. Vulkan's StructuredComputeToSpirv TRIANGULAR_SOLVE case,
// can build a TriangularSolveContract off its own already-decoded
// isLower/useAdjoint without re-deriving this decline logic). Native's own
// dtype gate (DECLARE_TYPES(triangular_solve): ALL_FLOATS on input and
// output) and the real dispatch both triangularSolveFunctor/adjointMatrix
// use (helpers/cpu/triangular_solve.cpp, helpers/cuda/triangular_solve.cu:
// BUILD_SINGLE_SELECTOR(..., SD_FLOAT_TYPES), accumulating in
// simdOps::AggregateType<T>::type and narrowing once at the final store)
// agree on every ALL_FLOATS member, BFLOAT16 included. Only checked when
// real dtypes are known (a row-only prefilter may call this with
// DataType::UNKNOWN placeholders before any operand is bound). Mutates
// `c.isLower`/`c.useAdjoint` from the caller-decoded values and sets
// `c.reason` (cleared on success).
void classifyTriangularSolveDtype(const std::string& opName, bool isLower, bool useAdjoint,
                                   const std::vector<DataType>& inputTypes, DataType outputType,
                                   TriangularSolveContract& c) {
  c.isLower = isLower;
  c.useAdjoint = useAdjoint;
  for (DataType t : {inputTypes.size() > 0 ? inputTypes[0] : DataType::UNKNOWN,
                      inputTypes.size() > 1 ? inputTypes[1] : DataType::UNKNOWN, outputType}) {
    if (t == DataType::UNKNOWN) continue;
    if (!DataTypeUtils::isR(t)) {
      c.reason = opName + " operand/output dtype " + typeName(t) + " is outside native's ALL_FLOATS mask";
      return;
    }
  }

  // The row admits here. There is no per-backend TRIANGULAR_SOLVE consumer
  // file: every lane that satisfies CarriedStageHooks.h's carried::
  // carriesRegion<Lane> concept (CPU-MLIR, Vulkan, Triton, NVRTC and PTX
  // alike) instantiates the one shared kernelspec::emitTriangularSolveProgram
  // template (LinearSolveTemplates.h) through admitFamilyStage/
  // emitFamilyStage<FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>>
  // (CarriedStageHooks.h), consuming isLower/useAdjoint exactly as decoded
  // by their own caller. HALF/BFLOAT16's own admission beyond this dtype
  // gate is a real per-lane fact decided by admitBoundGraph's check of
  // triangularSolveStepGraph (unrounded, compute-precision substitution)
  // and triangularSolveDivideGraph (the sole storageRound) against each
  // lane's own ExprOp table at CarriedStageHooks.cpp's familyLaneTypes-bound
  // compute type (floatAccumulatorOf(storage, WIDEN_HALF_BF16): FLOAT32 for
  // HALF/BFLOAT16 storage) -- never redecided here.
  c.reason.clear();
}

}  // namespace

TriangularSolveContract describeTriangularSolveContract(const SlotDescriptor& slot,
                                                         const std::vector<DataType>& inputTypes,
                                                         DataType outputType) {
  TriangularSolveContract c;
  c.row = slotRow(slot);
  if (c.row == nullptr || c.row->category != KernelCategory::LINEAR_SOLVE || c.row->name != "triangular_solve") {
    c.reason = "the op has no triangular_solve LINEAR_SOLVE row";
    return c;
  }
  const KernelSpec& row = *c.row;

  if (slot.inputs.size() != 2 || slot.outputs.size() != 1) {
    c.reason = row.name + " takes 2 inputs (a, b) and one output, the slot wires " +
               std::to_string(slot.inputs.size()) + " and " + std::to_string(slot.outputs.size());
    return c;
  }

  // triangular_solve.cpp's exact bArg decode.
  bool isLower = true;
  bool useAdjoint = false;
  if (!slot.bArgs.empty()) {
    if (slot.bArgs.size() > 1) {
      isLower = slot.bArgs[0] != 0;
      useAdjoint = slot.bArgs[1] != 0;
    } else {
      isLower = slot.bArgs[0] != 0;
    }
  }

  classifyTriangularSolveDtype(row.name, isLower, useAdjoint, inputTypes, outputType, c);
  return c;
}

// Descriptor-free overload (lowering is derived from the KernelSpec, never
// redeclared per backend):
// for a lane whose op representation has no slot descriptor at lowering time
// (Vulkan's StructuredComputeToSpirv TRIANGULAR_SOLVE case decodes
// isLower/useAdjoint off `nd4j.triangular_lower`/`nd4j.triangular_adjoint`
// MLIR bool attributes post-recording, not a KernelSpec row/wiring pair).
// Delegates to the EXACT SAME dtype-gate core the SlotDescriptor overload
// above uses (classifyTriangularSolveDtype), so a lane without a slot
// descriptor can never maintain its own, independently-diverging dtype decline.
// `opName` is used only for `reason` text (pass the op's own name, e.g.
// "triangular_solve").
TriangularSolveContract describeTriangularSolveContract(bool isLower, bool useAdjoint,
                                                         const std::vector<DataType>& inputTypes,
                                                         DataType outputType, const std::string& opName) {
  TriangularSolveContract c;
  classifyTriangularSolveDtype(opName, isLower, useAdjoint, inputTypes, outputType, c);
  return c;
}

}  // namespace kernelspec
}  // namespace sd
