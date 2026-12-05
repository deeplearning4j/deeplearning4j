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

#ifndef LIBND4J_KERNELSPEC_TRIANGULARSOLVECONTRACT_H
#define LIBND4J_KERNELSPEC_TRIANGULARSOLVECONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// triangular_solve's shared, backend-neutral decode (ADR-0141 Sec 1),
// analogous to EinsumContract.h/MatmulContract.h. The
// authority for every field below is
// libnd4j/include/ops/declarable/generic/linalg/triangular_solve.cpp (the
// declarable: bArg decode, adjoint handling) and
// libnd4j/include/ops/declarable/helpers/cpu/triangular_solve.cpp (the
// substitution algorithm, dtype dispatch, batching), both read in full.
//
// Scope note: this contract fully decodes the row's real
// per-slot semantics -- isLower/useAdjoint from bArgs, the native dtype gate
// (ALL_FLOATS, BFLOAT16 included) -- and admits (empty `reason`) once those
// checks pass. The algorithm itself (one program/invocation per (batch,
// column) with a sequential row loop and an inner dot over already-solved
// rows) is NOT redeclared per lane: it lives once as `template <typename
// Region> emitTriangularSolveProgram` in graph/kernelspec/
// LinearSolveTemplates.h. There is no per-backend consumer file -- every
// lane is wired through the ONE generic
// admitFamilyStage/emitFamilyStage<FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>>
// pair (CarriedStageHooks.h), which instantiates emitTriangularSolveProgram
// over that lane's own Region/Lane type the same way it does for
// RECURRENT_SCAN/DENSE_RECURRENCE/EINSUM. Any lane satisfying
// carried::carriesRegion<Lane> -- CPU-MLIR, Vulkan, Triton, NVRTC and PTX
// alike -- gets this for free; a lane that does not satisfy the concept
// declines through `carried::laneReason<Lane>`, and every dtype/shape
// decline for a lane that does flows through this contract's own `reason`
// (classifyTriangularSolveDtype, TriangularSolveContract.cpp) -- never a
// lane-local prefilter.
namespace sd {
namespace kernelspec {

struct TriangularSolveContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  // triangular_solve.cpp's exact decode: block.numB()==0 -> isLower=true,
  // useAdjoint=false; numB()==1 -> isLower=B_ARG(0), useAdjoint=false;
  // numB()>=2 -> isLower=B_ARG(0), useAdjoint=B_ARG(1).
  bool isLower = true;
  bool useAdjoint = false;
  // Proven (by inspection of helpers/cpu/triangular_solve.cpp's
  // lowerTriangularSolve/upperTriangularSolve, both read in full): when
  // useAdjoint is set, native physically transposes operand A into a fresh,
  // nulled ulike() array (adjointMatrix) before solving with isLower
  // flipped. A transposed STRIDE VIEW of A (no physical copy) is bit-exact
  // equivalent for this op specifically, because the substitution loops
  // only ever read the triangular half matching the (now-flipped) isLower
  // flag plus the diagonal -- never the opposite half, which is the only
  // part native's nullify() actually initializes differently from a raw
  // view's (arbitrary, aliased) opposite-half content. This is a documented
  // optimization opportunity for a future lane's real lowering, not a
  // behavior any lane exercises (no lane reaches real build).
  bool adjointViewEquivalentToPhysicalCopy = true;

  bool supported() const { return reason.empty(); }
};

// Decodes `slot`'s lower/adjoint bArgs and native dtype gate exactly as
// triangular_solve.cpp/helpers/cpu/triangular_solve.cpp read them. Returns a
// non-empty `reason` only for an unsupported row/wiring shape or an
// out-of-dispatch dtype (see the scope note above) -- callers use `reason`
// as the lane's own decline message instead of a generic "no lowering for
// this category" string, so every lane's decline is contract-derived
// (ADR-0141).
TriangularSolveContract describeTriangularSolveContract(const SlotDescriptor& slot,
                                                         const std::vector<DataType>& inputTypes,
                                                         DataType outputType);

// Descriptor-free overload (lowering is derived from the KernelSpec, never
// redeclared per backend):
// for a lane whose op representation has no slot descriptor at lowering time
// (Vulkan's StructuredComputeToSpirv TRIANGULAR_SOLVE case decodes
// isLower/useAdjoint off `nd4j.triangular_lower`/`nd4j.triangular_adjoint`
// MLIR bool attributes post-recording, not a KernelSpec row/wiring pair).
// Delegates to the EXACT SAME dtype-gate core the SlotDescriptor overload
// above uses, so a lane without a slot descriptor can never maintain its own,
// independently-diverging dtype decline. `opName` is used only for `reason`
// text (pass the op's own name, e.g. "triangular_solve").
TriangularSolveContract describeTriangularSolveContract(bool isLower, bool useAdjoint,
                                                         const std::vector<DataType>& inputTypes,
                                                         DataType outputType, const std::string& opName);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_TRIANGULARSOLVECONTRACT_H
