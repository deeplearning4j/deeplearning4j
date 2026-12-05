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

#ifndef LIBND4J_KERNELSPEC_CONTRACTTEMPLATES_H
#define LIBND4J_KERNELSPEC_CONTRACTTEMPLATES_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/ReduceContract.h>
#include <system/common.h>

#include <string>
#include <vector>

// A MATMUL row's composite expansion is a plain GEMM plus one optional extra
// stage, decoded once from the row (ADR-0141 M4), the same way NormContract.h
// splits a normalization row into a prologue/passes/epilogue triple:
//
//  - MatmulProgramKind names the two contraction domains a MATMUL row
//    resolves to:
//      SERIAL_FMA: an explicit SERIAL_FMA iArg, DOUBLE operands, or one
//        uniform integer storage shared by every operand and the accumulator
//        -- lowered through emitStreamedContract with CONTRACT EXPANDed to a
//        fused carried+left*right round (ContractOrder{1},
//        KernelTemplates.h's contractFmaSumGraph).
//      TILED_DOT: every GEMM-expansion row whose dtypes fit a lane's tile
//        product (the lane's TensorLaneTable::covers(CONTRACT, ...)), lowered
//        through emitStreamedContract with CONTRACT emitted by the lane.
//    The central dispatcher decides between them (dispatchContractOrder /
//    dispatchExpandsContract, RowDispatch.h); no lane holds its own
//    eligibility rule.
//
//  - MatmulProgram is the extra stage a composite row's GEMM needs beyond a
//    bare contraction, expressed the same declarative ExprGraph way
//    NormProgram is (kernelspec::normProgramOf, NormContract.h):
//      leftPrologue: INPUT(0) = left operand (x) element, INPUT(1 + k) =
//        parameter k's element (gamma) -- the element the K-contraction
//        actually consumes, not x itself. Empty when the contraction
//        consumes x unmodified.
//      passes: ReducePass conventions (ReduceContract.h), folded over the
//        same K axis as the contraction from the UNMODIFIED left operand
//        (never leftPrologue's output) -- rms_norm_linear's sum of x^2,
//        which must see x, not x * gamma.
//      epilogue: INPUT(0) = the primary GEMM accumulator element,
//        INPUT(1 + q) = pass q's per-row finalize result (broadcast over
//        every column of that row) for q < passes.size(), INPUT(1 + P + j)
//        = accumulator element of extra GEMM j for j < extraAccumulators, P
//        = passes.size(). fused_gemm_swiglu's up-projection accumulator is
//        extra GEMM 0; rms_norm_linear has no extra GEMM. Every node of this
//        graph evaluates with its own separate rounding -- no node may be
//        contracted with its neighbor -- exactly as native's own epilogue
//        steps are (matmul.h matmulMultiply/matmulFma): matmulMultiply (the
//        alpha multiply) is `volatile` on CPU and an fma(a, b, -0) on CUDA
//        specifically to block the compiler from folding it into the
//        following beta add/fma. A lane that instead contracts
//        INPUT(0)*scalarParam(0) + scalarParam(1) into one fused multiply-add
//        (a compiler's fmad/fp-contract, a lane's sumProduct walk under a
//        contracting policy, or an SPIR-V driver's default OpFMul+OpFAdd
//        contraction; every artifact now builds with contraction off and
//        every lane declares SEPARATE, so none does today) computes a different
//        bit pattern whenever round(acc * alpha) underflows to -0 and beta is
//        a finite positive number: native's two separately-rounded steps give
//        +0 (x + beta*0.0 == +0 even from a -0 x, since beta*0.0 is itself
//        +0), while the one contracted fma keeps the -0 (fma(beta, 0, -0) is
//        -0 under round-to-nearest, since the exact mathematical sum is -0
//        and there is no positive term to flip its sign). A lane MUST either
//        evaluate each epilogue node with a rounding barrier against its
//        neighbor (Vulkan: the epilogue MUL carries the SPIR-V NoContraction
//        decoration, or `precise` for a GLSL emitter, applied by the lane's
//        ordinary expression walk -- not a matmul-specific hand path) or
//        otherwise guarantee the same separately-rounded result.
//
// A non-empty MatmulProgram::error means the row states no program
// (MatmulExpansion::NONE: its operands are not one GEMM's), so no lane
// contracts it; a plain matmul row's program is the GEMM identity case
// (MatmulExpansion::GEMM). Neither MatmulProgramKind has a hand-written
// kernel (ADR-0141): both lower through emitStreamedContract's
// EMIT/EXPAND branches of the same CONTRACT template, reached only from the
// central dispatcher's MATMUL stage.

namespace sd {
namespace kernelspec {

enum class MatmulProgramKind : uint8_t { SERIAL_FMA = 0, TILED_DOT };

const char* matmulProgramKindName(MatmulProgramKind k);

// The report spelling of MatmulProgram::associationTree's plain-int spellings
// (0 NONE, 1 WARP_BUTTERFLY, 2 BLOCK_TREE; TensorTokenArgs::AssociationTree).
const char* associationTreeName(int tree);

// True when the artifact this process runs folds a stated association tree itself -- today the
// CUDA build, whose ggml_qmatmul kernel reduces per-lane partial sums through the warp/block
// tree the row states (ADR-0184 decision 5). On a host build native folds the plain serial
// chain, the stated tree is not that artifact's fold, and a lane's ascending K-loop is native's
// own association there. The streamed CONTRACT admission (KernelTemplates.h) declines a stated
// tree it does not reproduce only on an artifact whose native kernel folds it; a different
// association is never substituted (ADR-0184 decision 5's gap rule).
bool statedAssociationTreeFoldsHere();

struct MatmulProgram {
  std::string error;
  // The element the K-contraction consumes, when different from the raw left
  // operand (rms_norm_linear: x * gamma).
  ExprGraph leftPrologue;
  // Reduce passes over the contraction's K axis, from the unmodified left
  // operand, feeding the epilogue's per-row scalar(s).
  std::vector<ReducePass> passes;
  // Combines the primary accumulator, every pass's per-row finalize result
  // and every extra accumulator into the output element.
  ExprGraph epilogue;
  // Evaluation policy of the epilogue, not a backend optimization hint.
  // Each primitive rounds in the accumulator type before its consumer; explicit
  // STORAGE_ROUND nodes additionally round to the op's output-storage type.
  // In particular alpha*acc must never contract with the beta addition.
  bool roundEachNode = true;
  bool noContraction = true;
  // Extra GEMM accumulators the epilogue reads beyond the primary one.
  int extraAccumulators = 0;
  // Parameter operands, in role order right after the left operand. With a
  // leftPrologue they are its K-axis operands (rms_norm_linear: gamma);
  // without one they are epilogue-only operands in the output's broadcast
  // shape, bound after every contraction and pass result (xw_plus_b: the
  // bias row vector, read at the output's column).
  int numParams = 0;
  // True when leftPrologue itself consumes every pass's per-row finalize
  // result, in role order right after its numParams parameters (ADR-0141:
  // rms_norm_linear's native reference, helpers/cpu/rms_norm.cpp's
  // rmsNormLinear_, forms normX = (x * inv) * gamma BEFORE contracting it
  // with W -- inv a pass's own per-row finalize result -- never a
  // post-contraction rescale; see ContractTemplates.cpp's
  // rmsNormLinearProgram). leftPrologue's declared input arity is then
  // `1 + numParams + passes.size()` (INPUT(0) the raw left element,
  // INPUT(1 + p) parameter p, INPUT(1 + numParams + q) pass q's result,
  // already broadcast over the K axis the same way a parameter is) instead
  // of the ordinary `1 + numParams`, and the epilogue drops every pass
  // result from ITS OWN input list (they never reach it a second time) --
  // epilogue arity becomes `1 + extraAccumulators + (epilogueParams() ?
  // numParams : 0)`, no `+ passes.size()` term. False (default) leaves every
  // other row's existing contract -- post-contraction epilogue rescale,
  // ordinary arity formulas -- completely unchanged.
  bool leftPrologueReadsPasses = false;
  // The K-fold association native's own kernel keeps for this contraction when it is not the
  // plain ascending chain (ADR-0184 decision 5; TensorTokenArgs::AssociationTree's spellings as
  // integers -- 0 NONE, 1 WARP_BUTTERFLY, 2 BLOCK_TREE -- so this light header needs no
  // KernelLaneTables.h dependency). contractLanes > 1 with tree 0 is the interleaved-partial
  // form joined by the fixed attention tree; the CUDA ggml_qmatmul family states
  // 32 / WARP_BUTTERFLY (Q8_0) and blockDim / BLOCK_TREE (Q4_K / Q6_K), the block dim read at
  // plan time from the LaunchDims key associationKey ("" when fixed -- associationBlockDim
  // states it then). associationElementsPerBlock 0 keeps the pure k % lanes chain mapping, 256
  // the blocked-mod one. Plain defaults (lanes 1, tree 0) leave every existing row unchanged.
  int contractLanes = 1;
  int associationTree = 0;
  const char* associationKey = nullptr;
  int associationBlockDim = 0;
  int associationElementsPerBlock = 0;
  bool ok() const { return error.empty(); }
  bool epilogueParams() const { return numParams > 0 && leftPrologue.empty(); }
  // The pass-result count the epilogue itself still reads: 0 when
  // leftPrologueReadsPasses already consumed them all, passes.size()
  // otherwise.
  int epiloguePassInputs() const { return leftPrologueReadsPasses ? 0 : static_cast<int>(passes.size()); }
  // Highest scalar parameter ordinal any of its graphs reads, plus one
  // (rms_norm_linear: 1, its epsilon).
  int scalarArity() const;
  // Materialize the numerical contract in the ordinary shared node metadata.
  // UNKNOWN computeType inherits the lane's accumulator type; STORAGE_ROUND
  // continues to target output storage, never this primitive compute type.
  void enforceEpiloguePolicy(DataType computeType = DataType::UNKNOWN);
  bool hasLeftPrologue() const { return !leftPrologue.empty(); }
  bool hasEpilogue() const { return !epilogue.empty(); }
};

// The program of a MATMUL row, decoded from its MatmulExpansion
// (KernelSpec::matmulExpansion, ADR-0141 M4). An error when the row states
// none.
MatmulProgram matmulProgramOf(const KernelSpec& row);

// The ONE generic plan-owned scratch request any KernelSpec-derived program
// can populate instead of adding its own named *ScratchBytes field to a
// lane's module/segment type (ADR-0148's DenseRecurrenceContract cap-removal
// motivated this; matmulBpScatterUpdate2's scatter_update fold table is the
// other current consumer -- see that op's own program for how it reuses this
// same struct). A row's description function fills in only what it already
// knows at describe-time (slotCount, dtype); it does NOT know
// batch/shape-derived sizes (several contracts, e.g. MatmulContract /
// DenseRecurrenceContract, deliberately keep shape fields out of the
// contract itself), so elementsPerSlot starts at 0 and the consuming lane
// sets it once shapes are resolved, immediately before asking its own
// generic-scratch allocator (the plan-owned scratch a KernelStages::scratch
// entry declares) for the real byte count. Scratch requested through this struct is always
// allocated outside graph capture and owned by the plan instance (ADR-0139),
// never allocated inside capture.
struct ContractScratchRequest {
  // Number of independent same-sized rolling/working buffers requested. 0
  // means "this program needs no generic scratch."
  int slotCount = 0;
  // Elements per slot. Left 0 by the contract's own describe function;
  // the lane fills this in from its own resolved shape info before
  // allocating. Not meaningful until the lane sets it.
  int64_t elementsPerSlot = 0;
  DataType dtype = DataType::UNKNOWN;
  bool needed() const { return slotCount > 0; }
  int64_t totalElements() const { return static_cast<int64_t>(slotCount) * elementsPerSlot; }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONTRACTTEMPLATES_H
