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

#ifndef LIBND4J_KERNELSPEC_EINSUMCONTRACT_H
#define LIBND4J_KERNELSPEC_EINSUMCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <ops/declarable/helpers/einsum_semantics.h>
#include <system/common.h>

#include <map>
#include <string>
#include <vector>

// einsum's shared, backend-neutral decode (ADR-0141 Sec 1),
// the einsum counterpart of MatmulContract.h/NormContract.h: every lane
// (CPU-MLIR, Triton, NVRTC/PTX, Vulkan) decodes one equation exactly once
// from this struct instead of each parsing/classifying it itself. The
// authority for every branch below is helpers/impl/einsum.cpp, read in full:
// einsumSingleInput, einsumTwoInputs, and the N-input
// pairwise-reduction loop in einsum(). This header intentionally reuses
// helpers::resolveEinsumEquation (einsum_semantics.h) rather than re-parsing the
// equation string a second, independently-maintained way; `equation` below
// is always the RESOLVED equation (ellipsis already expanded into fresh
// labels), never the raw text.
//
// The equation string and the operand COUNT decide label ROLES (batch/
// contract/free, identity-permutation checks) -- those depend only on which
// operand(s) a label appears in and at what *position* within each
// operand's own subscript, never on its extent. Real operand SHAPES are
// additionally needed for two things ellipsis introduces: (1) resolving
// "..." into concrete labels requires each operand's RANK, and (2) deciding
// whether an ellipsis label is actually broadcasting (size 1 on this
// operand, >1 on another) requires each operand's real per-axis SIZE. When
// a caller has no real shapes yet (e.g. a shape-less structural prefilter),
// pass an empty `inputShapes`; this degrades gracefully by skipping (2) --
// `hasActiveBroadcast` then conservatively defaults to true whenever the
// equation contains any ellipsis label, so a shape-blind caller can never
// mistake a possibly-broadcasting equation for a safe GEMM-reducible one.
// Once describeMatmulContract's einsumContraction branch (MatmulContract.cpp)
// admits the two-operand, no-permute, no-broadcast case, the caller's
// ordinary describeMatmulLayout call validates the real operand
// ranks/extents/strides generically, the same as for tensormmul. This
// contract never duplicates that shape validation.

namespace sd {
namespace kernelspec {

// Which of native's three branches (helpers/impl/einsum.cpp) this slot's
// equation + operand count selects.
enum class EinsumKind {
  UNKNOWN,
  // 1 operand, any label pattern (no repeat, or any repeated label, in any
  // position -- "ij->j", "ii->", "ii->i", "iij->j", "bii->bi", "iii->",
  // "ijij->ij"): native's einsumSingleInput ALWAYS runs
  // takeIntraOperandDiagonal first (forming a strided diagonal VIEW over
  // every group of axes sharing one repeated label, typed through the
  // operand's own dtype -- see helpers/impl/einsum.cpp's
  // takeIntraOperandDiagonalTyped_, never a `double` round-trip), producing
  // an operand whose remaining axes are exactly the DISTINCT labels in
  // first-occurrence order; THEN sums the axes absent from the output
  // (NDArray::reduceAlongDimension(reduce::Sum, ...), a real native
  // REDUCTION, properly typed per dtype) and permutes the remaining axes
  // into the output's label order (NDArray::permute, a pure layout
  // operation; identity when the remaining label order already matches).
  // There is exactly one native code path for every single-operand
  // equation now -- diagonal-then-reduce-then-permute -- so this contract
  // has exactly one kind for it too.
  SINGLE_REDUCE_PERMUTE,
  // Exactly 2 operands: native's einsumTwoInputs -- takes each operand's
  // intra-operand diagonal FIRST (same unified diagonal step as
  // SINGLE_REDUCE_PERMUTE above, applied independently to A and to B, so
  // neither operand's subscript this struct classifies below has a
  // repeated label -- the diagonal step always runs before role
  // classification, never the other way around), then permutes each
  // (post-diagonal) operand (if needed) into [batch, freeA|freeB, contract]
  // / [batch, contract, freeB] role order, reshapes to 2D/3D,
  // MmulHelper::mmul (an ordinary, per-dtype-correct vendor/BLAS
  // contraction), reshapes back, permutes to the output's label order (if
  // needed).
  TWO_OPERAND_CONTRACTION,
  // More than 2 operands: native's einsum() runs einsumTwoInputs N-1 times,
  // strictly left to right -- (0,1)->intermediate, (intermediate,2)-
  // >intermediate2, ..., in that exact pairwise order, each stage keeping
  // only the labels the *remaining* stages or the final output still need
  // (native's `neededLabels` pruning). Every stage is itself a
  // TWO_OPERAND_CONTRACTION-shaped diagonal-then-contract step: a fresh raw
  // operand subscript entering any stage (operand 0 of stage 0, and
  // operand i+1 of every stage i) gets its own intra-operand diagonal taken
  // first, exactly as TWO_OPERAND_CONTRACTION does above (a running
  // intermediate's subscript is already distinct-label by construction and
  // the diagonal step is idempotent on it). This is a decomposition into
  // N-1 TWO_OPERAND_CONTRACTION-shaped stages, not one contract this struct
  // (or any lane) builds in one shot.
  N_OPERAND_CHAIN,
};

// The exact role classification + permutation/identity check
// einsumTwoInputs performs for one pairwise contraction, replicated verbatim
// (same iteration order, same first-seen-wins classification) so a lane's
// own permute decision can never diverge from native's. subA/subB are
// always POST-diagonal (distinct-label) subscripts by the time they reach
// this struct -- see EinsumKind::TWO_OPERAND_CONTRACTION/N_OPERAND_CHAIN
// above; classifyPairwise (EinsumContract.cpp) never sees a repeated label
// inside one operand, because the caller diagonal-reduces each raw operand
// subscript before calling it, not because this struct detects and declines
// one.
struct EinsumPairwiseRoles {
  // subA/subB/subOut as native read them for this exact pairwise stage
  // (the first stage's subA/subB are the equation's own operand 0/1
  // subscripts, each already reduced to its distinct labels; a later chain
  // stage's subA is the running intermediate's own subscript, per
  // EinsumContract::chainIntermediateSubs).
  std::string subA, subB, subOut;
  // Label classification, in native's exact first-seen order: batch (in A,
  // B and the output), contract (in A and B, not the output), freeA (in A
  // and the output, not B), freeB (in B and the output, not A).
  std::vector<char> batchLabels, contractLabels, freeALabels, freeBLabels;
  // native's permA/permB: subA/subB's own character positions, reordered to
  // [batch..., free*..., contract...] (A) / [batch..., contract...,
  // free*...] (B). Each entry indexes into the operand's OWN subscript, not
  // a label code point.
  std::vector<int> permA, permB;
  bool permAIsIdentity = false, permBIsIdentity = false;
  // native's resultLabels: [batch..., freeA..., freeB...], the shape
  // MmulHelper::mmul's result is reshaped to before any output permute.
  std::string resultLabels;
  // Empty when resultLabels == subOut already (native skips the permute);
  // otherwise resultLabels.find(c) for each c in subOut, exactly as native
  // builds outPerm.
  std::vector<int> outputPermute;
  // True only when this stage's *own* contraction needs no physical operand
  // permute (permAIsIdentity && permBIsIdentity) and no output permute
  // (outputPermute.empty()) -- native's einsumTwoInputs would run
  // MmulHelper::mmul directly against the operands/result as given, with no
  // permute+copy on either side.
  bool isPlainBatchedGemm() const { return permAIsIdentity && permBIsIdentity && outputPermute.empty(); }
};

struct EinsumContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  // The RESOLVED equation (helpers::resolveEinsumEquation): any "..." in the
  // original text has already been expanded into fresh, per-equation-unique
  // labels. Every field below, and every lane that reads this contract,
  // works purely in terms of this resolved form -- there is no remaining
  // "..." anywhere downstream of this struct.
  ops::helpers::EinsumEquation equation;
  EinsumKind kind = EinsumKind::UNKNOWN;
  // Valid only for kind == TWO_OPERAND_CONTRACTION.
  EinsumPairwiseRoles twoOperand;
  // Valid only for kind == N_OPERAND_CHAIN: native's exact stage order,
  // stage i contracting stage i-1's intermediate (or, for i==0, operands 0
  // and 1) against operand i+1, down to the last stage, which contracts
  // against the equation's own outputSub instead of a fresh intermediate
  // sub. chainIntermediateSubs[i] is the subscript native assigns the
  // intermediate PRODUCED by stage i (size chainStages.size() - 1, since
  // the last stage produces the real output, not an intermediate).
  std::vector<EinsumPairwiseRoles> chainStages;
  std::vector<std::string> chainIntermediateSubs;
  // Per-operand, per-axis-position (indexed exactly like that operand's own
  // entry in `equation.inputSubs`) broadcast flag: true when this axis is
  // an ellipsis-origin label whose extent is 1 on THIS operand but >1 on at
  // least one other operand/the output (numpy/ONNX size-1-vs-N broadcast).
  // A lane reading a `true` entry must use a stride-0 (always read index 0)
  // view along that axis instead of the normally-bound coordinate --
  // EinsumTemplates.h's emitEinsumTemplate is the single place that does
  // this for every lane. Sized exactly like `equation.inputSubs` (outer
  // size == operand count, inner size == that operand's own rank); every
  // entry is false when the equation has no ellipsis, or no real broadcast
  // is active, or real shapes were not available to decide (see
  // `hasActiveBroadcast` below).
  std::vector<std::vector<bool>> broadcastAxis;
  // Resolved (max-across-operands) real extent for each ellipsis-origin
  // label. Needed because a CONTRACTED (summed-away, not in the output)
  // ellipsis label has no output axis to read its extent from; any lane
  // sizing a loop over an ellipsis label must use this map, never a single
  // operand's own (possibly size-1, broadcasting) extent. Empty when real
  // shapes were not available (see `hasActiveBroadcast` below) or the
  // equation has no ellipsis.
  std::map<char, LongType> ellipsisLabelExtent;
  // True iff any entry in `broadcastAxis` is true, OR real shapes were not
  // available to the describeEinsumContract call that produced this
  // contract AND the equation has at least one ellipsis label (a
  // shape-blind caller can never prove broadcast is absent, so it must
  // conservatively assume it might be present). GEMM's permute-vector shape
  // (MatmulContract.cpp's einsumContraction branch, reducesToPlainGemm
  // below) has no representation for a broadcast axis, so a lane must fall
  // through to the general emitEinsumTemplate path whenever this is set.
  bool hasActiveBroadcast = false;

  bool supported() const { return reason.empty(); }

  // True only for the one kind/shape describeMatmulContract's
  // einsumContraction branch (MatmulContract.cpp) actually wires through to
  // real admission+build: an exact two-operand contraction
  // whose own pairwise roles already need no operand or output permute
  // (EinsumPairwiseRoles::isPlainBatchedGemm) and no broadcast axis
  // (GEMM's shape has no slot for one). Every other kind, and every
  // two-operand case that DOES need a permute or broadcast, still decodes
  // completely above (kind/twoOperand/chainStages are always populated when
  // `supported()`), but is not wired to real build on any lane --
  // `reason` states why when a caller asks via
  // einsumDeclineReason() instead.
  bool reducesToPlainGemm() const {
    return supported() && !hasActiveBroadcast && kind == EinsumKind::TWO_OPERAND_CONTRACTION &&
           twoOperand.isPlainBatchedGemm();
  }
};

// Decodes `slot`'s equation (slot.sArgs[0], the same argument helpers::einsum
// reads) and operand count (slot.inputs.size()) into the struct above,
// resolving any ellipsis via helpers::resolveEinsumEquation. `inputTypes`/
// `outputType` are consulted to populate `reason` for a dtype native itself
// cannot execute for the decoded kind (the native DECLARE_TYPES mask). Each
// operand's real shape is slot.inputs[i].shape (outer-to-inner dims): it
// gives each operand's RANK for ellipsis resolution and the per-axis extents
// that compute `broadcastAxis`/`ellipsisLabelExtent`/`hasActiveBroadcast`.
EinsumContract describeEinsumContract(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                      DataType outputType);

// NativeSlot-free overload (lowering is derived from the KernelSpec, never
// redeclared per backend):
// for a lane whose op representation has no NativeSlot at lowering time
// (Vulkan's EinsumToSpirv decodes the equation off an `nd4j.einsum` MLIR
// string attribute post-recording, not a KernelSpec row/wiring pair).
// Delegates to the EXACT SAME equation+dtype-only classification core the
// SlotDescriptor overload above uses (impl/EinsumContract.cpp's
// classifyEinsumEquation), so a lane without a slot descriptor can never
// maintain its own, independently-diverging copy of the kind/role decision.
// `equation` MUST already be the output of helpers::resolveEinsumEquation
// (the caller has the real per-operand ranks on hand -- e.g. from its own
// MemRefType/NDArray operands -- before it ever needs a contract, so
// resolution belongs at the call site, not inside this already-parsed
// overload). `opName` is used only for `reason` text (pass the op's own
// name, e.g. "einsum"). `inputShapes` (no slot to read them from) is
// optional and only sharpens `broadcastAxis`/`ellipsisLabelExtent`
// /`hasActiveBroadcast`; omitting it degrades conservatively, never
// incorrectly.
EinsumContract describeEinsumContract(const ops::helpers::EinsumEquation& equation,
                                      const std::vector<DataType>& inputTypes, DataType outputType,
                                      const std::string& opName,
                                      const std::vector<std::vector<LongType>>& inputShapes = {});

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EINSUMCONTRACT_H
