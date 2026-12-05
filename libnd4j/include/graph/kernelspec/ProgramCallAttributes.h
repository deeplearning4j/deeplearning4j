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

// What a resolved program call states, read as values (ADR-0192): its attributes, the regions the
// central classifiers pass through it (offered activation, contract presentation, window-pool
// kind), and which of its API inputs are value-baked. The emitter's region projections and every
// vendor primitive read these; nothing here touches an NDArray, so the lowering sources include
// this header rather than the delegation executor (DelegationBackend.h), which includes it.

#ifndef LIBND4J_KERNELSPEC_PROGRAMCALLATTRIBUTES_H
#define LIBND4J_KERNELSPEC_PROGRAMCALLATTRIBUTES_H

#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <system/common.h>

#include <cstddef>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// A vendor literal carried into the resolved call (and its fingerprint): the
// algorithm, a vendor mode, a capability fact.
ProgramApiMapping withLiteral(ProgramApiMapping mapping, const char* name, ProgramAttribute value);

// ── Resolved-call attribute access for primitives ─────────────────────────────
const ProgramAttribute* callAttribute(const ResolvedProgramCall& call, const char* name);
// The attribute's integers / reals / text; throws when absent or of another kind
// (resolution guaranteed it: a missing one is a defect in the op's mapping).
const std::vector<LongType>& callInts(const ResolvedProgramCall& call, const char* name);
const std::vector<double>& callReals(const ResolvedProgramCall& call, const char* name);
const std::string& callText(const ResolvedProgramCall& call, const char* name);

// Reconstructs the EpilogueDescriptor the central ELEMENTWISE/1 classifier offered, from its
// five passed-through attributes: activation, activation_parameters, clamp_nan,
// activation_numerics, and -- when present -- clamp_bound_inputs (a value-baked CLAMP bound,
// RowDispatch.cpp's MAP/ELEMENTWISE-1 case; absent for the ACTIVATION_GRADIENT shape, which never
// attaches it, so its absence here just means "every CLAMP bound, if any, is the ordinary
// tArg literal already in clampLow/clampHigh" and clampLowInput/clampHighInput stay -1). This is
// the ONE decode every vendor's ELEMENTWISE/1 ACTIVATION / ACTIVATION_GRADIENT primitive needs;
// a per-backend copy that omits clamp_bound_inputs silently leaves a value-baked clamp's bounds
// at EpilogueDescriptor's default 0.0/0.0 (or, after resolveValueBakedClamp runs on an unrelated
// NaN-initialized descriptor, NaN) instead of resolving them -- this was true of the MIOpen and
// ACL copies (ADR-0159) until they were migrated to call this.
bool decodeOfferedActivation(const ResolvedProgramCall& call, EpilogueDescriptor& offered, std::string& rejection);

// decodeOfferedActivation as one value, so a primitive can keep it in the call's
// DelegationCallState (state.region<OfferedActivationRegion>) and decode it once per call.
struct OfferedActivationRegion {
  EpilogueDescriptor offered;
  std::string reason;  // empty when the attributes decoded
  bool ok() const { return reason.empty(); }
};
OfferedActivationRegion decodeOfferedActivationRegion(const ResolvedProgramCall& call);

// Every API input index of `call` that is value-baked: the shared scan over the three
// independent attributes that mark one, each via its own name (never a new
// ResolvedProgramCall/ProgramTensorDescriptor field):
//   - ElementwiseBinaryRegion.h's "broadcast" ({placements.a, placements.b} in API operand
//     order): pow's SINGLE_ELEMENT exponent.
//   - RowDispatch.cpp's MAP/ELEMENTWISE-1 "clamp_bound_inputs" ({low, high} result.inputs
//     indices, -1 when that bound is an ordinary tArg literal): clipbyvalue's dynamic min/max
//     tensors.
//   - "value_baked_inputs" (ADR-0159 item E): a plain list of API input indices, for any region
//     with no shape-derived or epilogue-derived signal of its own. The plan sets it ONLY after the
//     plan-time constant-source rule (constantSourceAdmissionReason) proved that input's source is
//     a frozen constant -- see RowDispatch.cpp's DENSE_RECURRENCE case.
// All three can coexist on different calls, so this collects all that apply rather than
// either-or. Written once so the cache-key suffix, the device-resident admission guard,
// isValueBakedInput and valueBakedReplayRejection can never disagree about which indices are
// value-baked.
std::vector<size_t> valueBakedInputIndices(const ResolvedProgramCall& call);

// Whether API input `index` is one of the value-baked indices above (ADR-0159 item E: it
// generalizes "broadcast"/"clamp_bound_inputs" with a third, explicit attribute,
// "value_baked_inputs", for regions that have no shape-derived or epilogue-derived signal of
// their own -- DENSE_RECURRENCE/1's seqLen is the first user). Unlike the two existing
// attributes, "value_baked_inputs" is set CENTRALLY, at plan time, only when the plan-time
// constant-source rule (constantSourceAdmissionReason, the same rule
// cudnn/lstmLayer.cu's lstmHostSeqLengths used to apply ad hoc from inside a vendor file) admits
// that input's source as a frozen constant -- never by a vendor guessing. A vendor whose
// capability() requires baking an operand's host value into a descriptor/artifact built once and
// reused across CUDA graph replays (cuDNN's RNN seqLen descriptor is the motivating case) MUST
// decline via this: an input the plan could not prove constant must not be baked, or a replay
// with a changed value would silently keep running the captured graph's stale baked fact.
bool isValueBakedInput(const ResolvedProgramCall& call, int index);

// Declines when `vendorReplaysWithoutHostRerun` (VendorPrimitive::replaysWithoutHostRerun) and
// any value-baked input (valueBakedInputIndices: "broadcast" SINGLE_ELEMENT / "clamp_bound_inputs"
// / "value_baked_inputs") is absent from "value_stable_inputs" -- the plan-time
// SlotOperand::valuesKeyed fact, projected per-region (ElementwiseBinaryRegion.cpp,
// RowDispatch.cpp's ELEMENTWISE/1 CLAMP and DENSE_RECURRENCE cases). "" (never declines) for a
// vendor that re-executes on every call: appendValueBakedBits/resolveValueBakedClamp always read
// the CURRENT host value fresh in that case, so a changed value is never a correctness risk, only
// a different cache-key suffix. Called centrally from capabilityRejection, BEFORE any vendor's own
// capability(), so no vendor primitive has to remember this check itself.
std::string valueBakedReplayRejection(const ResolvedProgramCall& call, bool vendorReplaysWithoutHostRerun);

// One role's {batch, rows, cols} fold, as decodeContractPresentation below reports it.
struct ContractOperandPresentation {
  LongType batch = 1, rows = 0, cols = 0;
};

// decodeContractPresentation's output: `rank3` is false when every operand presents as rank 2
// [rows, cols] (the call's batch is 1), true for rank 3 [b, rows, cols].
struct ContractPresentationFold {
  bool rank3 = false;
  ContractOperandPresentation left, right, output;
};

// The CONTRACT/1 region's own batch-broadcast fold (RowDispatch.cpp's "contract_presentation" +
// "extent" attributes -- the SAME fold the contractPresentation() adapter (DelegationBackend.h)
// reshapes every bound operand to), read directly from the resolved call rather than re-derived
// from an (already-reshaped) operand's own rank/shape. A primitive that needs to validate the batch
// broadcast (left/right each 1 or the shared batch, output exactly the shared batch) must read
// it from here, never from `inputs[i]->rankOf()`/`sizeAt(0)` -- those describe the OPERANDS
// AFTER the central adapter already applied this exact fold, so re-deriving it from them is a
// second, redundant decode of a fact the call already carries authoritatively.
// "" with `fold` filled on success; a rejection reason when the call carries no
// contract_presentation region (not every CONTRACT/1 call needs one).
std::string decodeContractPresentation(const ResolvedProgramCall& call, ContractPresentationFold& fold);

// POOL/1's own kind, derived from facts every backend already has after calling
// `kernelspec::decodeWindowRegion(call)` (RowDispatch.h) -- `region.excludePad` and
// `region.forwardOnly()` -- never from `call.entry`:
//   - `average`: RowDispatch.cpp's windowRegionMapping attaches the "exclude_pad" literal ONLY
//     for a `tuple.average` row (unconditionally, regardless of the row's own includePad value),
//     so `excludePad >= 0` exactly marks an average-pool row; a max-pool or CONVOLUTION/1 row
//     never sets it, so `excludePad` stays WindowRegion's default -1 there.
//   - `backward`: WindowRegion::forwardOnly()'s negation (an extended gradient role is bound).
// Takes the two plain fields rather than the whole `WindowRegion` so this header does not need
// RowDispatch.h's definition.
struct WindowPoolKind {
  bool average = false;
  bool backward = false;
};
WindowPoolKind decodeWindowPoolKind(int excludePad, bool regionForwardOnly);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PROGRAMCALLATTRIBUTES_H
