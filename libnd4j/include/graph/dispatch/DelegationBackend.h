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

#ifndef LIBND4J_KERNELSPEC_DELEGATIONBACKEND_H
#define LIBND4J_KERNELSPEC_DELEGATIONBACKEND_H

#include <array/NDArray.h>
#include <execution/Engine.h>
#include <graph/kernelspec/DelegationCallState.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/ProgramCallAttributes.h>

#include <initializer_list>
#include <list>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// ADR-0159 Section 3a: the composed delegation backend builder. Every delegation
// vendor (oneDNN, cuDNN, MIOpen, ACL, Accelerate, MPS, ...) is a list of
// DelegatedOps built from reusable parts:
//
//   DelegatedOp = ProgramApiMapping   central region, constraints, operand ORDER,
//                                     attribute projection (+ vendor literals such
//                                     as the algorithm, via withLiteral)
//               + VendorPrimitive&    one per vendor primitive KIND, written once
//               + OperandBinding[]    per API input/output slot: a chain of shared
//                                     OperandAdapters that validate and transform
//                                     the operand to the vendor's assumptions
//
// One central BoundDelegationExecutor runs every backend: admission folds every
// adapter's admit with the primitive's capability; execution adapts every slot,
// runs the primitive, commits outputs back and releases scratch. No vendor writes
// an executor, a provider or per-op admission code.
namespace sd {
namespace kernelspec {

// Per-call scratch adapters allocate (dense copies, layout permutations); every
// owned array is deleted when the call ends.
class DelegationScratch {
 public:
  DelegationScratch() = default;
  DelegationScratch(const DelegationScratch&) = delete;
  DelegationScratch& operator=(const DelegationScratch&) = delete;
  ~DelegationScratch();
  // Takes ownership of `array` and returns it.
  NDArray* own(NDArray* array);

 private:
  std::vector<NDArray*> _owned;
};

// What an adapter sees when admitting one API slot: the resolved call and every
// API-ordered operand, so a rule may relate one slot to another (sameShapeAs).
struct AdapterQuery {
  const ResolvedProgramCall& call;
  const std::vector<NDArray*>& inputs;   // API order
  const std::vector<NDArray*>& outputs;  // API order
  bool output = false;                   // which list `slot` indexes
  size_t slot = 0;
  NDArray* operand() const { return output ? outputs.at(slot) : inputs.at(slot); }
};

// One reusable validate/transform step for an operand. Adapters are stateless
// and shared (a factory returns a process-lifetime instance); parameters are
// captured at construction.
class OperandAdapter {
 public:
  virtual ~OperandAdapter() = default;
  virtual const char* name() const = 0;
  // "" when this slot's operand can be adapted for this call; otherwise why not.
  // Pure: no allocation, no vendor call.
  virtual std::string admit(const AdapterQuery& query) const { return ""; }
  // The vendor-ready operand: `operand` itself, or scratch owned by `scratch`.
  // For an output, the returned array is what the vendor writes.
  virtual NDArray* adapt(const ResolvedProgramCall& call, NDArray* operand, DelegationScratch& scratch) const {
    return operand;
  }
  // Outputs only, after the primitive ran: write `vendor` back into `real`
  // (no-op when adapt returned `real` itself). `call` is the same resolved
  // call adapt() received -- most adapters derive the crop from vendor/real's
  // shapes alone and ignore it, but one that enlarged an operand
  // asymmetrically (e.g. windowPadAdapter()'s CAUSAL front-pad bake) cannot
  // recover which side moved from shape alone and needs the region back.
  virtual void commit(NDArray* vendor, NDArray* real, const ResolvedProgramCall& call) const {}
  // The resolved-call attributes admit/adapt/commit read through the throwing
  // accessors (callInts/callReals/callText) when bound to an op of `mapping` --
  // the same static contract as VendorPrimitive::attributeReads, checked by the
  // same registration audit (auditDelegatedAttributeReads) for every adapter of
  // every bound slot.
  virtual std::vector<const char*> attributeReads(const ProgramApiMapping& mapping) const { return {}; }
};

// An API slot's adapter chain, applied in order (admit all, adapt in order,
// commit in reverse). Empty: the operand passes through unchanged.
using OperandBinding = std::vector<const OperandAdapter*>;

// The epilogue a CONTRACT_EPILOGUE/1 call carries as its own region
// (ContractRegion.h's eagerContractEpilogueMappings): the members the primitive
// attaches as vendor post-ops to the contraction it runs. Every member belongs to
// the region; none comes from a neighbouring op.
struct DelegatedEpilogue {
  EpilogueDescriptor applied;  // the region's epilogue descriptor
  int members = 0;             // chain members of `applied` (0: a bare contraction)
  NDArray* bias = nullptr;     // API operand 2 when the epilogue binds a bias member
};

// The own epilogue of a resolved call (members == 0 for a call whose region carries
// none). `inputs` are the adapted API operands the primitive's run() receives.
DelegatedEpilogue regionEpilogue(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs);

// One vendor primitive kind (oneDNN softmax/eltwise/binary/pooling/convolution/
// matmul/batch_normalization/...; cuDNN's descriptor families; ACL's function
// classes; Accelerate's vDSP/BNNS calls). Written once per vendor per kind and
// shared by every DelegatedOp that names it. Parameters come only from the
// resolved call's attributes (central projections and the op's literals).
class VendorPrimitive {
 public:
  virtual ~VendorPrimitive() = default;
  virtual const char* name() const = 0;
  // Vendor-wide limits for this call ("" = ok), asked during admission on the
  // API operands before any adapter allocates; the bound adapters' admitted
  // guarantees (dtype after denseAs, rank, layout) hold for what run() receives.
  // Never an op name, never a second pattern match.
  virtual std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                 const std::vector<NDArray*>& outputs) const {
    return "";
  }
  // Runs on adapted operands on the vendor's stream. A built artifact is reused
  // through DelegationArtifactCache keyed by call.fingerprint.
  virtual Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                     const std::vector<NDArray*>& outputs) = 0;
  // The forms the central executor calls. `state` carries what capability() decoded from this
  // same call to its run() (DelegationCallState.h), so a primitive that decodes a region in both
  // overrides these two and reads the region through state.region<...>(call, decoder) in each,
  // decoding it once per call. The defaults ignore the state and call the forms above, so a
  // primitive that decodes nothing, or has not moved to the state, behaves exactly as before. A
  // primitive overriding these keeps a plain run() for a caller without a state, which runs its
  // state form on a fresh DelegationCallState.
  virtual std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                                 const std::vector<NDArray*>& outputs, DelegationCallState& state) const {
    return capability(call, inputs, outputs);
  }
  virtual Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                     const std::vector<NDArray*>& outputs, DelegationCallState& state) {
    return run(call, inputs, outputs);
  }
  // Whether this primitive's built artifact REPLAYS without re-running any host code (ADR-0159
  // item E). false (the default) means run() re-executes in full on every
  // call -- oneDNN/ACL/Accelerate today -- so a value-baked operand's current host value is
  // always read fresh; a changed value between two calls is simply a different cache-key suffix
  // (valueBakedCacheKeySuffix), never a correctness risk. true means a captured artifact (a CUDA
  // graph node, most directly) can be REPLAYED by the backend's own machinery without this
  // primitive's run() ever executing again -- cuDNN/MIOpen's RNN descriptors are the motivating
  // case: cudnnRNNForward's seqLengths are baked into host-side descriptor state at the call that
  // gets captured, and a replay never re-reads call.inputs. The shared admission gate
  // (valueBakedReplayRejection, called centrally from capabilityRejection) uses this to decline a
  // value-baked operand that was not proved stable for the plan's lifetime
  // (SlotOperand::valuesKeyed, via "value_stable_inputs") whenever this is true -- never move
  // this check into a per-vendor capability() override, or a different vendor's future POW/CLAMP
  // primitive would have to remember to repeat it.
  virtual bool replaysWithoutHostRerun() const { return false; }
  // The resolved-call attributes this primitive (and every shared decoder it calls --
  // decodeOfferedActivation, decodeNormRegion, decodeDenseRecurrenceRegion, ...) reads
  // UNCONDITIONALLY when serving `mapping`: every name it passes to callInts/callReals/callText,
  // which throw when the name is absent. Registration (auditDelegatedAttributeReads) checks each
  // name against what the mapping provides -- a projection target, a literal, or a constraint
  // name (ResolvedProgramCall::constraints) -- and records DELEGATION_CALL_ATTRIBUTE_UNPROVIDED
  // for every name it does not, so a read the mapping can never satisfy is a registration ISSUE
  // instead of a run-time throw on the first real call. Conditional reads (callAttribute, which
  // returns nullptr when absent; the positional facts clamp_bound_inputs / value_baked_inputs /
  // value_stable_inputs that only some calls carry) are not listed. Keyed on the mapping, not
  // fixed per primitive, because one primitive may serve several semantics with different reads.
  virtual std::vector<const char*> attributeReads(const ProgramApiMapping& mapping) const { return {}; }
};

// The base of a primitive that decodes its region through the call's DelegationCallState. It
// implements capability() and run() in their state forms only; the plain forms are final here and
// run the state forms on a fresh state, so a caller without a state still gets the full check (a
// plain capability() can never fall through to VendorPrimitive's admit-everything default) and one
// decode.
class StatefulVendorPrimitive : public VendorPrimitive {
 public:
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const final {
    DelegationCallState state;
    return capability(call, inputs, outputs, state);
  }
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs) final {
    DelegationCallState state;
    return run(call, inputs, outputs, state);
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, DelegationCallState& state) const override = 0;
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, DelegationCallState& state) override = 0;
};

// One op a backend provides.
struct DelegatedOp {
  ProgramApiMapping mapping;
  VendorPrimitive* primitive = nullptr;
  // One binding per API input / output slot (mapping.operands / mapping.results).
  // A shorter list leaves the remaining slots unadapted.
  std::vector<OperandBinding> inputs;
  std::vector<OperandBinding> outputs;
  // CONTRACT_EPILOGUE/1 ops only: the epilogue families the primitive fuses into its own
  // contraction -- the profile ContractRegion.h's eagerContractEpilogueMappings generated the
  // op's rows from. The central admission declines a call unless this profile admits every
  // member of the region's own epilogue; registration rejects a CONTRACT_EPILOGUE/1 op that
  // names none. The primitive reads the epilogue it applies with regionEpilogue().
  const EpilogueConsumerProfile* epilogue = nullptr;
};

DelegatedOp delegate(ProgramApiMapping mapping, VendorPrimitive& primitive,
                     std::vector<OperandBinding> inputs = {}, std::vector<OperandBinding> outputs = {});

// Every slot (inputs and outputs) gets `binding`.
DelegatedOp delegateUniform(ProgramApiMapping mapping, VendorPrimitive& primitive, const OperandBinding& binding);

// withLiteral, the resolved-call attribute accessors (callAttribute/callInts/callReals/callText) and
// the value decodes (decodeOfferedActivation(Region), isValueBakedInput, valueBakedReplayRejection,
// decodeContractPresentation, decodeWindowPoolKind): ProgramCallAttributes.h (ADR-0192).

// Registers every op of one backend: one DerivedDelegationHelper per canonical
// row a mapping resolves, all run by the central BoundDelegationExecutor.
// DelegatedOps sharing (api, entry) must name the same primitive and bindings
// (they differ only in constraints such as storage type); a mismatch throws at
// registration. Call from a deferred helper provider, or use
// registerDelegationBackendProvider.
void registerDelegationBackend(samediff::Engine engine, const DeviceProfile& device, std::vector<DelegatedOp> ops);

// The static half of the attribute contract, run by registerDelegationBackend: for every op,
// each name in op.primitive->attributeReads(op.mapping) -- and in every bound adapter's
// attributeReads(op.mapping), over op.inputs and op.outputs -- that op.mapping neither projects
// (mapping.attributes target, literals included) nor constrains (mapping.constraints) is
// recorded as a DELEGATION_CALL_ATTRIBUTE_UNPROVIDED registration defect
// (delegationRegistrationDefects()).
void auditDelegatedAttributeReads(const DeviceProfile& device, const std::vector<DelegatedOp>& ops);

// Registers a deferred provider (MAPPED_DELEGATION phase) that builds the device
// profile and op list on first helper lookup and calls registerDelegationBackend.
// Use at namespace scope:
//   [[maybe_unused]] const bool registered = registerDelegationBackendProvider(
//       "oneDNN", samediff::Engine::ENGINE_ONEDNN, &oneDnnDevice, &oneDnnOps);
bool registerDelegationBackendProvider(const char* name, samediff::Engine engine, DeviceProfile (*device)(),
                                       std::vector<DelegatedOp> (*ops)());

// What a resolved call's fingerprint does not carry about the region's own attached epilogue
// (DelegationArtifactCache::getOrBuild's `suffix`): the member count and whether a bias operand is
// bound. Every vendor caching a built artifact keyed on more than the bare call must fold in EVERY
// one of these fields -- a key that renders only `epilogue.applied`'s text collides whenever two
// calls share that descriptor's text but differ in how many chain members are attached or whether
// a bias operand is bound, silently reusing a stale artifact built for the other call.
std::string epilogueCacheKey(const DelegatedEpilogue& epilogue);

// The region's own epilogue members are not optional: a primitive that applied fewer members
// than the region carries is a defect, thrown here with the primitive's own name.
void requireRegionEpilogueApplied(const VendorPrimitive& primitive, const DelegatedEpilogue& epilogue, int applied);

// Whether a value-baked operand (an index `valueBakedCacheKeySuffix`/`resolveValueBakedClamp`
// would read the host VALUE of, per the SAME "broadcast" SINGLE_ELEMENT / "clamp_bound_inputs" /
// "value_baked_inputs" attributes they read) may be read on the host for every such index in
// `call`, without any device -> host sync: ConstantSourceInput.h's `hostCurrentValues`, the same
// no-sync host-currency test the plan-time constant-source rule applies. "" when every
// value-baked operand's host copy is current (or the operand is empty, which neither function
// reads bits from); the rejection reason naming the first that is not, otherwise. A
// device-resident runtime operand (host copy stale or absent -- e.g. produced upstream on a
// CUDA/MIOpen device and never synced) must be rejected here, in capability(), BEFORE
// appendValueBakedBits/resolveValueBakedClamp ever run: those two never sync, so on a device
// backend an operand that fails this check would otherwise be read as whatever stale (or absent)
// bits its host buffer happens to hold.
std::string valueBakedDeviceResidentRejection(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs);

// ── Shared adapter library (vendor-neutral) ──────────────────────────────────
// Vendor-specific adapters (oneDNN operand admission, ACL tensor import, ...)
// live with their vendor and follow the same interface.
const OperandAdapter* nonEmpty();
const OperandAdapter* rankIn(std::initializer_list<int> ranks);
const OperandAdapter* rankAtMost(int rank);
const OperandAdapter* storageIn(std::initializer_list<DataType> types);
// Same shape (and order-independent extents) as API input `inputSlot`.
const OperandAdapter* sameShapeAs(size_t inputSlot);
// No zero or negative stride (a broadcast view or a reversed view).
const OperandAdapter* positiveStrides();
// Length equals API input 0's extent along the resolved "axes" attribute's single axis.
const OperandAdapter* perChannel();
// A dense C-ordered array of `type`: the operand itself when it already is one,
// otherwise a scratch copy (inputs) / scratch target written back on commit (outputs).
const OperandAdapter* denseAs(DataType type);
// A dense C-ordered array of the operand's own type.
const OperandAdapter* denseC();
// LAYOUT/1 (ADR-0159, the SmolDocling patch-embed
// regression): REJECTS a non-dense (non C- or F-contiguous) operand instead of
// silently materializing one. transpose.cpp's oneDNN reorder path mis-handled a
// non-contiguous permuted VIEW ([768,3,16,16] permuted to [16,16,3,768]) and
// produced 0.00411987 where the correct value is 0.01147461, corrupting the CPU
// vision-encoder patch-embedding weight; the existing fix bypassed oneDNN
// entirely for every call. This is the central, reusable form of that bypass
// for any vendor primitive whose reorder cannot be trusted on arbitrary
// strides: bind it to the operand slot and a non-dense call declines centrally
// (capabilityRejection / admission), falling back to the generic/native op,
// before the vendor primitive ever runs. A vendor whose primitive CAN tolerate
// an arbitrary-stride operand by first materializing a correct dense copy
// (split.cpp's existing dup('c')-before-reorder fix) should bind denseAs()/
// denseC() instead -- that silently densifies rather than declining, which is
// only safe when the vendor's own reorder is proven correct on the result.
const OperandAdapter* denseInDeclaredOrder();
// Buffer-alias safety of a vendor primitive that reads `x` and writes `z` in one linear pass (element i of
// both at linear index i): one dtype, one shape, one order, both packed (dimensions/strides, never ews()),
// and buffers that do not overlap. Memory safety only -- never a value or domain check (ADR-0201 Decision 4).
bool packedOperandsDisjoint(NDArray* x, NDArray* z);
// packedOperandsDisjoint, also admitting the exact in-place alias (x and z on one buffer with one packed
// layout); a partial overlap never passes.
bool packedOperandsDisjointOrIdentical(NDArray* x, NDArray* z);
// Rank-1 view of a dense operand (per-channel parameters stored as [1, C], [C, 1], ...).
const OperandAdapter* flatVector();
// CONTRACT operands: when the resolved "transpose" attribute's entry
// `transposeIndex` (0 left, 1 right) is set, a view with the last two axes
// swapped (no copy; strides permuted), so the primitive always sees the logical
// [..., M, K] / [..., K, N] presentation. Follow with denseC() for a vendor that
// needs dense operands. Runs after the central contractPresentation fold.
const OperandAdapter* transposedLastTwo(size_t transposeIndex);

// CONVOLUTION/1's shared asymmetric-pad bake (ADR-0159, coordinator-named
// WindowPadAdapter): generalizes cuDNN's own checkConv2dCUDNNPadAsymmetric (cudnnUtils.h/.cu,
// 2D/3D-specific, hand-written) and the equivalent asymmetric-SAME-remainder case MIOpen's
// hand-written conv2d.cpp/conv3d.cpp also bake by hand -- every vendor's own convolution
// descriptor accepts exactly ONE symmetric pad value per spatial axis (WindowRegion::padsBegin),
// so a call whose resolved padsEnd exceeds padsBegin (the common odd-total SAME remainder,
// which this codebase's pad resolution always places on the trailing side) cannot run as-is.
// This bakes that trailing remainder into a zero-initialized, front-aligned dense scratch copy
// of the DATA operand so the vendor can run as if the call were symmetric (pad = padsBegin on
// both sides); binds to the data-input role and, for a backward row, the matching
// data-GRADIENT OUTPUT role -- the output commit crops the vendor's enlarged write back to
// `real`'s own (unenlarged) extents, derivable from `vendor`/`real`'s shapes alone (no stored
// per-call state), the same way every other adapter's commit() avoids needing call context.
// Deliberately narrower than CAUSAL (padsBegin > padsEnd: the ENTIRE kernel-minus-one extent
// pads the front, not a one-element trailing remainder) -- admit() declines that case so the
// row falls back to native rather than silently baking the wrong side; CAUSAL stays served only
// by the hand files' own miopenCausalPrePad / checkConv2dCUDNNPadCausal, which this adapter does
// not reimplement. Never bind this to the WEIGHT or BIAS role -- see denseWeights() below for
// the weight-layout analog.
const OperandAdapter* windowPadAdapter();

// CONVOLUTION/1's shared weight-layout bake (ADR-0159): RowDispatch.h's
// own `windowWeights()` already states the permutation into a vendor's canonical weight order
// (OIX/IOX, or a grouped row's [mC, iC] swap) -- MIOpen already consumes that permutation
// directly as its own `weightsOrder` API parameter with no physical copy (miopenPrimitives.cpp),
// and oneDNN reads it as memory-descriptor STRIDES with no physical copy either
// (onednnConvolution.cpp) -- but a vendor whose API demands an ALREADY DENSE buffer in its own
// canonical order, with no strided-read escape hatch (cuDNN's cudnnSetFilterNdDescriptor; MPS's
// own hand repack, mps_conv.mm), has no such option. This is the one shared place that bakes
// `windowWeights()`'s permutation into a genuinely dense scratch copy -- a permuted view,
// densified -- generalizing ACL's own hand-rolled NEPermute-into-a-second-tensor loop
// (aclPrimitives.cpp) to any vendor/rank/spatial/grouped combination `windowWeights()` itself
// already resolves centrally. Read-only: binds ONLY to a weight INPUT role. A weight-GRADIENT
// OUTPUT role (backward conv's gradW) is NOT covered -- round-tripping its permutation on
// commit() would need the call's own region, which OperandAdapter::commit(vendor, real) does not
// carry (unlike adapt(), which is given the call) and a shared, stateless adapter instance
// cannot cache per-call -- so a vendor primitive that also needs gradW in a non-canonical layout
// must keep declining that case itself (as CudnnConvolutionPrimitive::capability() still does).
const OperandAdapter* denseWeights(bool grouped);

// A contraction operand (role 0 left, 1 right, 2 output) reshaped to the
// region's contract_presentation fold ({b, rows, cols}; b = 1 for an operand
// shared across the batch). Applied by the central executor ahead of every
// binding whenever the call carries the attribute; no backend binds it.
const OperandAdapter* contractPresentation(size_t role);

// A value-baked operand's host VALUE, not just its shape/dtype, is what a cached vendor
// artifact's immutable descriptor fields capture (dnnl's eltwise beta, cuDNN's
// activation alpha/beta, ACL's activation info -- any vendor whose "build a primitive for
// this call" step reads an operand's content, not merely its shape/stride/dtype). This is
// common across every vendor in this tree, not oneDNN-specific: a scalar exponent/alpha/beta
// read from a tensor is not a call-structural fact the way a tArg/iArg or a registration-time
// literal is -- `call.fingerprint` identifies neither (ADR-0159). The SAME
// `ResolvedProgramCall` (same shapes, same dtypes, same every other attribute) can carry a
// DIFFERENT value on every invocation, so DelegationArtifactCache::getOrBuild's call-keyed
// cache would silently reuse a primitive built for an earlier, different value unless that
// value is folded into the `suffix` argument every other "extra key beyond the bare call" use
// in this tree already relies on (matmul's epilogue key).
//
// ELEMENTWISE_BINARY/1 already classifies which operand is value-baked: a SINGLE_ELEMENT
// placement (ElementwiseBinaryRegion.h's ElementwisePlacement; "every axis reads the one same
// element") IS exactly the shape of a scalar exponent/alpha/beta broadcast over the whole
// output, and that placement is already a central fact of the resolved call -- the "broadcast"
// attribute `binaryElementwiseMapping`/`decodeElementwiseBinaryRegion` both read and write.
// This reads that SAME attribute (never a new field on ResolvedProgramCall/
// ProgramTensorDescriptor, which graph/kernelspec/KernelTemplates.h alone owns) to find which
// operand(s) are value-baked for the resolved call's own region, then appends their exact host
// bits (memcpy of the element's own storage width, zero-extended -- never a lossy cast through
// `double`, so an INT64/UINT64 value or a NaN payload still distinguishes two calls the same
// way two different bit patterns always would) to a cache-key suffix.
//
// A second, independent consumer marks value-baked operands the same way, for a DIFFERENT
// region: RowDispatch.cpp's MAP/ELEMENTWISE-1 case appends "clamp_bound_inputs" (two
// result.inputs indices, -1 when that bound is an ordinary tArg literal already folded into
// EpilogueDescriptor::clampLow/clampHigh) when EpilogueDescriptor::clampLowInput/clampHighInput
// names a real tensor operand (clipbyvalue's dynamic min/max) rather than a compile-time
// constant -- this reads that attribute too, by the same result.inputs index convention.
//
// A third, generic attribute, "value_baked_inputs" (ADR-0159 item E),
// covers every region with no shape-derived ("broadcast") or epilogue-derived
// ("clamp_bound_inputs") signal of its own: a plain list of API input indices the PLAN-TIME
// constant-source rule already proved frozen (RowDispatch.cpp's DENSE_RECURRENCE case is the
// first user, for lstmLayer/gru's optional seqLen operand).
//
// Returns "" when the call carries none of the three attributes, or no named operand is value-baked, so a
// caller can always pass the result to `DelegationArtifactCache::getOrBuild` unconditionally --
// an empty suffix is this cache's own "no suffix" case.
std::string valueBakedCacheKeySuffix(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs);

// Resolves a CLAMP whose bound(s) are value-baked inputs (clampLowInput/
// clampHighInput >= 0, indices into the call's `inputs`): reads each scalar
// bound, then applies the check classification could not make without the
// values -- lo <= hi (an inverted or NaN pair is no clamp; [0, 0] is one). On
// success `clamp` holds both values and no input index, so any literal-bound
// CLAMP consumer takes it unchanged; otherwise returns why the call declines.
std::string resolveValueBakedClamp(const std::vector<NDArray*>& inputs, EpilogueDescriptor& clamp);

// ── Built-artifact reuse ─────────────────────────────────────────────────────
// Bounded per-thread cache of built vendor artifacts keyed by the resolved
// call's fingerprint (complete mapping + values + device), plus an optional
// suffix for what the fingerprint does not carry (e.g. the value-baked operand
// bits valueBakedCacheKeySuffix reads). Artifacts never hold buffer addresses:
// operands are rebound on every run (ADR-0155 Section 5). A cache is a member
// of a process-wide VendorPrimitive that every thread executes, so its entries
// live in thread-local storage keyed by the cache instance: no lock on the hot
// path, and no thread can evict an artifact another thread is running.
//
// `build` either returns the artifact by value (a value-type artifact: oneDNN
// descriptors and primitives, cuDNN handles) or takes `Artifact&` and fills it
// in place. An artifact whose configured vendor objects point at its own
// members (ACL functions configured with &artifact.tensor) must use the
// in-place form: the artifact is default-constructed at its final address (an
// unordered_map node, which never moves) before `build` runs, so those
// pointers stay valid for the entry's lifetime. Returning such an artifact by
// value would move it after configure() captured the old addresses.
template <typename Artifact>
class DelegationArtifactCache {
 public:
  explicit DelegationArtifactCache(size_t capacity = 256) : _capacity(capacity) {}

  template <typename Build>
  Artifact& getOrBuild(const ResolvedProgramCall& call, Build&& build) {
    return getOrBuild(call, std::string(), std::forward<Build>(build));
  }

  template <typename Build>
  Artifact& getOrBuild(const ResolvedProgramCall& call, const std::string& suffix, Build&& build) {
    State& state = threadState()[this];
    if (suffix.empty()) {
      auto found = state.entries.find(call.fingerprint);
      if (found != state.entries.end()) {
        if (found->second.second != state.order.begin()) {
          state.order.splice(state.order.begin(), state.order, found->second.second);
        }
        return found->second.first;
      }
    }
    const std::string key = suffix.empty() ? call.fingerprint : call.fingerprint + '\n' + suffix;
    if (!suffix.empty()) {
      auto found = state.entries.find(key);
      if (found != state.entries.end()) {
        if (found->second.second != state.order.begin()) {
          state.order.splice(state.order.begin(), state.order, found->second.second);
        }
        return found->second.first;
      }
    }
    if (state.entries.size() >= _capacity && !state.order.empty()) {
      state.entries.erase(state.order.back());
      state.order.pop_back();
    }
    state.order.push_front(key);
    try {
      if constexpr (std::is_invocable_v<Build&, Artifact&>) {
        auto inserted = state.entries.emplace(
            std::piecewise_construct, std::forward_as_tuple(key),
            std::forward_as_tuple(std::piecewise_construct, std::forward_as_tuple(),
                                  std::forward_as_tuple(state.order.begin())));
        try {
          build(inserted.first->second.first);
        } catch (...) {
          state.entries.erase(inserted.first);
          throw;
        }
        return inserted.first->second.first;
      } else {
        auto inserted = state.entries.emplace(key, std::make_pair(build(), state.order.begin()));
        return inserted.first->second.first;
      }
    } catch (...) {
      // A failed build leaves no entry, so it must leave no LRU key either.
      state.order.pop_front();
      throw;
    }
  }

 private:
  struct State {
    std::list<std::string> order;
    std::unordered_map<std::string, std::pair<Artifact, std::list<std::string>::iterator>> entries;
  };
  static std::unordered_map<const DelegationArtifactCache*, State>& threadState() {
    static thread_local std::unordered_map<const DelegationArtifactCache*, State> states;
    return states;
  }

  size_t _capacity;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DELEGATIONBACKEND_H
