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

#ifndef LIBND4J_GRAPH_REFERENCE_DELEGATIONVALUESWEEP_H
#define LIBND4J_GRAPH_REFERENCE_DELEGATIONVALUESWEEP_H

// The vendor-helper value sweep: every platform helper registered for a canonical row, on every
// helper engine of this artifact, run against the row's own native kernel on the same inputs.
//
// The registration check (DerivedDelegationHelper.h's delegationRegistrationDefects) asks a helper
// whether it takes the row's sample; it never runs the vendor primitive, so a helper that takes a
// call and writes different values was found only by a test written for that one op. This sweep
// runs the call. Its cases are not listed anywhere: they are the registered helpers themselves,
// each at every dtype native admits for its row, every sample shape the reference harness builds
// (ReferenceSampleInstance.h's referenceSampleVariants: the probe, the one-element and the odd
// extents, and for a binary row a broadcast and a one-element operand), a convolution's optional bias, and three
// value classes per shape (DelegationValueClass below). Those cells type every operand from one
// dtype. For each dtype at which the helper ran one, the probe sample is also run with one input
// at a time retyped to every other type the op's descriptor admits there and native accepts
// (OperandTypeSample.h's operand retyping): unsigned data over signed weights, indices of another
// width.
//
// A cell runs twice through DeclarableOp::execute, the path a caller takes: once with every helper
// engine disabled (libnd4j's own kernel), once with only the helper's engine enabled. The two
// results are compared element by element.
//
// A LEGACY-identity row's helper (PlatformHelperLegacy.h, registered by family, opNum and engine)
// is swept the same way through the legacy op of its (family, opNum), whose executioner entry
// holds the helper hook. That hook builds the Context the helper answers isUsable on, so such a
// cell has no separate usability question: a run with the engine enabled that no helper took is
// DECLINED.

#include <array/NDArray.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandTypeSample.h>
#include <graph/kernelspec/VendorEdgeFacts.h>

#include <functional>
#include <set>
#include <string>
#include <vector>

namespace sd {
namespace graph {
struct NativeSlot;
}  // namespace graph
namespace kernelspec {
struct RowSampleInstance;
struct ProbeExtents;

// buildRowSampleInstance (ReferenceSampleInstance.h) with input `operandType.operand` typed
// `operandType.type`: the instance describeRowSampleWithOperandType describes, kept. True when
// native accepts the call (its shape function, and the op descriptor's checks on the call's real
// input and output types). Defined in impl/RowDispatchDescribe.cpp.
bool buildRowSampleInstanceWithOperandType(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                           const ProbeExtents& extents, const OperandTypeOverride& operandType,
                                           RowSampleInstance& instance);

// The data a sample's inputs hold, written after the row's declared operand values and before
// native's shape function sizes the outputs. An op whose output shape reads its input values
// (unique, unique_with_counts, listdiff: OP_TRAIT_DATA_DEPENDENT) is then sized for the data it
// runs on; sized from the builder's zero-filled operands it was not, and native's own execute
// rejected the preallocated output once the data changed.
using SampleInputFill = std::function<void(const std::vector<NDArray*>& inputs)>;

// buildRowSampleInstance, or buildRowSampleInstanceWithOperandType when `operandType` is given,
// with `fill` writing the inputs' data before native's shape function runs. True when native
// accepts the call. Defined in impl/RowDispatchDescribe.cpp.
bool buildFilledRowSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                  const ProbeExtents& extents, const OperandTypeOverride* operandType,
                                  const SampleInputFill& fill, RowSampleInstance& instance);

// A convolution row's sample with its optional bias bound (DerivedDelegationHelper.cpp's
// registration variant): `inputs` / `outputs` gain the bias and, for a gradient row, its gradient;
// the arrays it allocates are returned in `owned` for the caller to delete. False when `row` has
// no such operand.
bool delegationSampleBiasVariant(const KernelSpec& row, const graph::NativeSlot& slot, std::vector<NDArray*>& inputs,
                                 std::vector<NDArray*>& outputs, std::vector<NDArray*>& owned);

// The calling thread's derived-helper admission declines (recordDelegationDecline,
// DerivedDelegationHelper.h), written to `reason` for the lifetime of the scope: the latest decline
// replaces what `reason` held. The registration census's per-dtype probes and the sweep's cells ask
// a helper whether it takes a call and state why it does not; neither is a production decline, and
// both run under KernelSpecCensusProbeScope, which keeps the decline out of delegationLastDeclines.
// A hand-written PLATFORM_CHECK records no decline, so `reason` then stays as the caller left it.
// Nestable: the enclosing capture resumes when this one ends. Defined in
// impl/DerivedDelegationHelper.cpp.
class DelegationDeclineCapture {
 public:
  explicit DelegationDeclineCapture(std::string& reason);
  ~DelegationDeclineCapture();
  DelegationDeclineCapture(const DelegationDeclineCapture&) = delete;
  DelegationDeclineCapture& operator=(const DelegationDeclineCapture&) = delete;

 private:
  std::string* _previous;
};

// What a derived-delegation helper's admission resolved (resolveDelegationCall,
// DerivedDelegationHelper.cpp), for a call its executor's capability check passed. The resolution
// is built with SOURCE_PLACEHOLDER operands so an executor may cache the artifact across calls
// under `fingerprint`: its description must read the values of declared controls only, and two
// calls that differ only in their data must resolve the same fingerprint, unless the call carries
// an ADR-0159 value-baked operand, which keys the artifact on that value by design.
struct DelegationResolution {
  bool captured = false;
  // ResolvedProgramCall::fingerprint: the mapping, the values the call bound and the device.
  std::string fingerprint;
  // Inputs the description holds values of (SlotOperand::valuesKnown).
  int describedValues = 0;
  // Inputs the op's descriptor declares shape-value controls (usesInputValuesForShape).
  int declaredControls = 0;
  // valueBakedCacheKeySuffix is non-empty: the artifact is keyed by an operand's value.
  bool valueBaked = false;
  // The resolved mapping declares the vendor's transcendental accuracy (ResolvedProgramCall::
  // approximateTranscendental): the cell is held to that, not to native's bits.
  bool approximateTranscendental = false;
  // The resolved mapping's declared vendor edges (ResolvedProgramCall::vendorEdges, VendorEdgeFacts.h): every
  // element one of them accepts is the vendor's declared value, and the rest are compared as before.
  std::vector<VendorEdgeFact> vendorEdges;
};

// The calling thread's latest DelegationResolution, written to `resolution` for the lifetime of
// the scope. The value sweep holds one around the call a cell runs with the helper's engine
// enabled. Nestable: the enclosing capture resumes when this one ends. Defined in
// impl/DerivedDelegationHelper.cpp.
class DelegationResolutionCapture {
 public:
  explicit DelegationResolutionCapture(DelegationResolution& resolution);
  ~DelegationResolutionCapture();
  DelegationResolutionCapture(const DelegationResolutionCapture&) = delete;
  DelegationResolutionCapture& operator=(const DelegationResolutionCapture&) = delete;

 private:
  DelegationResolution* _previous;
};

// What runDerivedDelegationOnRow did with one call.
struct TransientDelegationRun {
  // "" when the executor ran the call; otherwise the stage and why: NOT_REGISTERED (no derived registration of
  // that row on that device), DECLINED (the identity, arity, mapping resolution or the executor's capability
  // check), FAILED (a non-OK status) or THREW.
  std::string failure;
  // The device registers no mapping of the resolved call's semantic at the call's storage type (a vendor that
  // computes no HALF / BFLOAT16 on this ISA): `failure` names it, and it is the device's fact, not a defect.
  bool notComputed = false;
  // The resolved mapping's vendor api and entry (empty when resolution stopped before a mapping).
  std::string api;
  std::string entry;
  // epilogueDescriptorText of the resolved call's own CONTRACT_EPILOGUE/1 epilogue (decodeContractEpilogue):
  // what the executor received as the region's members. Empty for a call whose region carries none.
  std::string epilogue;
};

// `row` -- an UNREGISTERED variant of the registered row `registeredRow` with the same ABI, dispatched by
// pointer (EagerIdentity::resolvedRow, TransientElementwiseRow.h) -- run over `inputs` / `outputs` with `slot`'s
// arguments through the derived delegation of `device` (DeviceProfile::engine, e.g. "oneDNN") registered for
// `registeredRow`: the SAME resolveDelegationCall -> executor capability check -> executeWithCompletions stack a
// real eager call takes, without the op-level helper lookup a transient row has no entry in. `row` must outlive
// the process (the dispatch caches key on its address). The producer of a call no registered row produces
// (formatDelegationEpilogueProbeReport below); never called on an execution path. Defined in
// impl/DerivedDelegationHelper.cpp.
TransientDelegationRun runDerivedDelegationOnRow(const std::string& device, const std::string& registeredRow,
                                                 const KernelSpec& row, const graph::NativeSlot& slot,
                                                 const std::vector<NDArray*>& inputs,
                                                 const std::vector<NDArray*>& outputs);

namespace reference {

// What a sample's data operands hold.
//   VALUES    buildReferenceSampleInstance's own fill: fractions in [-2, 2), integers in [-4, 4].
//   RANGE     the ends of the storage type. An integer operand of at most 16 bits cycles through
//             its maximum, minimum and their neighbours, a wider one through the 16-bit ends (so a
//             product still fits the type); a floating operand keeps VALUES' data with the largest
//             finite values, the smallest subnormals and both zeros placed through it.
//   NONFINITE VALUES' data with NaN and both infinities placed through it. Floating operands only.
//   EDGES     the row's declared edge values (KernelSpec::operandEdges) over each operand that
//             declares them at its storage type, element j = values[(j + phase) % n]; the other
//             operands keep VALUES' data. Nothing changes for a row that declares none there.
enum class DelegationValueClass : uint8_t { VALUES = 0, RANGE, NONFINITE, EDGES };

const char* delegationValueClassName(DelegationValueClass valueClass);

// buildReferenceSampleInstance (ReferenceSampleInstance.h) over
// buildRowSampleInstanceWithOperandType: the same deterministic data, the retyped operand's at its
// own type. True when native accepts the call.
bool buildReferenceSampleInstanceWithOperandType(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                                 const ProbeExtents& extents,
                                                 const OperandTypeOverride& operandType,
                                                 RowSampleInstance& instance);

// buildReferenceSampleInstance, or buildReferenceSampleInstanceWithOperandType when
// `operandType` is given, whose data operands (the ones buildReferenceSampleInstance fills) hold
// `valueClass`'s data before native's shape function sizes the outputs; declared values and index
// operands are left as built. `changed` receives whether the class changes any data operand
// (always true for VALUES; false for NONFINITE without a floating data operand), so the caller does
// not repeat a cell it already ran. True when native accepts the call.
bool buildReferenceSampleInstanceForValueClass(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                               const ProbeExtents& extents, const OperandTypeOverride* operandType,
                                               DelegationValueClass valueClass, bool& changed,
                                               RowSampleInstance& instance);

// `instance`'s op over `inputs` into `outputs` through DeclarableOp::execute, exactly as
// runReferenceNative runs it, with platform helpers allowed or not. `helperRan` (optional)
// receives whether a platform helper took the call or a call nested in it. False, with `error`
// set, when the op threw or returned a non-OK status.
bool runReferenceSample(const RowSampleInstance& instance, const std::vector<NDArray*>& inputs,
                        const std::vector<NDArray*>& outputs, bool helpersAllowed, bool* helperRan,
                        std::string& error);

// DELEGATION_VALUE <engine> <row> <dtype> <variant> <values> <verdict> <detail>
//   one line per cell whose verdict is ROUNDING or one of the defects below (a defect's detail
//   ends with " | call: in <dtype>[shape]...; out ...; iArgs=[...] tArgs=[...] bArgs=[...]", the
//   call to rebuild by hand); <variant> is the
//   sample shape's name, +bias with the optional bias bound, /input<i>=<DTYPE> with one input
//   retyped, /output<k>=<DTYPE> with one output stored in another type the op descriptor admits
//   there (a cell only where native writes that type), /defaults with none of the row's tArgs
//   bound (every declared scalar optional: the call that passes no scalar, and for a legacy row
//   the only call the executioner's hook offers a helper), +approximate for a cell the helper
//   took only under the approximate-transcendental permission;
// DELEGATION_VALUE_ROW <engine> <row> cells=<n> ran=<n> permission=<n> <verdict>=<n>...
//   one line per registered (engine, row); permission: the cells, of `cells`, the helper took
//   only under the approximate-transcendental permission;
// DELEGATION_VALUE_UNREACHED <engine> <row> cells=<n> dtypes=<a,b,...> <reason>
//   for a row whose helper ran in no cell, one line per distinct reason its helper gave for
//   declining ("(the helper states no reason)" for a hand-written check that records none);
// DELEGATION_VALUE_DECLINES <engine> cells=<n> rows=<n> <reason>
//   every distinct decline reason on the engine, with the cells and rows it accounts for;
// DELEGATION_VALUE_TOTALS <engine> <verdict> <count>, and one
// DELEGATION_VALUE_SWEEP helpers=<n> cells=<n> ran=<n> retyped=<n> permission=<n> millis=<n> line
// (retyped: the cells with one input or one output retyped, of `cells`; permission: as on the row
// lines).
//
// Every cell runs under the default numerics permissions (NumericsPermission.h), whatever the
// process holds. A cell the helper declines is run once more under the approximate-transcendental
// permission: a helper registered as an approximation of native's libm (a vendor exp, erf, gelu,
// ...) takes no call without it and would otherwise never be compared. A cell the helper then
// takes is reported as that run, its variant marked +approximate; every other one stays the
// decline it was, with the reason given under the default permissions.
//
// Parity is bit-exact (ADR-0184, decision 5). Two declared cases keep an allowance and no other row has one: a
// vendor GEMM's own K order (a MATMUL row, a CONVOLUTION row whose expansion is a contraction) and a leaf of the
// declared transcendental class (declaredApproximateLeaves, the delegate reading). Every other row, a reduction
// and a normalization included, owes native's own bits.
//
// The allowance of a contraction is the worst-case reassociation envelope of its own K fold
// (ContractionUlpBounds.h contractionCeilingUlp: an eager helper's contraction order is always VENDOR, so it never
// owes native its bits), relative to the call's magnitude M: the same call evaluated by native in DOUBLE over the
// absolute values of its operands. No per-engine figure is declared or measured.
//
// Verdicts of a cell the helper ran:
//   EXACT            every output element has native's bits (two NaNs are equal).
//   BOUNDED          floating outputs of a row that reaches a declared transcendental leaf and is no contraction
//                    differ by at most NumericsPermission.h's not-significant bound.
//   ROUNDING         floating outputs of a contraction row differ, with every element of one value class, by no
//                    more than the worst-case envelope of its own K fold (contractionCeilingUlp); the detail
//                    states the largest distance seen, in units of the dtype's unit in the last place times M.
//                    Also a contraction row whose results differ in value class only where the helper holds
//                    the DOUBLE evaluation rounded to storage and native does not (native rounds to zero
//                    where DOUBLE gives the smallest subnormal).
//   OVERFLOW_ORDER   outputs of a contraction row differ in value class, and at every such element the DOUBLE
//                    evaluation is finite while a side is not: an intermediate sum overflowed under one order
//                    of addition and not the other (operands at the ends of the storage type). The detail
//                    states both sides and the DOUBLE value. Reported, not a defect; with a DOUBLE output
//                    there is no wider evaluation and the cell stays a MISMATCH.
//   APPROXIMATE      a +approximate cell of a row that reaches a declared transcendental leaf and is no
//                    contraction differs by more than the bound, with every element of one value class: the
//                    distance the permission admits. The detail states the distance in units in the last
//                    place and where. Reported, not a defect.
//   MISMATCH         anything else: an integer or BOOL element differs, a floating output differs on a row
//                    that is neither a contraction nor reaches a declared leaf, a value class differs (NaN,
//                    an infinity, a zero or its sign against a finite nonzero value) on a row that is no
//                    contraction, a row with a declared leaf differs beyond the bound without the
//                    permission, a contraction result is farther from native's than the worst-case envelope of
//                    its own K fold, or the output types or sizes differ.
//   HELPER_THREW     the call threw or failed with the helper enabled and ran natively.
//   INPUT_MODIFIED   the helper wrote to an input.
//   ADMITTED_NOT_RUN the helper answered usable and DeclarableOp::execute did not run it.
// Verdicts of a cell without a comparison:
//   DECLINED         the helper does not take this call; native serves it.
//   NATIVE_REJECTS   native itself rejects the sample (not a call).
//   SAMPLE_INVALID   the sample cannot be built at this dtype / shape.
// A row whose helper ran in no cell is reported UNREACHED on its DELEGATION_VALUE_ROW line.
//
// `rows` selects the rows swept, by registered row name; empty sweeps every row that has a helper.
// A name that is no registered row throws: a misspelt selection must not read as a clean sweep.
//
// The sweep executes vendor primitives, so it is its own entry (NativeOpsDsp.h's
// kernelSpecDelegationValueSweepReport) and no part of the catalog or registration reports, which
// every process reads before a test batch. It changes the process's disabled-helper-engine set
// and its approximate-transcendental permission while it runs and restores both; it is a
// diagnostic entry, never called on an execution path or beside one.
std::string formatDelegationValueSweepReport(const std::set<std::string>& rows);

// The CONTRACT_EPILOGUE/1 producer (ADR-0159, fuse-only-if-exact). No registered row's matmul region carries an
// activation member of its own (batched_gemm's is LINEAR, xw_plus_b's and fused_attention_projection's BIAS) and a
// delegation backend receives no cross-region DSP epilogue, so a vendor's matmul-plus-activation path is otherwise
// unreachable. This builds xw_plus_b's region with `activationRow`'s own body applied to its stored result --
// activation(storageRound(storageRound(acc) + bias)), the body copied node for node (copyExprNode) with every
// scalar parameter bound to the value the activation row's own sample call passes -- as an unregistered row, and
// runs it at `dtype` through `device`'s derived xw_plus_b delegation (runDerivedDelegationOnRow) with x the edge
// grid as an [n, 1] column, w = [[1]] and b = [-0]: the contraction and the bias are exact (x + (-0) = x for every
// x, -0 included), so the activation alone meets the edge values. Native is xw_plus_b, then the activation row's
// own op over its stored result, both with every platform helper withdrawn. The transient row is interned per
// (activation row, dtype, bound tArgs) and reused across calls.
// Lines:
//   EPILOGUE_PROBE_RUN <device> <activationRow> <dtype> expected=<e> api=<api>/<entry> epilogue=<descriptor text>
//   EPILOGUE_PROBE_VALUE <index> <x> <native> <vendor>   each the element's float32 bits, 8 hex digits
// or one EPILOGUE_PROBE_NOT_COMPUTED <device> <activationRow> <dtype> expected=<e> <why> line (the device registers
// no CONTRACT_EPILOGUE/1 mapping at that storage type), or one EPILOGUE_PROBE_ERROR <stage> <what> line. <e> is the
// device's own prediction by the predicate its registration reads (oneDNN: oneDnnIsaComputesAt(dtype, DATA_TYPE,
// effective ISA)): 1 when the call should run, 0 when it should be NOT_COMPUTED, unknown for a device with no
// predicate here. It executes
// a vendor primitive: a diagnostic entry (NativeOpsDsp.h's kernelSpecDelegationEpilogueProbeReport), never called
// on an execution path or beside one.
std::string formatDelegationEpilogueProbeReport(const std::string& device, const std::string& activationRow,
                                                DataType dtype);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_DELEGATIONVALUESWEEP_H
