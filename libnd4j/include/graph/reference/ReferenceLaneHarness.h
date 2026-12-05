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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCELANEHARNESS_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCELANEHARNESS_H

// ADR-0141: the KernelSpec reference-interpreter lane report.
//
// For every registered row, every dtype the row declares, and every shape
// variant the row's sample instance can legally be built at
// (ReferenceSampleInstance.h), this drives the SAME central dispatcher every
// production lane answers to (dispatchSlot -> admitDispatch -> emitDispatch,
// RowDispatch.h) over RefWholeLane and RefStreamedLane (ReferenceKernelLane.h)
// and over the row's own native op, and diffs the three. It is a reference
// ORACLE, not a production lane: it is never registered with
// registerLaneTables, so it never appears in the ADR-0141 COVERAGE census or
// production admission, and it is driven directly by this file instead.
//
// This runs in every build, CUDA and Vulkan included. The
// interpreter itself (RefWholeLane/RefStreamedLane, ReferenceArithmetic.h) is
// pure host C++ with no device dependency, and nothing in this file's own
// code path (RowDispatch.h/RowDispatchTemplates.h -- already pulled in
// unconditionally by every other lane's own TU, CUDA ones included) is
// gated behind SD_CUDA. `runNative` below still executes each row's real
// DeclarableOp, so on a CUDA artifact that op runs on the GPU exactly as it
// would for any other caller (NDArray's own H2D/D2H handles the transfer);
// the reference lane's own values stay host-resident regardless of backend.
// This is deliberate: GPU-compiled lanes (Triton, NVRTC/PTX) only exist in a
// CUDA build, so they need this SAME oracle available there, not only on
// CPU. `formatKernelReferenceLaneReport()` therefore never reports
// REFERENCE_SKIPPED anymore; that token is kept only as a historical string
// KernelSpecCatalogConsistencyTest#referenceLaneAgreesWithNative still
// tolerates if seen (defensive, not expected).

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace sd {
class NDArray;
namespace graph {
struct SlotArgs;
}  // namespace graph
namespace kernelspec {
struct RowDispatch;
struct SlotDescriptor;
struct EagerInvocation;
struct RowSampleInstance;
struct RowGraph;
struct KernelSpec;
namespace reference {

// Whether `row` is a vendor-ordered contraction by the one predicate the
// reference harness itself reads (ReferenceLaneHarness.cpp): the row's own
// category (MATMUL, or a CONVOLUTION whose expansion runs a GEMM), or its
// declarative RowGraph (the primary composite or any compositeAlternatives
// entry) containing a node that names such a row. The spec inventory prints
// it (KernelSpec.cpp's CONTRACT_ROW "vendorOrderedContraction=" field) so the
// Java mirror reads the SAME predicate, never a second copy. A RowGraph row
// that contracts through a node outside the one linear-node set is NOT one
// (rowUsesCompositeEnvelope below): re-running it over |inputs| is no
// magnitude, so it is held to the composite error envelope instead.
bool rowIsVendorOrderedContraction(const KernelSpec& row);

// Whether `row` is held to the composite error envelope: its primary
// composite or a compositeAlternatives entry holds a node outside the
// linear-node set ReferenceLaneHarness.cpp names in one place
// (rowGraphNodeIsLinear), and either contracts (a node naming a MATMUL row,
// or a GEMM-expansion CONVOLUTION row) or belongs to a row that declares no
// other bound (no body, no loss-reduction program, not a vendor fold; e.g.
// softmax_cross_entropy_loss_with_logits). A row that is a contraction by its
// own category is never one. The spec inventory prints it (KernelSpec.cpp's CONTRACT_ROW
// "compositeEnvelope=" field) and KernelCatalogComparison.java reads that
// field; the vendor verdict (compareHelperToNative) reads this predicate.
bool rowUsesCompositeEnvelope(const KernelSpec& row);

// The real inputs of `row` that are selectors: indices that choose which elements take part, never a term of a
// product. Read off the row's own declarations (an IndexMovement index operand, a signature's indexInputs bit, a
// one-hot's indices) or, for a composite, an input every node of every graph reads only at such a position of the
// node's own row. A contraction's magnitude run passes a selector unchanged (ReferenceLaneHarness.cpp's
// evaluateContractionMagnitude), and the spec inventory prints the set (KernelSpec.cpp's CONTRACT_ROW
// "selectorInputs=" field) for the Java comparison to read. Ascending.
std::vector<int> rowSelectorInputs(const KernelSpec& row);

// The composite error envelope of output `outputIndex` of `call`, a call of
// `row` (rowUsesCompositeEnvelope). The row's own RowGraph (the one
// selectedRowGraphFor picks for the call, cast as rowGraphForCall casts it)
// is walked node by node through native's own ops, exactly as the faithful-
// graph replay walks it, and every node carries a radius: a bound on how far
// any lane's value of that node can lie from native's, propagated from its
// operands' radii and its own rounding in its storage dtype.
//
// laneEngine: the registered lane under test; its transcendental evaluator
//   (laneTranscendentalEvaluator) supplies each transcendental node's
//   declared vendor share. nullptr is a delegated helper's reading: EXACT.
// envelope: `length` doubles, one per element of the output in C order.
//   An element with its sign bit set is an ADR-0141 case-(3) element (a sum
//   whose finite terms alone can overflow its accumulator reaches it): a
//   non-finite reading on either side is legitimate there, and the magnitude
//   (+inf when nothing bounds it) bounds a finite reading. Every other entry
//   is a non-negative radius. KernelCatalogComparison#isCaseThreeRadius reads it,
//   and both verdicts fail an output whose every element is case (3).
//
// Returns "" on success: `envelope` holds the radius and `call`'s output
// `outputIndex` holds native's walk of the graph (native's own result for a
// faithful graph). Otherwise nothing is written and the result is
// "COMPOSITE_ENVELOPE_REJECTS:<node and reason>": a node with no rule, a
// guard that fails (divide |b| <= e_b, log or sqrt x <= e), a perturbed value
// that reaches a decision or an index, a contraction the rule does not
// describe, a non-finite radius at an element that is not case (3), or a lane
// that registers no tables. It never
// declines: a caller surfaces every rejection as a failure.
std::string compositeEnvelopeOfEagerCall(const EagerInvocation& call, const KernelSpec& row, const char* laneEngine,
                                         int outputIndex, double* envelope, int64_t length);

// The ladder precision envelope of output `outputIndex` of `call` (ADR-0203
// section 9): per element in C order, a centre and a radius such that the
// exact real value of the row's program over the call's operands, and native's
// own reading of it in the call's types, both lie within the radius of the
// centre. NativeDeclarableDtypeSweepTest's ladder reads it on the narrow call
// and on the wide one, and only there (never a lane contract).
//   - A row with a RowGraph that takes the call: the composite error envelope's
//     walk (compositeEnvelopeOfCall) with the EXACT evaluator. Its centre is
//     native's walk (*centreIsNativeWalk = 1); its two-sided radius holds every
//     faithful evaluation's distance from that walk, the exact one included.
//   - A row whose program is a MAP over its expression body: the body walked
//     per element in DOUBLE (the centre; *centreIsNativeWalk = 0), each node
//     carrying a radius from its operands' and its own rounding in the MAP's
//     compute type, the store rounding once into the output's storage. Here the
//     radius bounds the distance between ANY TWO of the exact value, native's
//     reading and the centre, so |native - exact| <= radius directly.
//   - Every other call declines by name; a row with neither a body nor a
//     RowGraph declines with "no program to propagate".
// `centre` and `radius` hold `length` doubles, the output's element count. A
// radius with its sign bit set marks an ADR-0141 case-(3) element
// (envelopeMarkCaseThree): a store whose reach meets the storage's overflow,
// or the composite walk's own mark. Returns "" on success, else
// "PRECISION_ENVELOPE_DECLINES:<why>" with nothing written. Throws when the
// buffers are missing or `length` is not the output's element count. Nothing is
// written to the call's outputs.
std::string precisionEnvelopeOfEagerCall(const EagerInvocation& call, int outputIndex, double* centre, double* radius,
                                         int* centreIsNativeWalk, int64_t length);

// REFERENCE_CELL <row> <dtype> <variant> <mode> <verdict> <detail>
// one line per (row, dtype, variant, mode) cell, mode in {whole, streamed},
// followed by REFERENCE_TOTALS <verdict> <count> lines. Verdicts: MATCH,
// MATCH_BOUND, MISMATCH, DIVERGENT_DECLARED (a MISMATCH the row's own
// KernelSpec::nativeDivergenceReason declares and accepts -- native stays the
// SUPPLY/fallback routine regardless; the reason is carried into a
// REFERENCE_CELL_DETAIL line), MODE_DIVERGENCE, CONTRACT_VIOLATION,
// REFERENCE_DECLINES:<reason>, LANE_THREW:<what>, NATIVE_THREW,
// SAMPLE_INVALID, NO_PROGRAM, ASSOCIATION_DIFFERS(whole). Cached after the
// first call (the registry and every lane table are immutable once sealed);
// deterministic across calls and processes. Appended, guarded, after the
// COVERAGE section by NativeOps_dsp_shared.cpp's runKernelSpecCatalogCheck.
std::string formatKernelReferenceLaneReport();

// formatKernelReferenceLaneReport's cells for the named registered rows only
// (KernelSpec::name; an alias is not a row name), from the same cell loop and
// in the same line grammar, rendered on each call (never cached). Rows that are
// not named are never sampled or run, so the cost is that of the named rows'
// cells; REFERENCE_TOTALS count the selection's cells. An empty selection or a
// name no registered row carries throws: an empty report would read as clean.
// Entry point: NativeOpsDsp.h's kernelSpecReferenceLaneRowsReport.
std::string formatKernelReferenceLaneRows(const std::set<std::string>& rows);

// The reusable "run this on the reference lane" primitive.
// Both this file's own per-row sample sweep above and
// evaluateEagerCallOnReferenceLane below share this one function -- never two
// decodes. Evaluates `dispatch` on both RefWholeLane and RefStreamedLane over
// `inputs` (positionally matching dispatch's own SlotDescriptor order,
// DispatchKernel::inputs), requires the two lanes to bit-exact agree with
// each other (the same MODE_DIVERGENCE self-check formatKernelReferenceLaneReport
// runs), and on agreement writes the agreed result into `outputs` (same
// positional order, already shaped/dtype'd by the caller) through each
// output NDArray's own typed accessor (NDArray::p, never a raw byte copy).
// A lane whose presentation the central program table declares declined for
// the program (programAnswer: PRESENTATION_DECLINES; a whole-tensor lane
// reaches pooling and resize, for one, only through its API mappings) holds no
// implementation of it: that decline is the
// table's statement, not a failed evaluation, and the lane that presents the
// program is the oracle alone, with no second lane to cross-check. Both lanes
// admit and emit with platform helpers withdrawn on the thread: the oracle is
// libnd4j's own kernel, the baseline native runs as.
//
// Returns "" on success. Otherwise `outputs` is left unwritten and the
// string is one of: "NO_PROGRAM" (the row has no central program at all, or
// no KernelSpec row names the op), "REFERENCE_DECLINES:<reason>" (the row's
// describer declined this call, dispatch.kind == NATIVE with a reason naming
// what its program does not cover; or a lane's own admission declined it and
// the table does not declare that presentation declined),
// "CONTRACT_VIOLATION:<what>"
// / "LANE_THREW:<what>" (a lane threw emitting it, or the caller's `outputs`
// count/shape does not match what the lane produced), or "MODE_DIVERGENCE"
// (the two reference lanes disagree with each other -- never silently
// resolved by picking one; ":<first differing element and spread>" follows
// when an output's elements differ).
std::string evaluateOnReferenceLane(const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
                                    std::vector<NDArray*>& outputs);

// The primitives RefStreamedLane's emission of `dispatch` over `inputs` reached, as the member's proof line names
// them (emittedPrimitivesText(), KernelExpr.h: "expr=[...] tensor=[...]"), into `emitted`. It witnesses a token that
// only emission can show: an optional token no admission asks for (HALVING_LOOP, which a lane EMITs to fold its trees
// in one loop and otherwise unrolls through HALVES), which no admission-ablation probe can prove. "" on success, else
// why the lane did not emit the call.
std::string primitivesEmittedOnReferenceStreamedLane(const RowDispatch& dispatch, const std::vector<NDArray*>& inputs,
                                                     std::string& emitted);

// Plan-time constant folding (ADR-0184 decision 3, U7 rowgraph-loop): `call` described (dispatchSlot) and
// evaluated on the reference lanes' own device, under its AdmissionDeviceScope -- whatever device `call` was
// described for, since a lane's device facts never decide what the host can evaluate -- exactly as
// evaluateOnReferenceLane does (both reference lanes, held to each other bit for bit), over the values the
// description already holds (every call.inputs[i].valuesKnown), never over arrays: host arithmetic on described
// values, no array, no device. A shape-metadata call (rank/size/size_at/shape_of) folds to the value its own
// ShapeMetadataContract resolved from the source's static shape, with no operand value known. `outputValues`
// receives each output's elements in C order, decoded from its own storage type. "" on success; otherwise the
// evaluateOnReferenceLane verdict strings, or
// "REFERENCE_DECLINES:<why>" when an input's values are not known, an input is not described by its logical values
// alone (a storage view, a quantized block, a string), or the call draws, reads run-time state, or writes an input.
std::string foldOnReferenceLane(const SlotDescriptor& call, std::vector<std::vector<double>>& outputValues);

// The "native truth" side of a composition probe (KernelPrimitiveConformance.cpp):
// walks `graph` (RowGraphWalk.h) over `inputs`, each node run through its own
// row's real native op (runRowNatively) -- the SAME mechanism
// rowGraphNativeReplayDisagreement already drives, generalized off a plain
// inputs/outputs pair instead of a RowSampleInstance, since a composition
// probe has no registered KernelSpec row's sample to hold them. "" on
// success, with `outputs` sized to graph.realOutputs and OWNED BY THE
// CALLER from that point (never freed by this function); otherwise
// `outputs` is left empty and the string names the failing node.
std::string runRowGraphNatively(const RowGraph& graph, const SlotDescriptor& call,
                                const std::vector<NDArray*>& inputs, std::vector<NDArray*>& outputs);

// The arbitrary-call entry point: `call` is bound through EagerDispatch.h's
// own central eager binding (describeEager/dispatchEager -- the SAME entry
// every eager platform helper uses, never a second op list or decode), then
// evaluated via evaluateOnReferenceLane above, writing the result directly
// into `call`'s own output NDArrays. Used by NativeOps_dsp_shared.cpp's
// evaluateOpOnReferenceLane JNI entry so platform-tests can use this as its
// EMIT/CENTRAL_TYPED_ADMISSION oracle in place of the native helper (SUPPLY
// rows keep the native helper as their oracle). Never registered as a
// production or coverage lane (same guarantee as
// formatKernelReferenceLaneReport above).
std::string evaluateEagerCallOnReferenceLane(const EagerInvocation& call);

// The native oracle every reference comparison reads: runs `instance`'s own
// declarable op, or the legacy wrapper its (family, opNum) identity names,
// over the instance's inputs into its outputs -- libnd4j's own kernel, with
// platform helpers and BLAS thread delegation off. False, with `error` set,
// when the op threw, returned a non-OK status, or the identity names no op.
// Every harness that compares against native calls this one runner.
bool runReferenceNative(const RowSampleInstance& instance, std::string& error);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCELANEHARNESS_H
