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

#ifndef LIBND4J_KERNELSPEC_KERNELSPECCONSISTENCY_H
#define LIBND4J_KERNELSPEC_KERNELSPECCONSISTENCY_H

#include <string>
#include <vector>

// Drift detection for the one op table (ADR-0116, ADR-0141): each row's own
// contract, each canonical row against the op-local descriptor it names, and
// each fused binding against the native interpreter. Exported as
// kernelSpecCatalogIssueCount / kernelSpecCatalogReport (dsp/NativeOpsDsp.h)
// and gated by platform-tests KernelSpecCatalogConsistencyTest.

namespace sd {
namespace kernelspec {

struct KernelSpecCatalogIssue {
  std::string specName;    // primary spec name
  std::string lookupName;  // the name/alias that was checked
  // CANONICAL/LEGACY/NATIVE_FUSED_CONTRACT_MISMATCH | CANONICAL_OP_MISSING |
  // DESCRIPTOR_HASH_DRIFT | CATEGORY_TRAIT_MISSING | TRAIT_DRIFT | FUSED_* |
  // COVERAGE_EXEMPTION_HAS_ROW (ADR-0169)
  std::string kind;
  std::string detail;
};

// The builtin rows must be registered before calling (see
// registerBuiltinKernelSpecs()).
//
// ALSO forces seal() on every RowDispatch.h checkableLaneTables() entry
// (ACL/NNAPI's SDK-free metadata projections, graph/kernelspec/AclLaneMetadata.h /
// NnapiLaneMetadata.h) whose engine is NOT already present in
// registeredLaneTables() -- a real, SDK-backed registration for that engine
// takes priority, so the checkable one is skipped to avoid reporting the
// same engine twice. This is a correctness gate, not a coverage gate: a
// checkable table's seal() failure is an exhaustiveness defect in the
// table's SHAPE (an ExprOp/TensorOp left unassigned, or -- once Phase B
// lands -- a hand-declared composite outcome seal() itself now rejects),
// exactly the class of error real SDK-backed lanes already gate on at their
// own registerLaneTables() call. Leaving it off the mandatory path would
// mean ACL/NNAPI table breakage is invisible on every SDK-less host (the
// overwhelming majority of CI and dev machines), which defeats the purpose
// of making the tables host-visible at all. A sealing failure is reported
// as one "CHECKABLE_LANE_SEAL_FAILED" issue -- inside a try/catch, so it
// becomes a reported issue here, never an uncaught exception reaching the
// caller -- and DOES count toward this function's (and
// kernelSpecsMatchOpTable's / kernelspec_gate.sh's) issue count. Calls
// ensureAclLaneMetadata()/ensureNnapiLaneMetadata() itself first so the
// checkable registry is populated regardless of what else has or hasn't
// run yet in this process.
//
// The result is crossCheckKernelSpecCatalogRegistration() followed by
// crossCheckKernelSpecCatalogEmissionSweep(), unchanged in content and order.
std::vector<KernelSpecCatalogIssue> crossCheckKernelSpecCatalog();

// The two halves of crossCheckKernelSpecCatalog(), separable because they cost
// and fail differently.
//
// Registration: everything decided by what is registered -- each row's own
// contract, each canonical row against its op descriptor, fused bindings,
// primitive policies, RowGraph data and dispatch, delegation registration
// defects, lane traits and checkable-lane sealing. It dispatches row samples
// and probes vendor capability, but runs no lane emission and no
// (lane, row, dtype) sweep.
//
// EmissionSweep: every check that reads the (lane, row, dtype) row sweep, which
// dry-runs real lane emission for each cell -- emission defects, the central
// compute-type rule, probe coverage and probe-missing cells. This half is the
// one whose time and memory grow with lanes x rows x dtypes.
//
// A gate that needs "is the catalog well-formed" before a test batch needs the
// first half only: kernelSpecCatalogRegistrationIssueCount /
// kernelSpecCatalogRegistrationReport (dsp/NativeOpsDsp.h). The combined count
// (kernelSpecCatalogIssueCount) is both halves; the second has no entry point
// of its own.
std::vector<KernelSpecCatalogIssue> crossCheckKernelSpecCatalogRegistration();
std::vector<KernelSpecCatalogIssue> crossCheckKernelSpecCatalogEmissionSweep();

std::string formatKernelSpecCatalogReport(const std::vector<KernelSpecCatalogIssue>& issues);

// The part of formatKernelSpecCatalogReport after its issue list, alone: the
// registry index (CONTRACT_ROW, opRow, ...), ENGINE_FMA_POLICY,
// CONTRACT_ROW_ULP, the COVERAGE_DELEGATION_* numerics facts and the
// exprOp / promote tables. It runs no cross-check and no lane sweep, and is
// rendered on every call (the delegation ULP lines read the current
// approximate-transcendental permission), so a caller that needs one row's
// declared facts does not pay for the catalog check to read them.
std::string formatKernelSpecCatalogInventory();

// ADR-0141 (EmissionProbe.h): one "PROBE_COVERAGE_GAP" issue per
// engine in registeredLaneTables() (RowDispatch.h) whose hasProbeEmission is
// false and whose registered traits do not mark the probe retired
// (LaneTableTraits::emissionProbeRetired, ADR-0202 CWU-4.1; a retired lane that
// still implements probeEmission is a PROBE_RETIREMENT_CONFLICT instead)
// -- a static, registration-time fact (HasProbeEmission<Lane>::value),
// independent of which admitSlot calls happened to run earlier in this
// process. As of this writing every registered lane, including ACL
// (graph/cpu/AclKernelExprLane.cpp's AclExprLane: its disposable
// AclKernelExprContext.sink configures real arm_compute::IFunction objects
// and discards them without ever calling run(), the same "build, never
// execute" shape OpenVINO's ov::Model and oneDNN Graph's dg::graph probes
// use), implements probeEmission, so this issue list is expected to stay
// empty on every backend. This function's result folds directly into
// crossCheckKernelSpecCatalog()'s own blocking issue count (the main
// catalog gate, KernelSpecCatalogConsistencyTest#kernelSpecsMatchOpTable,
// which runs as the platform-tests preflight for every batch) exactly the
// way crossCheckEmissionDefects() already does. Also exposed through its
// own native accessors (kernelSpecProbeCoverageIssueCount /
// kernelSpecProbeCoverageReport, NativeOpsDsp.h) and its own test
// (KernelSpecCatalogConsistencyTest#everyRegisteredLaneProbesEmission).
//
// Deliberately does NOT walk RowDispatch.h's separate checkableLaneTables()
// registry (ACL/NNAPI's SDK-free metadata projections,
// graph/kernelspec/AclLaneMetadata.h / NnapiLaneMetadata.h) at all: a
// checkable-only lane's own statements throw if ever invoked and
// emitDispatch is never instantiated for it on any host (those headers' own
// doc comments: "never invoked in practice") -- asking a lane that
// structurally never runs real emission to implement a dry-run of that
// emission is a category error, not a coverage gap, so it is excluded on
// architectural grounds (which registry the lane came from) rather than by
// checking any lane's engine name.
std::vector<KernelSpecCatalogIssue> crossCheckProbeCoverage();

// One "KERNEL_STATUS_GAP" issue per engine in registeredLaneTables() whose
// lane binds device memory but cannot claim the kernel status record
// (RegisteredLaneTables::recordsKernelStatus false), or whose engine has no
// memory domain (LaneKind.h laneKernelStatusAuditFailure). Folded into
// crossCheckKernelSpecCatalog()'s blocking issue count.
std::vector<KernelSpecCatalogIssue> crossCheckKernelStatusCoverage();

std::string formatKernelSpecProbeCoverageReport(const std::vector<KernelSpecCatalogIssue>& issues);

// A behavioral companion to crossCheckKernelSpecCatalog()'s
// CHECKABLE_LANE_SEAL_FAILED pass/fail gate, appended to the same
// kernelSpecCatalogReport() text (NativeOps_dsp_shared.cpp's
// runKernelSpecCatalogCheck) rather than exposed through a new JNI entry
// point. For each checkable-only lane (ACL, NNAPI) this emits one
// CHECKABLE_LANE_EXPR line per op that this round's shared KernelExprMath.cpp
// compositions newly make composable (COMPOSE/NOT_COMPOSE, read from
// ExprLaneTable::composed(), the same bit seal() sets), and one
// CHECKABLE_LANE_ADMIT line per vendor transcendental op (ADMIT/DECLINE, read
// by calling that lane's own admitXxxTranscendental predicate directly -- the
// identical function its real ADMIT() table entry uses), so a platform-tests
// assertion observes the live outcome instead of grepping either lane's source
// text.
std::string formatCheckableLaneExprOutcomeReport();

// ADR-0159 central delegation-projection gaps (G-A/G-B/G-C): one
// "DELEGATION_PROJECTION_PROBE" line per probed row, read by calling
// dispatchProgramMetadata on a sample SlotDescriptor the same way a real
// backend registration or decode helper would, never by re-deriving a row's
// program or reading its native helper's source text. Appended to the same
// kernelSpecCatalogReport() text (NativeOps_dsp_shared.cpp's
// runKernelSpecCatalogCheck) rather than exposed through a new JNI entry
// point, the same precedent formatCheckableLaneExprOutcomeReport() set.
//
// Covers:
//   - REDUCE's full-program projection (RowDispatch.cpp's `!simple` branch):
//     reduce_variance (both the biased default sample and a bias-corrected
//     variant obtained by flipping the row's own biasCorrected bArg),
//     reduce_stdev, reduce_logsumexp (MOMENTS' and LOG_SUM_EXP's two-pass
//     programs), and a REDUCE3 row (reduce3/EuclideanDistance's
//     multi-stream program).
//   - ORDER/1 (OrderRegionMapping.h, previously unprojected): legacy_sort
//     (FULL_SORT) and top_k.
//   - ATTENTION/1's attention_projection_roles (AttentionRegionMapping.h):
//     multi_head_dot_product_attention, the one projected row in the
//     catalog today.
// Every probed row's rendered attributes are exactly the ones
// dispatchProgramMetadata projects for it; a row that declines renders its
// own `reason` instead, never a guessed value.
std::string formatDelegationProjectionGapsReport();

// ADR-0168 migration check: one "ROUTE_VERDICT_TEXT_FALLBACK <lane>: <decided>
// [<cause>] <text>" line per admission answer a consumer still decided from
// its text (RowDispatch.h's routeVerdictTextFallbacks) -- a native supply
// suppliedTokenOf recovered, or a census cause the wording named where the
// verdict's fields name another -- then a ROUTE_VERDICT_TEXT_FALLBACK_TOTAL
// line. It lists every producer or forwarding layer that has not been typed;
// with a total of 0 the text search in suppliedTokenOf and the wording
// matches in classifyLaneCoverageCause decide nothing and can be deleted.
// Rendered after the coverage sweep, which puts every row through every
// registered lane.
std::string formatRouteVerdictTextFallbackReport();

// One "PROGRAM_SELECTOR_OVERLAP <row> <selector>,<selector>..." line per row
// that declares more than one of the program selectors selectProgram
// (RowDispatchSelect.cpp) applies before its category switch, then a
// PROGRAM_SELECTOR_OVERLAP_TOTAL line. The selectors, their names and their
// order are rowProgramSelectors() (RowProgramSelector.h), the table
// selectProgram itself walks, so the first name on a line is the selector
// that wins. For such a row the table's order decides its program, not the
// row. With a total of 0 each row states at most one selector and the order
// decides nothing, which is the condition for a row to carry one declared
// program kind instead of a set of fields. The lines do not count as catalog
// issues.
std::string formatProgramSelectorOverlapReport();

// One "DTYPE_SWEEP_GAP <row> input<i>=<dtype>,<dtype>... input<j>=..." line per row with an input
// position where the op's own descriptor admits a dtype that no cell of the coverage/admission
// sweep ever binds there, then "DTYPE_SWEEP_GAP_TOTAL rows=<n> operandDtypes=<m>".
//
// The sweep is one-dimensional: it varies the row's single dtype cell
// (kernelCoverageDtypeCell) and derives every other operand's dtype from it
// (kernelCoverageProbeInputTypes). An operand the sweep pins to one type -- an index operand held at
// one integer width, a condition, a shape -- is therefore exercised at that type only, on every
// lane, however many types native admits for it; a lane that mishandles the other width is found by
// whichever model first uses it. These lines name those operand dtypes so the sweep can be extended
// where it matters instead of op by op after a failure.
//
// Combinations are reported separately: one
// "DTYPE_PAIR_SWEEP_GAP <row> inputs=<i>x<j>,... admittedMixedPairs=<n>" line per row with two input
// positions whose descriptor types admit a mixed pair (one dtype at one position, a different one
// at the other) that no probe of the row ever binds mixed, then
// "DTYPE_PAIR_SWEEP_GAP_TOTAL rows=<n> positionPairs=<p> admittedMixedPairs=<m>". The count is what
// the descriptor admits per position; an op that rejects a mixed pair in its own validation still
// counts, so the total is an upper bound on what a two-dimensional sweep would exercise.
//
// Static -- no sample is built and nothing is emitted. The lines do not count as catalog issues.
// Defined in KernelLaneCoverage.cpp.
std::string formatDtypeSweepGapReport();

// Registers the pilot specs (idempotent). Defined in KernelSpecPilots.cpp.
void registerPilotKernelSpecs();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELSPECCONSISTENCY_H
