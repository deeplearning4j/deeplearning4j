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

// ADR-0141 op coverage uses the one registeredLaneTables registry
// (RowDispatch.h). For every central row and declared dtype it describes the
// row sample, dispatches it centrally, and asks the registered tables whether
// they translate the complete program on the actual production device.
// A cell's verdict is this exact typed admission, never proof of compilation
// or execution; the report/export explicitly records CENTRAL_TYPED_ADMISSION,
// NOT_BUILT and NOT_EXECUTED, and actual emission is a separate witness
// (recordCentralEmissionWitness, recorded by the central emission path) --
// admission is not emission. Native supply (SUPPLY: the lane runs the slot's
// own native op as a native region) and declines (DECLINE) are counted as
// their own per-backend outcomes, never folded into either. Supply is never
// admission, on any lane: no admission count (the export's `admitted` and
// `centralTypedAdmissions`, COVERAGE_ADMISSION_SUMMARY, COVERAGE_ROW's
// compiled=, the operand-dtype census's admitted=) includes it.
// Individual primitives never count as full central op implementations.
// Legacy registration helpers remain available for callers below, but are
// not a second census authority.

#ifndef LIBND4J_KERNELSPEC_KERNEL_LANE_COVERAGE_H
#define LIBND4J_KERNELSPEC_KERNEL_LANE_COVERAGE_H

#include <graph/kernelspec/CensusProbeScope.h>
#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/EmissionEvidence.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecConsistency.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceContract.h>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// DEVICE_BUILD_UNVERIFIED: an unconstructible synthetic sample cannot prove
// or refute implementation coverage, or production admitted
// this row, but the lane's real build step is irreducibly device/runtime-
// coupled (its own "decide" and "call the device" are the same statement,
// e.g. NNAPI's ANeuralNetworksModel_addOperand/addOperation return codes and
// ANeuralNetworksModel_getSupportedOperationsForDevices device-driver
// queries), so this host can neither confirm a real emission nor refute with
// a genuine DECLINE. Distinct from DECLINE (the lane did not refuse) and from
// NATIVE_DEFERRED below (a different, already-correct-but-native-routed
// case) -- its own cause code, DEVICE_BUILD_UNVERIFIED:<lane> ..., reported
// to tools/coverage/op_coverage.py as its own non-gap status.
//
// CENTRAL_TYPED_ADMISSION: the lane's declarative tables admitted the row's
// complete central program on the probed device -- exact typed admission, NOT
// compiler/build evidence and NOT emission. The report keeps native SUPPLY
// and DECLINE as separate counted outcomes, and states actual emission (the
// central emission path's own witness, recordCentralEmissionWitness) in
// COVERAGE_LANE_TOTALS instead of this verdict: admission is never emission.
//
// NATIVE_DEFERRED: the row executes correctly inside this lane's segment,
// but only because a bound NativeSlotExecutor callback runs it directly --
// the lane's own kernel lowering never touches it (e.g. OpenVINO admits a
// segment containing rope/fused_rope/dot_product_attention(_v2)/
// multi_head_dot_product_attention/onnx_multi_head_attention/
// gated_delta_rule/mamba2_ssm around its graph, but those ops run as native
// callbacks, not OpenVINO-lowered kernels). Counted as not covered by this
// lane for the honesty of the coverage number, but kept distinguishable
// from DECLINE (unsupported/rejected) in reporting -- a future real
// lowering for one of these rows is tracked separately from a DECLINE fix.
enum class LaneCoverageVerdict : uint8_t {
  CENTRAL_TYPED_ADMISSION = 0,
  SUPPLY = 1,
  DECLINE = 2,
  NATIVE_DEFERRED = 3,
  DEVICE_BUILD_UNVERIFIED = 4
};

const char* laneCoverageVerdictName(LaneCoverageVerdict v);

// The admission checkpoint that decided one swept cell (COVERAGE_CELL_REASON), set by the census at the
// return that produced the cell from typed facts only, never from its reason text:
//   ADMITTED         central typed admission (CENTRAL_TYPED_ADMISSION)
//   PROBE            the cell could not be probed: no row, a dtype with no binding or outside the row's mask,
//                    no device profile, or an invalid synthetic sample
//   NATIVE_DEFERRED  a body-less plan-level category the plan runs itself
//   ROW_DISPATCH     central dispatch found no program for the slot (RowDispatch::declinedFamily is NATIVE)
//   OP_CONTRACT      the op's own program family declined this call (RowDispatch::declinedFamily names it)
//   LANE_SUPPLY      the lane's tables supply the program to the native op (a native region, or a decline on a
//                    lane with no native-region mechanism)
//   DEVICE           the device cannot hold or compute a type the program needs
//   STAGE_PLAN       the lane's admission declined and the program's stage plan (dispatchStages) does not form
//   POLICY           a routing-policy, numerics-permission, profitability or compile-scope rule declined
//   BACKEND_STAGE    every other lane-admission decline: a stage's width, type binding or admission, or a mapped
//                    call's type binding
// UNSET is a producer that set none: a census defect, which the COVERAGE_CELL_REASON writer refuses.
enum class CoverageCheckpoint : uint8_t {
  UNSET = 0,
  ADMITTED,
  PROBE,
  NATIVE_DEFERRED,
  ROW_DISPATCH,
  OP_CONTRACT,
  LANE_SUPPLY,
  DEVICE,
  STAGE_PLAN,
  POLICY,
  BACKEND_STAGE
};

const char* coverageCheckpointName(CoverageCheckpoint checkpoint);

// ADR-0200 WU-0.3: the runtime member admission's answer for a cell's own dispatch (admitMemberOnLane, the call the
// segment planner makes per slot), in the classes a census verdict books (runtimeAdmissionClassOfVerdict).
enum class RuntimeAdmissionClass { NOT_ASKED = 0, ADMITTED, NATIVE_REGION, DECLINED };
const char* runtimeAdmissionClassName(RuntimeAdmissionClass value);
// CENTRAL_TYPED_ADMISSION books ADMITTED, SUPPLY books NATIVE_REGION, every other verdict DECLINED.
RuntimeAdmissionClass runtimeAdmissionClassOfVerdict(LaneCoverageVerdict verdict);

struct LaneCoverageRow {
  std::string rowName;
  std::string dtypeName;
  LaneCoverageVerdict verdict = LaneCoverageVerdict::DECLINE;
  std::string reason;  // populated for DECLINE, NATIVE_DEFERRED, and DEVICE_BUILD_UNVERIFIED only
  // Short, deterministic root-cause code grouping this entry with every
  // other (lane, row, dtype) a single fix would also close -- e.g.
  // TOKEN_MISSING:<ExprOp>, TOKEN_DTYPE:<ExprOp>, TEMPLATE:<category>:
  // <feature>, ROW_DTYPE_MASK, PROVEN_INEXACT:<dtype>, NATIVE_SLOT:<op>,
  // PROBE_MISSING:<binding>, NATIVE_DEFERRED:<op>, DEVICE_BUILD_UNVERIFIED:
  // <lane>, NO_ROW. Populated for every non-admission verdict (SUPPLY,
  // DECLINE, NATIVE_DEFERRED, or DEVICE_BUILD_UNVERIFIED); empty after exact
  // typed admission. See classifyLaneCoverageCause.
  std::string cause;
  // Set only after exact typed admission (and, for SUPPLY, realized native
  // ownership) was probed. This is probe evidence about the admission walk,
  // never a claim that a kernel was built or run; the census's actual
  // emission evidence is the separate central emission witness. It is probe
  // evidence for either verdict and is not admission: only a
  // CENTRAL_TYPED_ADMISSION cell is admitted.
  bool typedProbeVerified = false;
  // How the admitted (or supplied) program reaches the backend (LaneKind.h):
  // TRANSLATED (the lane's own scalar/tensor tokens), MAPPED_TRANSLATE /
  // DELEGATED (a ProgramApiMapping with route TRANSLATE / DELEGATE resolved
  // for the region), NATIVE_SUPPLY. NONE for declines.
  LaneRouteClass route = LaneRouteClass::NONE;
  // The admission checkpoint that decided the cell (CoverageCheckpoint), the typed RouteCause the deciding verdict
  // carried (NONE when that checkpoint has no verdict), and the program family that declined the call (OP_CONTRACT
  // only: rowProgramKindName of RowDispatch::declinedFamily; empty otherwise).
  CoverageCheckpoint checkpoint = CoverageCheckpoint::UNSET;
  RouteCause routeCause = RouteCause::NONE;
  std::string declinedFamily;
  // ADR-0200 WU-0.3: what the runtime member admission answered for this cell's own dispatch -- NOT_ASKED when the
  // census decided before any dispatch (no row, no dtype binding, an invalid sample, a deferred category) -- and
  // whether answering absorbed a defect production would have thrown (kernelSpecCensusAbsorbsDefect). A cell whose
  // verdict class differs from runtimeClass, or whose runtimeThrew is set, is a census-vs-runtime disagreement
  // (COVERAGE_RUNTIME_AGREEMENT). A merge that copies another call's verdict copies both with it.
  RuntimeAdmissionClass runtimeClass = RuntimeAdmissionClass::NOT_ASKED;
  bool runtimeThrew = false;
};

// kernelDTypeBitToDataType / kernelDTypeBitNames: the emitter's KDT bit
// tables, graph/kernelspec/KernelDTypeBits.h (ADR-0192), which the census
// reads rather than re-deriving its own bit-to-DataType correspondence.

// Every KernelDTypeMask bit whose dtype cell native admits for `row`: a plain per-position
// lookup against the op's own live OpDescriptor, nothing more. The swept position (
// kernelCoverageDtypeCell) binds `dt`; every other operand position binds whatever that
// position's own declaration fixes it to (a literal-pinned operand's own dtype, an
// INDIRECT row's index/shape operand, else the first type native's checkInputMatch admits
// there); output 0 is native's own output rule for that combination. Every position is
// checked -- a row with zero declared operands has zero positions to check, never a
// reconstructed arity that falls to <= 0 and silently skips checking the positions a row
// WITH operands actually has (KernelLaneCoverage.cpp's own doc comment on the fix). 0 for a
// row with no registered op. A runtime read of the op registry: the emitter asks it only
// through the native.dtypeMask oracle (kernelspec/RuntimeOracles.h nativeDtypeMask), which
// effectiveKernelSpecDtypes() (NativeTypePolicy.h) goes through, so no other caller restates
// the rule.
uint32_t kernelCoverageNativeDtypeMask(const KernelSpec* row);

// Categorizes a non-EMIT verdict's `reason` text (produced by the central
// admission -- admitDispatch's lane-table legality "<lane> rejects/cannot
// emit/composes/supplies <ExprOp>: ..." templates in KernelExprEmitter.h, or
// a program-level admission's own prose) into a short, deterministic cause
// code. This never
// reimplements admission: it reads the exact text/verdict the lane's own
// admission already produced, plus the row's own declared category/
// expansion (data the row already carries, not re-derived). An empty
// SUPPLY reason identifies the native row; an empty DECLINE reason is an
// invalid probe result, never inferred native ownership.
std::string classifyLaneCoverageCause(const KernelSpec* row, LaneCoverageVerdict verdict, const std::string& reason);

// The cause a decline falls back to when nothing more specific names it: the
// row's own declared program family (TEMPLATE:REDUCE:<monoid>,
// TEMPLATE:NORM:<expansion>, TEMPLATE:MATMUL:<expansion>,
// TEMPLATE:CONVOLUTION[:DTYPE|:UNSCHEDULED_EXPANSION]:<expansion>, else
// TEMPLATE:<category>:UNSPECIFIED). Read from the row alone;
// `convolutionDtypeRejection` says a scheduled convolution declined on its
// operand types.
std::string rowTemplateCoverageCause(const KernelSpec& row, bool convolutionDtypeRejection);

// The cause token a lane's typed admission verdict names (ADR-0168): its
// RouteCause with the primitive, capability or name the producer stated, and
// rowTemplateCoverageCause for a cause with no token of its own. Reads no
// wording. The census compares it against classifyLaneCoverageCause and
// records each cell where the two differ (routeVerdictTextFallbacks), so the
// wording-based classification is retired on evidence.
std::string typedLaneCoverageCause(const KernelSpec& row, const RouteVerdict& admission);

// ADR-0141 decline taxonomy: the one cause kind every DECLINE's
// `cause` token (above) groups into, derived from facts classifyLaneCoverageCause
// already resolved structurally (see its own doc comment for the one cited
// text-based exception). See classifyLaneDeclineKind's doc comment for the
// exact mapping and for which existing cause families are kept as OTHER.
enum class LaneDeclineKind : uint8_t { EMISSION_DEFECT, NOT_IMPLEMENTED, DTYPE_NARROWED, LANE_LIMIT, OTHER };

const char* laneDeclineKindName(LaneDeclineKind kind);

LaneDeclineKind classifyLaneDeclineKind(const std::string& cause);

// ADR-0141 gate visibility (EmissionProbe.h): every (lane, row,
// dtype) cell from the row sweep whose cause is "EMISSION_DEFECT:<row>" --
// probeRowEmission caught a throw or a failed verify for a member whose
// admission predicates had already answered legal -- reported as its own
// KernelSpecCatalogIssue (kind "EMISSION_DEFECT") for
// crossCheckKernelSpecCatalog() to fold into its issue count. Shares the
// same fingerprinted coverage-cell cache formatKernelLaneCoverageReport's
// COVERAGE section uses, so calling this before or after a coverage report
// request shares cost rather than re-sweeping; it still must itself walk the
// row sweep (not merely re-read probe entries that happened to run earlier),
// since nothing else may have exercised an affected row/lane/dtype yet in
// this process. Production behavior is unchanged: the probe still returns
// its decline at runtime exactly as before; only this gate's verdict
// changes.
std::vector<KernelSpecCatalogIssue> crossCheckEmissionDefects();

// Every (lane, row, dtype) cell from the same row sweep whose cause is
// "CENTRAL_COMPUTE_TYPE:<row>": a binding reached a lane with HALF/BFLOAT16
// compute for arithmetic (bindLaneTypes' kCentralComputeTypePrefix, RowDispatch.h),
// which the central compute-type rule (RowDispatchSelect.cpp's bindTypes) forbids.
// Reported as kind "CENTRAL_COMPUTE_TYPE" and folded into
// crossCheckKernelSpecCatalog()'s issue count, so a type binding that bypasses
// the rule fails the gate in one run, on every lane and dtype it affects.
std::vector<KernelSpecCatalogIssue> crossCheckCentralComputeTypes();

// ADR-0141 / probe-hardening gate visibility: every (lane, row,
// dtype) cell from the SAME row sweep (cachedEngineLaneCoverage, the shared
// fingerprinted cell cache crossCheckEmissionDefects() and
// formatKernelLaneCoverageReport() already use -- this is a cache hit, not
// a second sweep) whose `reason` starts with "PROBE_MISSING:" or
// "PROBE_INVALID:": a row's declared dtype has no DataType binding, no
// coverage device profile is registered anywhere for the lane, or the
// row's own central dispatch sample cannot be built. Reported independently
// of whether the (lane, row) pair's lane implements probeEmission -- these
// three causes are central, reached before any lane-specific admission or
// probe ever runs for that cell, never an ordinary per-lane coverage gap.
// Folded into crossCheckKernelSpecCatalog()'s issue count the same way
// crossCheckEmissionDefects() already is.
std::vector<KernelSpecCatalogIssue> crossCheckProbeMissingCells();

// Walks registeredLaneTables (RowDispatch.h section 6) and the central
// RowDispatch lazily -- for every engine x coverageDeviceProfiles(engine) x
// row x declared dtype: describeRowSample -> dispatchSlot -> the lane's
// registered admitDispatch under AdmissionDeviceScope -- and renders:
//   COVERAGE <lane> <row> <dtype> EMIT|SUPPLY|DECLINE [<cause> <reason>]
//     (EMIT when the dispatch admits on at least one of the lane's profiles;
//     otherwise the first profile's verdict)
//   COVERAGE_PROFILE <lane> <deviceId> <row> <dtype> <VERDICT> [<cause> <reason>]
//   COVERAGE_LANE_PROFILES <lane> <deviceId>...
//   COVERAGE_LANES <comma list, in registration order>
//   COVERAGE_TABLE_LANES <authoritative central table registration manifest>
//   COVERAGE_TENSOR_OP <lane> <TensorOp> TRANSLATED|COMPOSED|NOT_TRANSLATED <dtypes...|ALL|NONE>
//     (one line per lane x TensorOp, read off that lane's own TensorLaneTable
//     -- TRANSLATED is an EMITted token, COMPOSED an EXPANDed one, NOT_TRANSLATED
//     SUPPLY/REJECT/UNASSIGNED; <dtypes...> are the KDT_* short codes
//     TensorLaneTable::covers(op, ...) declared for a TRANSLATED token, ALL
//     when covers() was never called for it (no dtype restriction), NONE for
//     anything not TRANSLATED)
//   COVERAGE_SUMMARY <lane> <total native identities> <central implementations>
//   COVERAGE_ADMISSION_SUMMARY <lane> <total native identities> <admitted identities>
//   COVERAGE_LANE_TOTALS <lane> <native identities> <central rows> <witnessed rows> <supplied cells> <declined cells>
// A native identity counts once. <central implementations> are the identities
// whose program the lane's central emission path generated, compiled or ran in
// this process; <admitted identities> are those with at least one
// native-declared dtype whose full central program the lane's own typed tables
// admit (CENTRAL_TYPED_ADMISSION). Declarable aliases coalesce; legacy tuples
// remain distinct. Native supply is never added to either count: what a lane
// supplies is stated apart, as <supplied cells> (identity x dtype) beside the
// declined ones in COVERAGE_LANE_TOTALS and as `suppliedIdentities` in the
// JSON export's summaries, next to `centralTypedAdmissions`.
// Admission is not compiler/runtime evidence: buildVerified and executed
// remain false in the JSON export.
// Deterministic across calls within one process: registration order is
// fixed once static init completes, and KernelSpecRegistry::all() order is
// the stable registration order the existing catalog cross-check already
// depends on.
std::string formatKernelLaneCoverageReport();
// Same report/matrix, additionally persisted as versioned JSON. Empty path means
// no export. I/O failures throw; there is no successful partial export receipt.
std::string formatKernelLaneCoverageReport(const std::string& exportPath);

// Constructs every graph backend this artifact catalogs (graph::graphBackendCatalogEntries(),
// explicit-priority-only rows included), so the backends that register their live DeviceProfile
// only in their constructors (Triton CPU, MLIR CPU JIT, the CUDA JIT lanes, Hexagon, NNAPI) have
// registered it before a reader walks coverageDeviceProfiles(). Every census entry point runs it
// first, and so does a report section rendered on its own (kernelSpecDeviceTypeLegalizationReport),
// which must read the profiles the full report's section reads. Idempotent (singletons).
void ensureCatalogBackendProfilesRegistered();

// One swept (engine, row, dtype) cell of the COVERAGE census, whatever its verdict (only a
// CENTRAL_TYPED_ADMISSION cell is admitted) -- the exact fields
// formatKernelLaneCoverageReport's "COVERAGE <engine> <row> <dtype> <verdict> [<cause>
// [<detail>]]" line renders. `dtypeShortName` is the same short coverage code (e.g. "F32") the
// text line uses; `dtype` is the DataType it names, for a caller that wants the typed value
// instead of re-parsing the short code. `cause`/`detail` are already resolved exactly as the
// text line renders them (cause defaults to "UNSPECIFIED" when empty for a non-admission
// verdict, both are "" when `verdict` does not carry them) -- a caller never re-derives this
// gating; it only needs to check `verdict` the same way the text renderer does.
// A row whose output 0 type is chosen by a call argument (nativeCoverageKeyedRow: cast, bitcast,
// ggml_dequantize) is swept per (dtype, target) pair: `dtype` is the swept cell dtype, `targetDtype`
// the type output 0 is written at, and `dtypeShortName` is nativeCoverageCellKey's "<DTYPE>><TARGET>"
// token (e.g. "F32>I64"). `targetDtype` is UNKNOWN for every other row, whose token is the plain
// short code.
struct KernelLaneCoverageCell {
  std::string engine;
  std::string row;
  std::string dtypeShortName;
  DataType dtype = DataType::UNKNOWN;
  DataType targetDtype = DataType::UNKNOWN;
  LaneCoverageVerdict verdict = LaneCoverageVerdict::DECLINE;
  std::string cause;
  std::string detail;
  // The LaneCoverageRow's checkpoint, routeCause and declinedFamily, and its whole reason whatever the verdict (a
  // SUPPLY cell's included, which `detail` omits): the fields of the cell's COVERAGE_CELL_REASON line.
  CoverageCheckpoint checkpoint = CoverageCheckpoint::UNSET;
  RouteCause routeCause = RouteCause::NONE;
  std::string declinedFamily;
  std::string reason;
  // Whether the cell's call passes no output-type argument of its own. True for every cell of an unkeyed row, and for
  // a free-dArg output row's default call (no D_ARG(0); ADR-0141 2026-11-27): that is the call a caller makes when it
  // names no output type, so its cell answers for the dtype alone. False for an output-type iArg row's cells (cast's
  // target is part of every call) and for a free-dArg row's call that requests its target.
  bool untargetedCall = true;
};

// Every swept (engine, row, dtype) cell of the row sweep, exactly as
// formatKernelLaneCoverageReport's COVERAGE section walks them (cachedEngineLaneCoverage,
// memoized process-wide: the admission predicate itself runs at most once per cell regardless of
// which of this function or formatKernelLaneCoverageReport reaches a given cell first). The one
// collection both formatKernelLaneCoverageReport (as text) and
// NativeOps_dsp_shared.cpp's kernelSpecCoverageCensusReport (as JSON) render from -- neither
// re-derives a verdict/cause/detail independently.
std::vector<KernelLaneCoverageCell> collectKernelLaneCoverageCells();

// The same cells for the rows named in `rows` only: every other row is skipped
// before its admission runs, so the cost is that of the named rows' cells, not
// of the sweep. Shares the cell cache with every other entry, in both
// directions. An empty set selects every row. Throws when a name is not a
// registered row's own name (an alias or a misspelling selects nothing, which
// would read as "no lane covers it").
std::vector<KernelLaneCoverageCell> collectKernelLaneCoverageCells(const std::set<std::string>& rows);

// The cells of every swept alternative of the rows named in `rows` (an empty set selects every row): each row's
// alternative extent sets (ADR-0194) and, for a row that declares several RowGraphs, each of them (ADR-0141,
// 2026-11-27) -- the cells forEachSweptCell visits beside the rows' own, each carrying its census row token
// "<row>@<selector>" as `row`. These are the same cached cells the text report's COVERAGE_EXTENT_CELL records render.
// Throws what collectKernelLaneCoverageCells(rows) throws.
std::vector<KernelLaneCoverageCell> collectKernelLaneAlternativeCoverageCells(const std::set<std::string>& rows);

// ADR-0202 Decision 2: the cells of the rows named in `rows` (empty: every row) on the registered lanes named in
// `engines` (empty: every registered lane). The same cells, admission and cell cache as the overloads above: the lane
// loop skips every lane not named before it is asked, and the cache fingerprint stays the whole registry's, so a
// scoped call never evicts the whole census's cells. Throws for a name that is not a registered lane, and for what
// collectKernelLaneCoverageCells(rows) throws.
std::vector<KernelLaneCoverageCell> collectKernelLaneCoverageCells(const std::set<std::string>& engines,
                                                                   const std::set<std::string>& rows);

// collectKernelLaneAlternativeCoverageCells(rows) on the lanes named in `engines` only (empty: every registered
// lane). Throws what collectKernelLaneCoverageCells(engines, rows) throws.
std::vector<KernelLaneCoverageCell> collectKernelLaneAlternativeCoverageCells(const std::set<std::string>& engines,
                                                                              const std::set<std::string>& rows);

// ADR-0202 Decision 2: formatKernelLaneCoverageReport's COVERAGE_LANE_TOTALS, COVERAGE_RUNTIME_AGREEMENT and
// COVERAGE_RUNTIME_DISAGREEMENT lines of the registered lanes named in `engines` (empty: every registered lane),
// byte-identical to the whole report's: the identity sweep's walk on those lanes alone, through the same cell cache,
// tally and line renderer. No row sweep, checkable-lane sweep, delegation census or build section runs. Throws for a
// name that is not a registered lane.
std::string formatKernelLaneRuntimeAgreementReport(const std::set<std::string>& engines);

// ADR-0202: formatKernelLaneCoverageReport's COVERAGE_OBSERVED lines alone, one per central lane evidence record
// (centralLaneEvidence), rendered by the same line renderer, with no sweep. The census probe scope keeps every report
// probe out of that store (KernelSpecCensusProbeScope), so the lines equal the whole report's.
std::string formatKernelLaneObservedCoverageReport();

// One input of a RowGraphCall: its type and shape, and its integer values when the call holds them (a graph constant
// or an external shape control, e.g. norm's axes tensor). Runtime data has no values.
struct RowGraphCallInput {
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
  bool valuesKnown = false;
  std::vector<LongType> values;
};

// One call of a row as the planner's slot holds it: its inputs, its floating-point and integer arguments, and the
// types it writes its outputs at (a dtype dArg's output). UNKNOWN, or no entry, leaves an output at the type native's
// shape function gives it.
struct RowGraphCall {
  std::vector<RowGraphCallInput> inputs;
  std::vector<double> tArgs;
  std::vector<LongType> iArgs;
  std::vector<DataType> outputTypes;
};

// Which of `row`'s declared RowGraphs the dispatcher selects for `call` (selectedRowGraphFor, the precedence
// RowDispatchSelect.cpp's selectCompositeGraph runs), returned as the census row token whose cell is the lane verdict on
// that call: "<row>@<rowGraphSelector>" for a row that declares several graphs, the row's own name for a row that
// declares one (its own cell is that graph's). Empty when no graph takes the call -- native refuses it, or every
// candidate declines it -- with the reason in `nativeReason`: native runs the call on every lane.
// The call's sample is `row` with its declared sample replaced by the call, described by the builder every census
// sample uses (describeRowSampleWithOperandType), then given the call's output types.
// Throws when the call cannot be described as itself:
// - `row` declares no RowGraph, or the call has no input or an untyped one;
// - a literal input is rank 0 (no LiteralIntInputSpec spells it) or holds a value count unequal to its length;
// - more than one input is typed otherwise than a sample at input 0's type types it;
// - the described slot's operand count, iArgs or tArgs differ from the call's.
// It is never judged as another call.
std::string selectedRowGraphOfCall(const KernelSpec& row, const RowGraphCall& call, std::string& nativeReason);

// The census's own predicate on `call` (coordinator ruling 6c2725a5): the engine cell the census would book for that
// very call -- its per-role operand dtypes, its call form and the extents its slot carries -- through the walk every
// census cell takes (engineLaneCoverage over `engine`'s coverage device profiles), with the call described exactly as
// selectedRowGraphOfCall describes it. A test asks it of the call its graph makes, never of the row's representative
// sample, so a census verdict is held to the call production issues. When native refuses the call, `nativeReason` says
// why and the cell is DECLINE NATIVE_REFUSES_CALL. Throws what selectedRowGraphOfCall's description throws, and for an
// engine with no registered lane tables. Caches and reports nothing.
LaneCoverageRow laneCoverageOfCall(const std::string& engine, const KernelSpec& row, const RowGraphCall& call,
                                   std::string& nativeReason);

// The "COVERAGE <engine> <row> <dtype> <verdict> [<cause> [<detail>]]" lines of
// collectKernelLaneCoverageCells(rows), rendered by the one line renderer the
// full report uses. Beside them (ADR-0202), by the full report's own renderers and so byte-identical to its lines for
// these rows: the rows' COVERAGE_EXPECTED / COVERAGE_BASE_NOT_A_CELL lines, each cell's COVERAGE_PROFILE and
// COVERAGE_CELL_MAPPING lines, and the COVERAGE_NATIVE line of every native identity whose row is selected.
// Throws when `rows` is empty, and what collectKernelLaneCoverageCells(rows) throws.
std::string formatKernelLaneCoverageRows(const std::set<std::string>& rows);

// The eager-delegation census of every row, on its own: the COVERAGE_DELEGATION_EAGER,
// COVERAGE_DELEGATION_EAGER_ROUTES, COVERAGE_DELEGATION_EAGER_DTYPE(_DECLINE),
// COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED and COVERAGE_DELEGATION_DECLINE lines of
// formatKernelLaneCoverageReport, rendered by the same appenders. No lane cell is swept, so the cost
// is the delegation registration census alone (every deferred helper resolves, ADR-0155 4a).
std::string formatDelegationCensusReport();

// The lane-table lines of formatKernelLaneCoverageReport, on their own:
//   COVERAGE_TABLE_LANES <engine>,...
//   COVERAGE_LANE_PROFILES <engine> <deviceId>...
//   COVERAGE_LANE_NATIVE_REGIONS <engine> <mechanism|NONE>
//   COVERAGE_LANE_KIND <engine> <kind>   (and COVERAGE_LANE_KIND_AUDIT on a mismatch)
//   COVERAGE_TENSOR_OP <engine> <op> <translation> <dtypes...|ALL|NONE>
// They are read off the registered lane tables; no admission runs, so a caller
// that needs to know which lanes exist or what a lane's tensor table declares
// does not pay for the sweep.
std::string formatKernelLaneTableReport();

// ADR-0151 section 3: the native execution ledger (graph/kernelspec/OpCoverageLedger.cpp)
// must key its cells byte-identically to this file's census enumeration
// (nativeCoverageIdentities/nativeCoverageDtypes), so the two can never drift apart.
// These are the one shared source both sides call for that key construction.

// The (DataType, name) table nativeCoverageIdentities() checks dtype masks against:
// every named KernelDTypeMask bit (unnamed BIT_n placeholders skipped -- they bind no
// DataType and would otherwise register as phantom matches for an ANY-accepting
// descriptor) plus F8/F8_E5M2/UTF8/UTF16/UTF32. Cached after the first call.
const std::vector<std::pair<DataType, std::string>>& nativeCoverageDtypes();

// Reverse lookup through nativeCoverageDtypes(); "NONE" (the census's no-concrete-dtype token) if
// `dtype` names no entry.
std::string nativeCoverageDtypeName(DataType dtype);

// Whether `row`'s output 0 type is chosen by one of its call arguments. That is either:
// - an integer argument whose value native's shape function returns as output 0's type (cast's and bitcast's target
//   type, ggml_dequantize's codec-coded outputDtype); or
// - a free D_ARG(0) the shape function types output 0 from (norm's z, argmax's index type, matmul's output;
//   ADR-0141 2026-11-27).
// Asked of native, never declared on the row; resolved once per row and memoized. False for a null row and for a
// row whose dtype cell is output 0.
bool nativeCoverageKeyedRow(const KernelSpec* row);

// The integer argument whose value native's shape function returns as `row`'s output 0 type (cast's and bitcast's
// target type, ggml_dequantize's codec-coded outputDtype), as its position in row->iArgDefaults; -1 for a null row and
// for a row no integer argument types (a free-dArg output row among them). The memo nativeCoverageKeyedRow reads, not
// gated on the dtype cell: a cell-is-output row's argument still names the type output 0 is written at. The KernelSpec
// contract report exports it, so a graph node is typed from its call (KernelSpecContract#getOutputTypeArgument).
int nativeCoverageOutputTypeArgument(const KernelSpec* row);

// THE dtype key of one census cell or execution-ledger record of `row` (ADR-0151 section 3), and the
// only place it is built: the row census, the native identity census and OpCoverageLedger.cpp all
// call it, so a recorded execution and a census cell name a cell byte-identically by construction.
// nativeCoverageDtypeName(cell) for a row that is not keyed; "<cell>><output>" (two
// nativeCoverageDtypeName tokens joined by '>', e.g. "F32>I64") for a keyed row -- `cell` the swept
// or recorded dtype cell (resolveCoverageDtypeCell), `output` the type output 0 is written at
// (nativeCoverageDtypeName's "NONE" when an execution failed before output 0 had a type).
std::string nativeCoverageCellKey(const KernelSpec* row, DataType cell, DataType output);

// The calls the census sweeps for `row` at swept dtype `base`, one per census key: a row that is not
// keyed has one (target UNKNOWN, `row` the row itself); a keyed row has one per type native writes
// output 0 at under `base`, each the row's call whose output-type argument names that target. `row` is
// always a registered program (ADR-0194 section 6d R-1): the row itself, or that call interned under the
// row's identity (process lifetime), never a copy -- a copy has no identity for dispatch to name it by.
// `token` is the cell's nativeCoverageCellKey. A consumer that describes one call per census cell
// (the row-facts writer, KernelPrimitiveConformance.cpp) iterates these instead of the swept dtypes,
// so its records carry the census's own keys.
// A free-dArg output row's call that requests its target through D_ARG(0) carries it in `outputDArg`
// (OperandTypeOverride::outputDArg); UNKNOWN for every other call.
struct NativeCoverageCellCall {
  DataType base = DataType::UNKNOWN;
  DataType target = DataType::UNKNOWN;
  std::string token;
  const KernelSpec* row = nullptr;
  DataType outputDArg = DataType::UNKNOWN;
};
std::vector<NativeCoverageCellCall> nativeCoverageCellCalls(const KernelSpec& row, DataType base);

// Resolves nativeCoverageKeyedRow for every registered row now. The execution ledger calls it when it
// is enabled, so no shape-function probe ever runs inside an op execution (a DSP slot under CUDA
// graph capture among them).
void nativeCoverageWarmKeyedRows();

// "declarable/<primary>" -- exactly nativeCoverageIdentities()'s declarable key.
std::string nativeCoverageDeclarableKey(const std::string& primaryOpName);

// "legacy/<FAMILY>/<opNumber>" -- exactly nativeCoverageIdentities()'s legacy key.
std::string nativeCoverageLegacyKey(const std::string& family, int opNumber);

// (LegacyOpTypeCode family, native opNumber) -> identity key, built once from
// nativeCoverageIdentities() itself (the same enumeration the census denominator
// uses) so a legacy op's ledger identity can never name a key the census does not
// also enumerate.
const std::map<std::pair<int, int>, std::string>& nativeCoverageLegacyKeyIndex();

// Records that the backend displayed as `backendDisplayName`
// (GraphBackend::name()) lowers through lane `engine`
// (GraphBackend::kernelLaneEngine()). Called by the central admission entry
// points (GraphBackend::laneSlotRejection / laneSegmentRejection) for the
// backend asking, so every backend that can compile a segment is recorded
// before it compiles one. No backend is constructed for it.
void recordLaneBackendName(const std::string& backendDisplayName, const std::string& engine);

// A compiled segment's backend display name (GraphBackend::name(), e.g.
// "Triton GPU") -> the kEngineXxx lane identifier the census and ledger key cells
// with (e.g. "triton"), from recordLaneBackendName. Empty if no backend with
// that name was recorded -- a caller recording ledger evidence must not drop
// the cell on that empty result (ADR-0151 section 3: "never drop an
// execution"); it should fall back to the raw display name so the reporter's
// UNKNOWN_LANE / UNLISTED_EXECUTION rule can flag it instead of the evidence
// silently vanishing.
std::string nativeCoverageLaneNameForBackend(const std::string& backendDisplayName);

// Audits the recorded display name -> engine pairs: a display name recorded
// for two engines, or an engine with no registered lane tables, is a failure.
// Empty when every recorded backend round-trips; otherwise one entry per
// failure, newline-joined.
std::string nativeCoverageLaneNameForBackendAuditFailures();

// ── census self-probe scope ─────────────────────────────────────────────────
// KernelSpecCensusProbeScope and kernelSpecCensusProbeActive() are declared in
// graph/kernelspec/CensusProbeScope.h (included above), where EmissionProbe.h and
// RowDispatchTemplates.h read them too; their definitions are in
// KernelLaneCoverage.cpp.

// The observed central program evidence (CentralLaneEvidence,
// recordCentralLaneEvidence, ...) is declared by the emitter's observation
// sink, graph/kernelspec/EmissionEvidence.h (ADR-0192).

// buildKernelCoverageProbeSlot, which builds a plan NativeSlot for a row, is
// in KernelLaneCoverageSlot.h.

// True when every signature `row`'s body describes outputs BOOL (a
// predicate: comparison, logical, or a select/ternary body whose boolean
// branch dominates) -- the same walk impl/KernelSpec.cpp's validate() runs
// (KernelExprEmitter.h's planExprWalk/ExprWalkPlan::booleanValue at the
// body's root index) to require a BOOL-output signature for such a body. A
// typed probe for any body row the central dispatch maps must bind this row's
// output tensor as DataType::BOOL regardless of the probed representative dtype
// `dt`; the row's input tensors still probe at `dt`. Passing `dt` uniformly
// for both (the shape a uniform-storage wrapper such as admitKernelExprUniform
// assumes) always rejects a predicate row with "declares no signature for
// (dt,...)->dt", because no signature of a predicate row names a non-BOOL
// output (KernelExprEmitter.cpp's signatureCovers match). False for a null
// row, a row with no body, a variadicFold row that no signature resolves at
// the probe's arity (kernelExprEffectiveRow), or a body the walk rejects; the
// function checks each of these itself, so a caller needs no prior gate.
bool kernelCoverageProbeOutputIsBool(const KernelSpec* row);

// The output dtype native allocates for `row` over a `dt` input, which a typed
// probe binds as the output tensor: BOOL for a predicate body, INT64 for an
// index reduction, else the output of the row's signature covering every probed
// input (kernelCoverageProbeInputTypes) -- input 0's type under SAME_AS_INPUT0,
// or for a templated output native's pick (`dt` when the mask holds it, else
// pickFloatingType(dt), the float-output-over-integer-input case). No signature
// covering keeps `dt`, so a genuine mismatch surfaces as the lane's own decline.
DataType kernelCoverageProbeOutputType(const KernelSpec* row, DataType dt);

// Same resolution as the single-dtype overload above, but over the REAL per-position input
// dtype vector a multi-input caller actually has (e.g. a JNI query resolving a real call's
// output dtype), instead of one swept representative `dt` broadcast through
// kernelCoverageProbeInputTypes. A genuinely mixed call (differing per-position dtypes admitted
// by a sameInputTypes==false signature) must be matched against its OWN real inputs, not a
// broadcast guess, or this can resolve a different signature variant than the one that actually
// admitted the call. `dt` is replaced everywhere by the ADR-0166 promotion join
// (DataTypeUtils::resultType) of the real inputs -- never inputs[0] alone -- except in the two
// branches that are "same as input 0" by construction (SAME_AS_INPUT0, isSameMode), which stay
// inputs[0] unchanged. resultType(X, X) == X unconditionally, so the single-dtype overload above
// delegates here with every position set to `dt`: a strict generalization, not a second rule.
DataType kernelCoverageProbeOutputType(const KernelSpec* row, const std::vector<DataType>& inputs);

// Per-input dtype a typed probe should bind when synthesizing `row`'s
// inputs for the swept representative dtype `dt`. Position 0 (the cell's
// own dtype, matching the native identity mask's own input-0/output-0
// derivation) always probes at `dt`. For every other position this first
// consults the row's own KernelTypeSignature.inputs union mask, exactly as
// before (select/where's BOOL-only condition operand, etc.): if `dt`'s bit
// is legal there, or the row has no signature constraining that position at
// all AND no native descriptor is resolvable, the position stays `dt`.
// Signature-UNCONSTRAINED positions (no signature at all -- every
// DATA_MOVEMENT/REDUCTION/NORMALIZATION/MATMUL row with no ExprGraph body,
// e.g. gather/gather_nd/embedding_lookup/scatter_add -- or a position no
// described signature mentions) instead fall through to the row's own
// resolved native OpDescriptor: every DataType this process knows
// (kernelDTypeBitNames()) is swept through OpDescriptor::checkInputMatch(i,
// *) to find that position's REAL legal set, never the uniform swept `dt`
// (which is wrong for e.g. gather's index operand -- native requires
// ALL_INTS there regardless of the data dtype being swept, so binding it to
// a float `dt` synthesizes an invocation production never allows and
// reports a false PRODUCTION_DECLINE for an admissible row/dtype). The
// representative chosen from that legal set is, in priority order: (1) the
// row's own IndexMovement.indexOperand/shapeOperand convention -> INT64 if
// legal there, else the legal set's first bit in kernelDTypeBitNames order
// (shape/index operands are native's own INT64-by-default contract, never
// the swept `dt`); (2) `dt` itself when legal (preserves every ordinary
// same-dtype sibling operand's existing behavior); (3) the legal set's
// single bit when exactly one is legal; (4) otherwise the legal set's first
// bit in kernelDTypeBitNames order, a stable, inspectable default rather
// than silently guessing `dt`. One derivation, shared by every lane's typed
// probe and by CoverageBinding::bind's production-boundary check, so no
// lane invents its own per-input dtype rule.
std::vector<DataType> kernelCoverageProbeInputTypes(const KernelSpec* row, DataType dt, int numInputs);

// Per-input SHAPE a typed probe should bind when synthesizing `row`'s
// inputs, honoring the same row-derived facts kernelCoverageProbeInputTypes
// reads. A plain row (no IndexMovement convention, so sourceCoordKind stays
// AFFINE) keeps the existing uniform rank-`kernelCoverageProbeIndexSpaceRank`
// all-1s shape every probe has always used -- unchanged behavior for every
// ordinary MAP/REDUCE/NORM/MATMUL row. A SourceCoordKind::INDIRECT row
// (gather/scatter family, kernelspec/IndexMovement.h) instead gives every
// data/index/updates/shape operand a real, non-degenerate geometry: the
// addressed axis/axes get extent 2 on the data side so a zero-filled index
// (every probe NDArray's own default content) addresses a genuine position
// rather than the only element of a length-1 axis, with the index/updates
// operand's own row count matching. Never a per-lane guess: CoverageBinding::
// bind and any lane's own typed probe (e.g. NVRTC/PTX's bindJitGather/
// bindJitScatter*) share this one derivation to build real NDArrays for
// their own production bind functions.
std::vector<std::vector<LongType>> kernelCoverageProbeInputShapes(const KernelSpec* row, int numInputs);

// ProbeExtents (sd::kernelspec, defined in graph/reference/
// ReferenceSampleInstance.h -- not here, and not in RowDispatch.h, both of
// which every declarable op TU reaches transitively) is forward-declared,
// never included: a const reference, never a value, so the incomplete type
// is enough for this declaration. The .cpp includes the reference header for
// the complete type and default-constructs one for the two-argument overload.
struct ProbeExtents;

// kernelCoverageProbeInputShapes(row, numInputs), but driven at `extents`
// instead of the hardcoded probe geometry: the two-argument overload is
// exactly this one at ProbeExtents{} (today's unchanged default), so every
// existing caller keeps its exact current shapes. The reference lane harness
// (graph/reference/) is `extents`'s only other caller, trying a degenerate
// and an odd extent beyond the production default.
std::vector<std::vector<LongType>> kernelCoverageProbeInputShapes(const KernelSpec* row, int numInputs,
                                                                   const ProbeExtents& extents);

// The broadcast dimensions (iArgs) a row with an AXIS_TAD operand is sampled
// along at `extents`, the ones kernelCoverageProbeInputShapes sizes that
// operand by: every axis by default, the varying axis of a broadcast extent.
// Empty for a row with no AXIS_TAD operand or with its own iArgDefaults.
std::vector<LongType> kernelCoverageAxisTadDims(const KernelSpec* row, const ProbeExtents& extents);

// Where a live plan takes a coverage sample operand's values from. A row's
// declared value operands (literalIntInputs, and an INDIRECT row's shape
// operand) are SHAPE_CONTROL when the op's shape function reads them (an
// external placeholder whose values key the segment) and CONSTANT otherwise (a
// graph constant); every other operand is RUNTIME data, whose values no
// admission knows. describeRowSample describes its sample this way, and the
// build report states every CONSTANT operand (COVERAGE_BUILD_SAMPLE_CONSTANT)
// so a harness builds the same instance.
enum class SampleOperandSource { RUNTIME, CONSTANT, SHAPE_CONTROL };
SampleOperandSource kernelCoverageSampleOperandSource(const KernelSpec* row, int operand);

// The index-space rank (the rank every probed input's and output's
// synthesized shape should share) a typed probe must use when building
// `row`'s operands. TRAILING/SAME_SHAPE/LEADING/TRAILING_ELSE_LEADING/
// CHANNEL all accept a rank-1 {1} index space; SHARED_AXES does not --
// alignKernelExprOperands's SHARED_AXES branch (KernelExprEmitter.cpp) calls
// ops::helpers::preluAlphaShape(inputShapes[0], ...), which itself requires
// input 0's rank to be at least 2 (prelu's shared-axes contract needs a
// channel dimension plus at least one shared dimension beyond it). A probe
// that synthesizes every operand at rank-1 {1} regardless of the row's own
// declared alignments sees this real contract reject a shape production
// never actually offers it (CpuIRBuilder/TritonIRBuilder give prelu its real
// operand rank from the graph), not the row's genuine admissibility. One
// derivation, shared by every lane's typed probe, so no lane invents its own
// per-row probe shape.
int kernelCoverageProbeIndexSpaceRank(const KernelSpec* row);

// ADR-0141 op-coverage "build" metadata: what a generic,
// catalog-driven harness needs to BUILD one KernelSpec row as a SameDiff op,
// derived strictly from the row itself -- never guessed. GENERIC means the
// row's own identity is enough to construct it generically
// (DynamicCustomOp(opName, sd, inputs) + addTArgument(defaultValue) per
// scalar, per ScalarParamSpec); NEEDS_BUILDER means the row does not carry
// enough to construct it that way, with `reason` stating what is missing so
// a per-row builder can be added instead of a harness silently
// guessing wrong wiring.
enum class KernelBuildVerdict : uint8_t { GENERIC = 0, NEEDS_BUILDER = 1 };

const char* kernelBuildVerdictName(KernelBuildVerdict v);

// One row's build metadata. `opName` is the real registered op name
// resolved the same way production resolves it (
// OpRegistrator::getInstance().getOperation(row->descriptorHash)), falling
// back to the row's own authoring name only when that resolution is empty
// (which, for a GENERIC verdict, never happens). `identityKind`/`category`
// are kernelIdentityKindName(row->identity)/kernelCategoryName(row->category)
// -- the same name tables every other report already uses, never a second
// independently-maintained string table. `numInputs`/`scalarCount` are
// row->numInputs / row->scalars.size() directly.
struct KernelBuildRow {
  std::string rowName;
  std::string opName;
  std::string identityKind;
  std::string category;
  int numInputs = 0;
  int scalarCount = 0;
  // Counts of this row's own iArgDefaults/
  // literalIntInputs (KernelSpec.h), same cursor-pairing convention as
  // scalarCount -- see formatKernelBuildCoverageReport()'s doc.
  int iArgCount = 0;
  int literalIntCount = 0;
  KernelBuildVerdict verdict = KernelBuildVerdict::NEEDS_BUILDER;
  std::string reason;  // populated for NEEDS_BUILDER only
};

// One row's scalar parameter, in row->scalars order (ScalarParamSpec),
// exactly as the row's own body reads it -- a harness supplies `tArgIndex`
// <- `defaultValue` rather than re-deriving a default by guessing.
struct KernelBuildScalarRow {
  std::string rowName;
  int index = 0;  // position within row->scalars, in order
  std::string name;
  int tArgIndex = 0;
  double defaultValue = 0.0;
  bool required = false;
  // A true, directly-read dump of ScalarParamSpec::exactCompare (KernelSpec.h):
  // true when this scalar's tensor comparisons require directed rounding
  // (floor/ceil onto the operand's storage grid) rather than round-to-nearest.
  // classifyKernelBuildScalars() fills it from the row's own spec, never a
  // hardcoded value. It also happens to occupy the second trailing boolean
  // KernelCatalogConstruction.java's COVERAGE_BUILD_SCALAR_ROW regex has
  // required since before this field existed; Java currently matches that
  // "(true|false) (true|false)$" shape without folding this value into
  // ScalarRow (groups 1/2/3/5 only).
  bool exactCompare = false;
};

// One row's IArg parameter, in row->iArgDefaults order (IArgParamSpec,
// KernelSpec.h) -- the IArg-side counterpart to
// KernelBuildScalarRow above. A harness calls addIArgument(defaultValue) at
// `iArgIndex`, in `index` order, exactly as KernelBuildScalarRow drives
// addTArgument.
struct KernelBuildIArgRow {
  std::string rowName;
  int index = 0;  // position within row->iArgDefaults, in order
  std::string name;
  int iArgIndex = 0;
  int64_t defaultValue = 0;
};

// One row's own fixed-content literal integer-vector operand, in
// row->literalIntInputs order (LiteralIntInputSpec, KernelSpec.h) -- a
// non-data input a harness must supply at `operandIndex` to
// construct this row at all (e.g. split_v's per-output `sizes`, pad's/
// mirror_pad's `paddings`). `dtypeCode` is one of kernelDTypeBitNames()'s
// short codes (e.g. "I32"), the same vocabulary
// KernelSpecLaneRowParityTest.java's dtypeFromCode() already parses for the
// COVERAGE <dtype> field, so no second dtype-name table is needed on either
// side. `shape` is empty for a flat 1-D vector of values.size() elements
// (the common case); otherwise it is the operand's own row-major shape,
// with the same element count as `values`.
struct KernelBuildLiteralIntRow {
  std::string rowName;
  int index = 0;  // position within row->literalIntInputs, in order
  int operandIndex = 0;
  std::string dtypeCode;
  std::vector<int64_t> values;
  std::vector<int64_t> shape;
};

// Walks every registered KernelSpec row in
// KernelSpecRegistry::getInstance().all() order -- the same stable
// registration order formatKernelLaneCoverageReport() already depends on --
// and classifies it GENERIC vs NEEDS_BUILDER. GENERIC requires BOTH an
// identity proof and a real construction-floor proof: granting every
// CANONICAL-resolved row GENERIC unconditionally is wrong for a row whose
// op declares IArgs/TArgs/inputs that no scalar/iArgDefault/literalIntInput/
// numInputs combination on the row actually supplies:
//   - LEGACY identity: NEEDS_BUILDER. A LEGACY row's name/alias is
//     documented diagnostic-only (KernelSpecRegistry::add() does not run the
//     CANONICAL constructibility check for it), so it is never guessed
//     constructible here.
//   - NATIVE_FUSED identity: NEEDS_BUILDER. The row names a
//     fused_elementwise_chain member code, not a standalone op.
//   - CANONICAL identity whose descriptorHash fails to resolve (should not
//     happen given add()'s own validation; defensive only): NEEDS_BUILDER.
//   - CANONICAL identity resolving to a real registered op: GENERIC only
//     when every one of the op's own OpDescriptor-declared floors is met by
//     what the row actually supplies, each checked against real metadata,
//     never a per-op name list:
//       * getNumberOfTArgs() > 0 (a positive count is DeclarableOp::
//         validateArguments's own hard floor, BAD_PARAMS below it) must be
//         <= row->scalars.size().
//       * getNumberOfIArgs() > 0 (the same hard-floor convention) must be
//         <= row->iArgDefaults.size().
//       * An inputs floor computed as the max of: getNumberOfInputs() when
//         it is a positive declared count; one past the highest operand
//         ordinal row->literalIntInputs names; and, for a DATA_MOVEMENT row
//         with sourceCoordKind == INDIRECT, one past the highest of
//         indexMovement's own indexOperand/dataOperand/shapeOperand/
//         updatesOperand ordinals (IndexMovement.h) -- must be <=
//         row->numInputs. A 0/-1/-2 declared TArg/IArg/input count is the
//         framework's own "no fixed floor, op self-validates or needs only
//         non-empty" convention (DeclarableOp::validateArguments/
//         validateNonEmptyInput) and is deliberately NOT treated as a
//         provable shortfall here -- this stays a floor check against real
//         declared/structural metadata, never a simulated run of the op's
//         own body.
//     A declared getNumberOfBArgs()/getNumberOfDArgs() floor cannot be
//     checked the same way: OpDescriptor exposes no such getters (unlike
//     TArgs/IArgs/inputs). No currently registered row needs a BArg/DArg
//     structural default, so this is a known gap, not silently assumed
//     satisfied.
//     A shortfall produces NEEDS_BUILDER with a reason naming the exact
//     missing count (e.g. "declares 1 IArg(s), row only supplies 0"), not a
//     generic message.
std::vector<KernelBuildRow> classifyKernelBuildCoverage();

// scalarCount KernelBuildScalarRow entries per row, in row->scalars order,
// for every row classifyKernelBuildCoverage() would return (GENERIC or
// NEEDS_BUILDER alike -- a NEEDS_BUILDER row's own scalars are still real
// data a future per-row builder will want, not withheld).
std::vector<KernelBuildScalarRow> classifyKernelBuildScalars();

// iArgCount KernelBuildIArgRow entries per row, in row->iArgDefaults order,
// for every row classifyKernelBuildCoverage() would return -- the IArg-side
// counterpart to classifyKernelBuildScalars() above.
std::vector<KernelBuildIArgRow> classifyKernelBuildIArgs();

// literalIntCount KernelBuildLiteralIntRow entries per row, in
// row->literalIntInputs order, for every row classifyKernelBuildCoverage()
// would return.
std::vector<KernelBuildLiteralIntRow> classifyKernelBuildLiteralInts();

// Renders, appended after formatKernelLaneCoverageReport()'s existing
// COVERAGE/COVERAGE_LANES/COVERAGE_BACKEND_ONLY section:
//   COVERAGE_BUILD <row> <opName> <identityKind> <category> <numInputs> <scalarCount> GENERIC|NEEDS_BUILDER [reason]
//   COVERAGE_BUILD_SCALAR <row> <index> <name> <tArgIndex> <defaultValue> <required> <exactCompare>
//   COVERAGE_BUILD_IARG <row> <index> <name> <iArgIndex> <defaultValue>
//   COVERAGE_BUILD_LITERAL_INT <row> <index> <operandIndex> <dtypeCode> <shapeRank> <shape...> <valueCount> <values...>
// One COVERAGE_BUILD line per in-scope row, immediately followed by that
// row's scalarCount COVERAGE_BUILD_SCALAR lines (index-ordered), then its
// iArgCount COVERAGE_BUILD_IARG lines, then its literalIntCount
// COVERAGE_BUILD_LITERAL_INT lines -- the same one-record-per-line
// convention the existing COVERAGE lines use. COVERAGE_BUILD_LITERAL_INT's
// tail is variable-length (shapeRank/valueCount name their own following
// token counts) because LiteralIntInputSpec carries two independently-sized
// vectors; every other new line has the COVERAGE_BUILD_SCALAR line's fixed
// arity. KernelLaneCoverageTest.java's regexes anchor on "^COVERAGE ",
// "^COVERAGE_LANES", and "^COVERAGE_BACKEND_ONLY"; none of "COVERAGE_BUILD",
// "COVERAGE_BUILD_SCALAR", "COVERAGE_BUILD_IARG", or
// "COVERAGE_BUILD_LITERAL_INT" match any of those three patterns (no space
// immediately follows "COVERAGE" in any new prefix), so this section stays
// additive and does not perturb any existing parser.
std::string formatKernelBuildCoverageReport();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNEL_LANE_COVERAGE_H
