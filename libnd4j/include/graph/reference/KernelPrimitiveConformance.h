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

#ifndef LIBND4J_GRAPH_REFERENCE_KERNELPRIMITIVECONFORMANCE_H
#define LIBND4J_GRAPH_REFERENCE_KERNELPRIMITIVECONFORMANCE_H

// A FAST, per-PRIMITIVE conformance suite (W3, ADR-0141), deliberately
// decoupled from SameDiff / the DSP plan path. It exists because every lane
// primitive bug we have found so far (ReferenceKernelLane.cpp's tokenTake
// ignoring positions, CPU-MLIR's kexprBroadcast not splatting a scalar,
// OpenVINO's arg-reduce building a +-inf identity for an integer dtype) was
// first discovered through KernelSpecLaneRowParityTest's hundreds of
// op x dtype x lane DSP cases -- a native build plus a full DSP plan compile
// per case. This file runs the SAME two checks that test ultimately cares
// about, but at the granularity of one primitive instead of one whole op row,
// and entirely in-process: no SameDiff graph, no DynamicShapePlan, no device
// warmup.
//
// Two tiers, intentionally different in what they can promise:
//
//   Tier 1 -- DECLARATION catalog (formatPrimitiveDeclarationReport). Fully
//   generic across every lane actually registered in this build
//   (RowDispatch.h's registerLaneTables / registeredLaneTables: a lane whose
//   backend was not compiled into this artifact simply never appears here,
//   which is this tier's own NOT_RUN). For each registered lane this walks
//   every ExprOp (0..kExprOpCount-1) through RegisteredLaneTables::exprPrimitive,
//   every TensorOp (0..kTensorOpCount-1) through ::tensorPrimitive, and every
//   DataType through ::suppliesType -- the exact three erased function
//   pointers RowDispatch.h's coverage registry already carries for every
//   lane, so adding a lane here requires zero new per-lane code. This tier
//   answers "does the lane's table admit/translate/decline this primitive",
//   never "does it compute the right bits": a TRANSLATED verdict here is
//   legality, not correctness.
//
//   Tier 2 -- EXECUTION conformance (formatPrimitiveConformanceReport).
//   Bit-exact, reusing the exact machinery formatKernelReferenceLaneReport
//   (ReferenceLaneHarness.h) already proves correct and fast: buildRowSampleInstance
//   + dispatchSlot + evaluateOnReferenceLane (RefWholeLane vs RefStreamedLane,
//   required to bit-agree with each other) + the row's own native op. The
//   difference from the existing row-level report is scope: instead of every
//   registered KernelSpec row x every dtype x every shape variant (hundreds of
//   cells), this runs a small, curated, named set of PRIMITIVE PROBES -- one
//   minimal existing row per ExprOp/TensorOp/contraction-policy primitive this
//   suite targets (see KernelPrimitiveConformance.cpp's kProbes table) -- so it
//   stays fast enough to run every time, not just in the slow integration
//   sweep. A probe whose row name does not resolve reports DECLINED, never a
//   silent gap.
//
// Tier 2's own reference-pair probes above compare the reference lane pair
// against each other and against the row's native op; they do not force one
// specific NAMED production lane (CPU-MLIR / MLX / OpenVINO / oneDNN Graph),
// because RowDispatch.h's erased RegisteredLaneTables carries admission
// (Tier 1) but not a generic "compile and run on lane X, return me the bits"
// hook, and building a NEW one for every lane's own compiled-IR execution
// path (MLIR JIT, MLX graph eval, OpenVINO compile+infer, oneDNN Graph
// compile+execute) would be a larger, lane-specific realization.
//
// The Java side closes that gap without a new native hook: a curated set of
// probe classes (today SCALAR_MEETS_TILE, CARRIED_LOOP, MULTI_OUTPUT_REGION,
// NARROW_LANE_DTYPE, REDUCE_MOMENTS, REDUCE_FIRST_MATCH, REDUCE_LAST_MATCH --
// KernelPrimitiveConformanceTest's NAMED_LANE_PROBE_CLASSES) names its probe
// rows from THIS SAME kProbes table, then hands them to
// KernelSpecLaneRowParityTest#primitiveConformanceCases -- the exact
// LaneUnderTest#selectForPlan / #executeInLane machinery every other lane
// parity test already uses to pin a real SameDiff DSP plan's segment to one
// named lane and execute it for real -- so a conformance case does name its
// lane, through the production DSP path, without this file duplicating any
// of that machinery. A lane that declines a probe row surfaces as a named,
// explained skip there, never a silent pass. See the W3 report for the
// finding that motivated this and KernelPrimitiveConformanceTest's
// "Named-lane tier" section for the Java-side implementation.

#include <array/DataType.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// Forward declarations only (no KernelExpr.h/KernelSpec.h include here): both
// are defined in namespace sd::kernelspec, matching this redeclaration.
enum class ExprOp : uint8_t;
struct KernelSpec;
struct RowGraph;

namespace reference {

// The smallest registered KernelSpec row whose own body isolates the raw
// primitive `op` -- `op` itself, reached beside only INPUT/SCALAR_PARAM/
// CONST_F/STORAGE_ROUND (Tier 3's own smallestIsolatingExprRow walk, the
// same one PRIMITIVE_ROW below reports) -- or nullptr when no registered row
// isolates it (e.g. ExprOp::EXP/EXPM1/LOG1P: every registered row reaching
// them composes the native sdExp/sdExpm1/sdLog1p clamp/pole policy around
// the leaf, so no row is the bare primitive). Used by this file's own
// PRIMITIVE_ROW declaration report (Tier 1) only. ReferenceLibmAuthorityVulkan.cpp
// no longer consumes this: it evaluates every leaf through a transient,
// unregistered KernelSpec dispatched by pointer instead
// (TransientElementwiseRow.h, ADR-0137/ADR-0139's dispatch-by-row-pointer
// addendum), which needs no registered row at all -- see ReferenceLibmAuthority.h.
const KernelSpec* isolatingPrimitiveRow(ExprOp op);

// PRIMITIVE_DECL <lane> EXPR <op-name> <TRANSLATED|COMPOSED|NOT_TRANSLATED>
// PRIMITIVE_DECL <lane> TENSOR <op-name> <TRANSLATED|COMPOSED|NOT_TRANSLATED>
// PRIMITIVE_DECL <lane> DTYPE <dtype-name> <SUPPLIED|DECLINED>
// PRIMITIVE_DECL <lane> EXPR_DTYPE <op-name> <dtype-name> <NATIVE|PROMOTE|STORAGE_ONLY|REJECT>[:<promote-dtype-name>]
// PRIMITIVE_DECL <lane> TENSOR_DTYPE <op-name> <dtype-name> <NATIVE|PROMOTE|STORAGE_ONLY|REJECT>[:<promote-dtype-name>]
// (primitive-dtype-domains.md step 1: one EXPR_DTYPE/TENSOR_DTYPE line per
// (op, dtype) cell whose ExprLaneTable::dtypeDomain/TensorLaneTable::
// dtypeDomain declaration is not UNDECLARED; an UNDECLARED cell emits no
// line at all, so the report's EXPR_DTYPE/TENSOR_DTYPE lines are additive as
// lanes populate more of the domain and never regress an existing parser
// that does not expect them)
// followed by PRIMITIVE_DECL_TOTALS <verdict> <count> lines. One lane entry
// per RowDispatch.h registeredLaneTables() result -- a lane never registered
// in this build (its backend TU was not compiled) never appears, which is
// this report's own NOT_RUN: the Java test must read "lane absent from this
// report" as NOT_RUN, never as a pass.
//
// Also appends, lane-independently (one line per declared primitive, not per
// engine, like the existing PRIMITIVE_ROW lines above them):
//   PRIMITIVE_WITNESS <EXPR|TENSOR> <op-name> <dtype-name> <row>
//   PRIMITIVE_WITNESS <EXPR|TENSOR> <op-name> - NONE
// one line per (op, dtypeClass) witness -- the smallest registered KernelSpec
// row whose body uses `op-name` (ExprOp: a direct ExprGraph body walk,
// including nested loop bodies; TensorOp: the same category-based pick
// PRIMITIVE_ROW already uses, since TensorOp has no generic per-row program
// to walk), at one representative dtype per DtypeClass{BOOL, INTEGER, FLOAT,
// NARROW_FLOAT} the row declares (FP8/QUANTIZED out of scope). A primitive
// with no such row reports `- NONE`, never a silently-missing cell. See
// KernelPrimitiveConformance.cpp's Tier 4 doc comment for the full design and
// KernelPrimitiveLaneTierTest.java for how a real named lane (including
// Triton) consumes this to run each witness row through the production DSP
// path. Cached after the first call.
std::string formatPrimitiveDeclarationReport();

// formatPrimitiveDeclarationReport() under a build budget and a row filter. budgetMs > 0: the build throws once it has run
// longer than that, naming the section, row and cell it was in (0 = unbounded). rows: comma-separated registered row
// names that narrow the PRIMITIVE_CLOSURE / row-fact rows; an unregistered name throws. Unfiltered, it is the cached
// report (built under the budget when this call builds it); filtered, it is built afresh, starts with a
// REPORT_ROWS_FILTER line and is never cached.
std::string formatPrimitiveDeclarationReport(long long budgetMs, const std::string& rows);

// PRIMITIVE_CELL <probe> <dtype> <mode> <verdict> kind=<kind>
// one line per (probe, dtype, mode) cell, mode in {whole, streamed}, reusing
// formatKernelReferenceLaneReport's own verdict vocabulary (MATCH, MISMATCH,
// REFERENCE_DECLINES:<reason>, CONTRACT_VIOLATION, LANE_THREW, NATIVE_THREW,
// DECLINED:no-such-row for a probe whose row name does not resolve), followed
// by PRIMITIVE_CELL_TOTALS <verdict> <count> lines. Cached after the first
// call; runs in milliseconds (a fixed probe count, not every registered row).
//
// The same call also appends GEOMETRY_CELL <family>:<row> <dtype> <verdict>
// lines (family in {DENSE_RECURRENCE, TRIANGULAR_SOLVE}, verdict MATCH or
// MISMATCH:geometry:<family>:<row>:<reason>, the reason naming the exact
// invariant that broke -- e.g. "hidden*numGates != Wx gate axis"), followed
// by its own GEOMETRY_CELL_TOTALS <verdict> <count> lines, never folded into
// PRIMITIVE_CELL_TOTALS. These re-run each carried-region family's
// standalone geometry function (CarriedStageHooks.cpp's *GeometryOf) against
// the same harness sample instance and cross-check its derived extents
// against the row's own declared operand shapes directly -- a silent
// wrong-SIZE derivation bug that a bit-exact MATCH/MISMATCH diff alone would
// never exercise (both sides would still agree on the, now wrong, extent).
//
// Also appends PRIMITIVE_PROBE_TARGET <probeName> <EXPR|TENSOR|STRUCTURAL>
// <name> lines, one per distinct probeName kProbes declares (dtype variants
// of the same probeName share one line): the single declared ExprOp/TensorOp
// primitive primitiveProbeTarget (KernelPrimitiveConformance.cpp) resolves
// that probe to, or STRUCTURAL when the probe exercises a codegen/structural
// property rather than one single declared primitive. Lets a Java-side real-
// lane suite cross-reference kernelSpecPrimitiveDeclarationReport()'s
// per-lane declared primitives against this suite's actual probe coverage
// and name, never silently drop, every (lane, primitive) pair with no
// isolating probe row.
//
// Also appends CONVERSION_CELL <from> <to> <mode> <verdict> lines (ADR-0165
// Decision 4): one line per (from, to) DataType pair conversionRuleOf
// (ConversionCompositions.h) declares over KernelPrimitiveConformance.cpp's
// own kConversionDtypes (BOOL, every INT*/UINT*, HALF, BFLOAT16, FLOAT32,
// DOUBLE), `mode` always "both" (the same RefWholeLane/RefStreamedLane
// agreement PRIMITIVE_CELL already requires), verdict one of MATCH,
// MISMATCH:<side>:<firstIndex>:<input>:<got>:<expected> (<side> one of
// native/lane/both), DECLINED:<reason>, or NATIVE_THREW:<what>/
// LANE_THREW:<what> (or any other evaluateOnReferenceLane token, passed
// through verbatim). Each cell drives the registered "cast" row's own
// native op and the reference lane's evaluation of that SAME row over a
// curated edge-value input (NaN/+-inf/+-max/subnormals/round-half cases/
// half-bf16 rounding midpoints/the destination's own saturating bounds for
// a float source, min/max/-1/0/1/255/256/65535/65536/2^31-1/2^31/2^53+1
// clamped to what the source type actually represents for an integer
// source), with the EXPECTED bits computed independently through
// refConvertElement (ReferenceArithmetic.h), which dispatches
// conversionRuleOf's own rule and calls sd::sd_cast directly for the one
// rule it governs (SATURATING_FLOAT_TO_INT) -- never read from either path
// under test. Followed by its own CONVERSION_CELL_TOTALS <verdict> <count>
// lines, never folded into PRIMITIVE_CELL_TOTALS/GEOMETRY_CELL_TOTALS above.
// A wrong conversion then fails once, centrally, instead of only surfacing
// as a Pow/sigmoid/select MISMATCH elsewhere in this same report.
std::string formatPrimitiveConformanceReport();

// formatPrimitiveConformanceReport() under a build budget (as formatPrimitiveDeclarationReport(budgetMs, rows)); the
// same cached report.
std::string formatPrimitiveConformanceReport(long long budgetMs);

// What one row is made of, from the same derivation formatPrimitiveDeclarationReport's PRIMITIVE_CLOSURE and row-fact
// lines print (one function, called by both): the row's central program, probed on the host reference profile.
//   underivedReason  non-empty when the row has no central program (the ROWUNDERIVED reason); every other field but
//                    `hasBody`, `bodyInputs`, `outputs` and `referencedRows` is then empty.
//   hasBody          the row carries an ExprGraph body (KernelSpec::hasBody): a composition over ExprOps. A row with a
//                    program and no body is described by its RowProgramKind, whose program a C++ recipe builds.
//   bodyInputs       distinct INPUT indices of the body's top level (-1 without a body); `outputs` the op's declared
//                    output count (ROWSTATIC's two numbers).
//   kinds            (RowProgramKind name, comma-joined dtype labels) in the order of each kind's first dtype.
//   regions          (central region key or NONE:<reason>, dtype labels): the key a delegation mapping matches.
//   exprOps          ExprOps any graph the program asks holds, over every admitted dtype, lane set and presentation.
//   exprIncomplete   non-empty when exprOps is not known to be complete (EXPR_UNDERIVED's reason).
//   tensorOps        TensorOps of the (whole, REDUCE emit, CONTRACT emit) closure; tensorOpsExpanded the (whole,
//                    expand, expand) closure. Empty when that path was not derived.
//   referencedRows   rows this row's composite RowGraphs call directly.
struct RowProgramSummary {
  std::string underivedReason;
  bool hasBody = false;
  int bodyInputs = -1;
  int outputs = 0;
  std::vector<std::pair<std::string, std::string>> kinds;
  std::vector<std::pair<std::string, std::string>> regions;
  std::vector<std::string> exprOps;
  std::string exprIncomplete;
  std::vector<std::string> tensorOps;
  std::vector<std::string> tensorOpsExpanded;
  std::vector<std::string> referencedRows;
};

// The summary of one registered row. Not cached: the cost is that row's probes.
RowProgramSummary summarizeRowProgram(const KernelSpec& row);

// The chip this library was built for (cuda, tpu, hexagon, vulkan, levelzero or cpu): ROWFACTS_ARTIFACT's name.
const char* kernelSpecArtifactName();

// One RowGraph composition probe of this file's conformance report (KernelPrimitiveConformance.cpp's
// kCompositionProbes, which grounds each graph's truth on the reference lane against its native replay), as the
// ROWGRAPH lane-probe family (KernelPrimitiveLaneProbe.cpp) runs it on every lane: the graph, one sample shape per
// real input, the inputs held at a fixed dtype (UNKNOWN: the probed dtype) with their index range, and one sample
// shape per real output.
struct RowGraphCompositionProbe {
  std::string probeName;
  const RowGraph* graph = nullptr;
  std::vector<std::vector<int64_t>> inputShapes;
  std::vector<DataType> fixedDtypeInputs;
  int64_t fixedDtypeRange = 0;
  std::vector<std::vector<int64_t>> outputShapes;
  // Each output's storage type, by position (UNKNOWN or beyond the list: the probed dtype).
  std::vector<DataType> outputTypes;
  // The integer arguments the probe call carries, (ordinal, value): the graph's own sample iArgs
  // (RowGraph::sampleIArgs), which its operandExtent rule reads.
  std::vector<std::pair<int, int64_t>> iArgs;
  // Stated input values, one list per real input in row-major order (empty: the deterministic sample).
  std::vector<std::vector<double>> inputValues;
};

// Every composition probe, in report order. Built once from the same table the report runs, so the two never drift.
const std::vector<RowGraphCompositionProbe>& rowGraphCompositionProbes();

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_KERNELPRIMITIVECONFORMANCE_H
