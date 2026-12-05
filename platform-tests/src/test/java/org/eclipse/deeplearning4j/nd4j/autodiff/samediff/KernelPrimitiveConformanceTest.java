/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

/**
 * W3: a fast per-lane, per-PRIMITIVE conformance suite against the
 * backend-free reference lane (ADR-0141), so a lane building-block bug (an
 * ExprOp/TensorOp/conversion/dtype primitive realized incorrectly by one
 * lane) is caught here, in milliseconds, instead of only surfacing later
 * through {@link KernelSpecLaneRowParityTest}'s hundreds of op x dtype x lane
 * DSP cases.
 *
 * <p>This test drives no SameDiff graph and compiles no DynamicShapePlan: it
 * calls straight into the native {@code kernelSpecPrimitiveDeclarationReport()}
 * / {@code kernelSpecPrimitiveConformanceReport()} JNI entries
 * (libnd4j/include/graph/reference/KernelPrimitiveConformance.{{h,cpp}}),
 * which themselves run a fixed, small set of in-process checks (no device
 * warmup, no graph execution) and cache their result after the first call.
 *
 * <ul>
 *   <li>The DECLARATION report ({@code PRIMITIVE_DECL <lane> EXPR|TENSOR|DTYPE
 *       <name> <verdict>}) is generic over every lane actually registered in
 *       this build (RowDispatch.h's registerLaneTables) -- a lane whose
 *       backend was not compiled into this artifact never appears, which is
 *       this report's own NOT_RUN. It answers legality/declaration, never
 *       correctness.</li>
 *   <li>The CONFORMANCE report ({@code PRIMITIVE_CELL <probe> <dtype> <mode>
 *       <verdict>}) is bit-exact: a small, curated, named set of primitive
 *       probes (one minimal existing KernelSpec row per ExprOp/TensorOp/
 *       contraction-policy primitive this suite targets), each run through
 *       {@code evaluateOnReferenceLane} (RefWholeLane vs RefStreamedLane,
 *       required to bit-agree with each other) and diffed against the row's
 *       own native execution.</li>
 * </ul>
 *
 * This test fails on any MISMATCH, LANE_THREW, CONTRACT_VIOLATION or
 * MODE_DIVERGENCE: the reference lanes interpret every RowProgramKind, so a
 * throw is an incomplete lane, never a skip. It does not fail on DECLINED /
 * NOT_RUN / SAMPLE_INVALID / REFERENCE_DECLINES / NO_PROGRAM: those are the
 * build's or the sample's own limits, reported as NOT_RUN, never PASS.
 */
public class KernelPrimitiveConformanceTest {

  /**
   * Builds the native declaration and conformance reports once, before any test, under a timeout of their own. Each
   * report is computed once per process (a call_once in KernelPrimitiveConformance.cpp) and the tests below read them;
   * without this the cost of building one lands on whichever test JUnit happens to run first, so a test's own timeout
   * measured the report instead of the test (on Vulkan the conformance report took longer than the 30 s that
   * primitiveConformanceReportHasNoMismatch allows). A report that throws fails here, naming why, and every test
   * reading it fails the same way.
   *
   * <p>The limit is the native build's own budget ({@link ND4JSystemProperties#KERNELSPEC_REPORT_BUDGET_MS}): a JUnit
   * timeout only interrupts this thread, which cannot stop a JNI call, so the build used to run on long past it. Past
   * the budget the build fails, naming the section, row and cell it was in. With a row filter
   * ({@link ND4JSystemProperties#KERNELSPEC_REPORT_ROWS}) the declaration report is a measurement of those rows only:
   * it is built (its section timings print under nd4j.verbose) and no test runs against it.
   */
  @BeforeAll
  public static void buildReportsOnce() {
    final String budgetText = System.getProperty(ND4JSystemProperties.KERNELSPEC_REPORT_BUDGET_MS, "").trim();
    final long budgetMs = budgetText.isEmpty() ? DEFAULT_REPORT_BUDGET_MS : Long.parseLong(budgetText);
    final String rows = System.getProperty(ND4JSystemProperties.KERNELSPEC_REPORT_ROWS, "").trim();
    final String declaration = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport(budgetMs, rows);
    assertTrue(declaration != null && !declaration.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
    Assumptions.assumeTrue(rows.isEmpty(), "the declaration report is filtered to rows " + rows
        + ": a filtered report is a measurement, never the report, so no test reads it");
    final String conformance = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport(budgetMs);
    assertTrue(conformance != null && !conformance.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");
  }

  /** The native report build budget when {@link ND4JSystemProperties#KERNELSPEC_REPORT_BUDGET_MS} is unset. */
  private static final long DEFAULT_REPORT_BUDGET_MS = 870_000L;

  private static final Pattern DECL_LINE =
      Pattern.compile("^PRIMITIVE_DECL (\\S+) (EXPR|TENSOR|DTYPE) (\\S+) (\\S+)$");
  private static final Pattern UNIVERSE_LINE =
      Pattern.compile("^PRIMITIVE_DECL_UNIVERSE (\\S+) (EXPR|TENSOR) ([1-9][0-9]*)$");
  private static final Pattern NOT_RUN_LINE =
      Pattern.compile("^PRIMITIVE_DECL (\\S+) (EXPR|TENSOR|DTYPE) NOT_RUN:(\\S+)$");
  // primitive-dtype-domains.md step 1: PRIMITIVE_DECL <lane> EXPR_DTYPE|TENSOR_DTYPE <op> <dtype>
  // <NATIVE|PROMOTE|STORAGE_ONLY|REJECT>[:<promote-dtype>]. A separate kind alternation from
  // DECL_LINE's (EXPR|TENSOR|DTYPE) above -- these lines carry one extra field (op AND dtype,
  // not just one name) -- so they are matched and validated by their own pattern instead of
  // widening DECL_LINE's group count for every other kind.
  private static final Pattern DTYPE_DOMAIN_LINE =
      Pattern.compile("^PRIMITIVE_DECL (\\S+) (EXPR_DTYPE|TENSOR_DTYPE) (\\S+) (\\S+) (\\S+)$");
  private static final Pattern DTYPE_DOMAIN_MODE =
      Pattern.compile("^(NATIVE|PROMOTE|STORAGE_ONLY|REJECT)(:\\S+)?$");
  // PRIMITIVE_CLOSURE* (the reverse of PRIMITIVE_ROW/PRIMITIVE_WITNESS above: for every
  // registered row, the ExprOp/TensorOp/referenced-row set its own declared program is
  // built from). Native op identity -> row resolution comes from the catalog census, not this
  // report. Lane-independent and additive to this SAME report, like PRIMITIVE_ROW/PRIMITIVE_WITNESS --
  // skipped by primitiveDeclarationReportParsesAndNamesALane below exactly like those are, and
  // parsed/validated by their own test, primitiveClosureReportIsConsistent.
  private static final Pattern CLOSURE_UNIVERSE_LINE =
      Pattern.compile("^PRIMITIVE_CLOSURE_UNIVERSE ROWS (\\d+)$");
  // TENSOR_EXPANDED (optional, appended after ROWS and before UNDERIVED): the row's own
  // admission-probed TensorOp closure through the EXPAND form of REDUCE/CONTRACT (the
  // RefStreamedLane-shaped path) instead of the EMIT form the TENSOR field above already
  // names (the RefWholeLane-shaped path) -- present only for a row whose EXPAND-form
  // admission was itself derivable, absent (never "-") otherwise.
  // EXPR_UNDERIVED:<reason> (optional, between TENSOR_EXPANDED and UNDERIVED, matching the native
  // formatter's order): the row's EXPR list is not known to be complete. The reason is one of the
  // forms in EXPR_UNDERIVED_REASON below.
  private static final Pattern CLOSURE_ROW_LINE = Pattern.compile(
      "^PRIMITIVE_CLOSURE ROW (\\S+) EXPR (\\S+) TENSOR (\\S+) ROWS (\\S+)(?: TENSOR_EXPANDED (\\S+))?"
          + "(?: EXPR_UNDERIVED:(\\S+))?(?: UNDERIVED:(\\S+))?$");
  // The reasons the native formatter's EXPR_UNDERIVED trailer can carry (KernelPrimitiveConformance.cpp,
  // deriveRowProgram: dispatch-declined, expr-sources-undeclared:<KIND>, expr-sources-threw:<what>, plus the
  // conditions-threw:<dtype> and unspecified fallbacks the same derivation sets for an incomplete dtype).
  private static final Pattern EXPR_UNDERIVED_REASON = Pattern.compile(
      "^(dispatch-declined|expr-sources-undeclared:\\S+|expr-sources-threw:\\S+|conditions-threw:\\S+|unspecified)$");
  // PRIMITIVE_CLOSURE_PATH <row> <whole|streamed> REDUCE=<emit|expand> CONTRACT=<emit|expand>
  // (TENSOR <list|-> | UNDERIVED:<reason>): the row's admission-probed TensorOp closure along one
  // PATH (RefWholeLane / RefStreamedLane presentation x REDUCE mode x CONTRACT mode, unioned over
  // every admitted dtype), emitted right after the row's ROW line for every row whose probe ran.
  // TENSOR "-" is a derived path with an empty closure; UNDERIVED is a path whose baseline admission
  // declined at every dtype, or (reason probe-table-build-failed:...) one whose ablation probe could
  // not be built, so its closure would be incomplete. The ROW line's TENSOR is the (whole, emit,
  // emit) path, its TENSOR_EXPANDED the (whole, expand, expand) path.
  private static final Pattern CLOSURE_PATH_LINE = Pattern.compile(
      "^PRIMITIVE_CLOSURE_PATH (\\S+) (whole|streamed) REDUCE=(emit|expand) CONTRACT=(emit|expand) "
          + "(?:TENSOR (\\S+)|UNDERIVED:(\\S+))$");
  private static final String[] CLOSURE_PRESENTATIONS = {"whole", "streamed"};
  private static final String[] CLOSURE_MODES = {"emit", "expand"};
  private static final Pattern CELL_LINE = Pattern.compile("^PRIMITIVE_CELL (\\S+) (\\S+) (\\S+) (\\S+.*)$");
  // Probe classes whose building block involves no lane: the reference pair and
  // native always run it, so a declined or invalid sample means the block was
  // never checked, not that a lane lacks it. Every such cell must MATCH.
  // ROWGRAPH_REDUCE_OUTPUT: a RowGraph whose REDUCE part writes a real output, with no GEMM, so the
  // reference pair always reaches its REDUCE stage (KernelPrimitiveConformance.cpp's P12).
  // ROWGRAPH_MULTI_RESULT: ADR-0184 D2's multi-result node -- one swish_mul_bp call writing both
  // results, each to a real output or a scratch a later node reads (KernelPrimitiveConformance.cpp's
  // P13-P15).
  // QUANTIZE_ROWGRAPH: the Q2 quantize composites (fp8_quantize, kv_cache_quantize) and their bitcast witness. Each
  // admitted cell must MATCH -- the graph's native replay against the reference lane and, for a stated-value probe,
  // against the op itself (NATIVE_OP_THREW and MISMATCH:native-op are failures, never allowed).
  // ROWGRAPH_BAKED_BOUND: a RowGraph clipbyvalue node with graph-literal bounds, which its row-call part bakes
  // (RowDispatchSelect.cpp's bakeRowCallBoundWords, ADR-0194): each cell must MATCH the graph's native replay.
  private static final Set<String> MUST_RUN_PROBE_CLASSES =
      Set.of("AXIS_TAD_PLACEMENT", "NORM_ROW_FOLD", "ROWGRAPH_REDUCE_OUTPUT", "ROWGRAPH_MULTI_RESULT",
          "QUANTIZE_ROWGRAPH", "ROWGRAPH_BAKED_BOUND", "ROWGRAPH_SLICE_STORE");
  // Probe classes whose every cell must be DECLINED with the stated reason. ROWGRAPH_LIVE_BOUND: the same clip with
  // each bound a live parent tArg (ArgBinding::parentTArg); no per-part BOUND_WORDS stager exists, so baking it would
  // freeze one execution's value into the program -- the part must decline, never MATCH.
  private static final Map<String, String> MUST_DECLINE_PROBE_CLASSES =
      Map.of("ROWGRAPH_LIVE_BOUND", "reads a live parent tArg");
  private static final Pattern GEOMETRY_LINE = Pattern.compile("^GEOMETRY_CELL (\\S+) (\\S+) (\\S+.*)$");
  // Composition probes the reference pair always runs (KernelPrimitiveConformance.cpp's kCompositionProbes):
  // every cell must MATCH, so a REFERENCE_DECLINES is the probe never checked, not a pass. The building-block
  // probes P10 (STORE_AT) and P11 (KEYED_FOLD) are declined until their carrier lands and are not listed.
  private static final Set<String> MUST_MATCH_PROBES = Set.of(
      "COMPOSITION:P1_matmul_mul_scalar", "COMPOSITION:P2_matmul_add", "COMPOSITION:P3_matmul_reduce_add_scalar",
      "COMPOSITION:P4_gather_matmul", "COMPOSITION:P5_reshape_multiply", "SCRATCH_DTYPE:P6_scratch_rounding",
      "COMPOSITION:P7_matmul_reduce_max", "COMPOSITION:P8_output_readback", "COMPOSITION:P9_loop_add",
      "COMPOSITION:P1i_matmul_mul_scalar_int", "COMPOSITION:P1o_int32_accumulator_overflow",
      "COMPOSITION:P7o_int64_accumulator_overflow", "COMPOSITION:P7s_int8_store_wrap");
  private static final Pattern CONVERSION_CELL_LINE =
      Pattern.compile("^CONVERSION_CELL (\\S+) (\\S+) (\\S+) (\\S+.*)$");
  private static final Pattern REINTERPRET_CELL_LINE =
      Pattern.compile("^REINTERPRET_CELL (\\S+) (\\S+) (\\S+) (\\S+.*)$");

  /**
   * The declaration catalog never reports a correctness MISMATCH by
   * construction (it only ever emits TRANSLATED/COMPOSED/NOT_TRANSLATED,
   * SUPPLIED/DECLINED or NOT_RUN), but it must parse cleanly and name at
   * least one registered lane in a CPU build -- an empty/garbled report here
   * means the JNI wiring itself is broken, which the conformance report
   * below cannot distinguish from "every probe declined".
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void primitiveDeclarationReportParsesAndNamesALane() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final List<String> lanes = new ArrayList<>();
    final Map<String, Integer> universes = new HashMap<>();
    final Map<String, Set<String>> declarations = new HashMap<>();
    final Map<String, Set<String>> dtypeDomainCells = new HashMap<>();
    final Set<String> notRun = new HashSet<>();
    for (String line : report.split("\n")) {
      // PRIMITIVE_ROW (Tier 3), PRIMITIVE_WITNESS (Tier 4) and PRIMITIVE_CLOSURE* (Tier 6) are
      // lane-independent, additive lines in this SAME report (KernelPrimitiveConformance.cpp)
      // with their own dedicated parsers (KernelPrimitiveLaneTierTest, witnessLaneProbeCases
      // below, primitiveClosureReportIsConsistent below) -- not a "<lane> PRIMITIVE_DECL ..."
      // declaration cell, so DECL_LINE must never see them. PRIMITIVE_TRANSIENT_PROBE lines are
      // appended to this SAME report (NativeOps_dsp_shared.cpp kernelSpecPrimitiveDeclarationReport)
      // and parsed by witnessLaneProbeCases' TRANSIENT_PROBE_LINE.
      if (line.isEmpty() || line.startsWith("PRIMITIVE_DECL_TOTALS") || line.startsWith("PRIMITIVE_ROW ")
          || line.startsWith("PRIMITIVE_WITNESS ") || line.startsWith("PRIMITIVE_CLOSURE")
          || line.startsWith("PRIMITIVE_TRANSIENT_PROBE ")
          // PROGRAM_* (the program-primitive table and its check) are lane-independent, additive lines of
          // this SAME report with their own strict parser (programPrimitiveTableAndCheckAreConsistent).
          || line.startsWith("PROGRAM_")
          // EXPR_CHECK / EXPR_CHECK_TOTALS (programExpressionSourcesAgreeWithAdmission) and the row-facts lines
          // ROW* (rowFactLinesAreWellFormed, rowFactsFileIsCurrent) are lane-independent lines of this SAME report.
          || line.startsWith("EXPR_CHECK") || line.startsWith("ROW")
          // REPORT_SECTION_MS: each section's build time, appended to every build of this SAME report under a prefix no
          // parser matches (KernelPrimitiveConformance.cpp ReportSectionClock).
          || line.startsWith("REPORT_SECTION_MS ")) continue;
      final Matcher universe = UNIVERSE_LINE.matcher(line);
      if (universe.matches()) {
        final String family = universe.group(1) + " " + universe.group(2);
        assertFalse(universes.containsKey(family), "duplicate primitive universe: " + family);
        universes.put(family, Integer.parseInt(universe.group(3)));
        continue;
      }
      final Matcher unavailable = NOT_RUN_LINE.matcher(line);
      if (unavailable.matches()) {
        final String lane = unavailable.group(1);
        assertTrue(notRun.add(lane + " " + unavailable.group(2)), "duplicate NOT_RUN family: " + line);
        if (!lanes.contains(lane)) lanes.add(lane);
        continue;
      }
      final Matcher dtypeDomain = DTYPE_DOMAIN_LINE.matcher(line);
      if (dtypeDomain.matches()) {
        final String lane = dtypeDomain.group(1);
        final String kind = dtypeDomain.group(2);
        final String opName = dtypeDomain.group(3);
        final String dtypeName = dtypeDomain.group(4);
        final String mode = dtypeDomain.group(5);
        // The op/dtype names must be ones this SAME lane's own EXPR|TENSOR / DTYPE
        // declaration lines already named -- those always precede this lane's
        // EXPR_DTYPE/TENSOR_DTYPE lines in the native report (KernelPrimitiveConformance.cpp's
        // formatPrimitiveDeclarationReport), so `declarations` is already populated here.
        final String opFamily = lane + " " + ("EXPR_DTYPE".equals(kind) ? "EXPR" : "TENSOR");
        assertTrue(declarations.getOrDefault(opFamily, new HashSet<>()).contains(opName),
            "EXPR_DTYPE/TENSOR_DTYPE line names an op this lane's own " + opFamily
                + " declarations never declared: " + line);
        assertTrue(declarations.getOrDefault(lane + " DTYPE", new HashSet<>()).contains(dtypeName),
            "EXPR_DTYPE/TENSOR_DTYPE line names a dtype this lane's own " + lane
                + " DTYPE declarations never declared: " + line);
        assertTrue(DTYPE_DOMAIN_MODE.matcher(mode).matches(),
            "EXPR_DTYPE/TENSOR_DTYPE line has an unrecognized mode: " + line);
        assertTrue(dtypeDomainCells.computeIfAbsent(lane + " " + kind, key -> new HashSet<>())
                .add(opName + " " + dtypeName),
            "duplicate EXPR_DTYPE/TENSOR_DTYPE cell: " + line);
        if (!lanes.contains(lane)) lanes.add(lane);
        continue;
      }
      final Matcher m = DECL_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_DECL line: " + line);
      final String lane = m.group(1);
      final String family = lane + " " + m.group(2);
      assertTrue(declarations.computeIfAbsent(family, key -> new HashSet<>()).add(m.group(3)),
          "duplicate primitive declaration: " + line);
      if (!lanes.contains(lane)) lanes.add(lane);
    }
    assertFalse(lanes.isEmpty(), "no lane registered in this build's PRIMITIVE_DECL report (CPU build expected at "
        + "least CPU-MLIR; see KernelPrimitiveConformance.cpp's registeredLaneTables() walk)");
    assertFalse(universes.isEmpty(), "no enum-backed EXPR/TENSOR universe was exported");
    for (String family : universes.keySet()) {
      assertFalse(notRun.contains(family), "NOT_RUN family cannot claim a complete universe: " + family);
      assertEquals(universes.get(family).intValue(), declarations.getOrDefault(family, new HashSet<>()).size(),
          "primitive universe does not match unique declarations: " + family);
    }
    for (String family : declarations.keySet()) {
      assertFalse(notRun.contains(family), "NOT_RUN family also lists declarations: " + family);
      if (!family.endsWith(" DTYPE"))
        assertTrue(universes.containsKey(family), "primitive family has no enum-backed universe: " + family);
    }
  }

  /**
   * Prints one cell family's verdicts and totals ({@code <cellKind> ...} and {@code <cellKind>_TOTALS
   * ...} lines) under a {@code <cellKind>_REPORT backend=...} header, on a pass as well as a failure. A
   * pass alone says only that nothing failed: DECLINED and REFERENCE_DECLINES cells pass silently, so a
   * coverage claim ("X of Y correct", ADR-0151 §8) needs these lines, and the shared surefire reports
   * directory needs the backend to attribute them.
   */
  private static void printCellReport(String cellKind, String report) {
    System.out.println(cellKind + "_REPORT backend=" + Nd4j.getBackend().getClass().getSimpleName());
    final String cell = cellKind + " ";
    final String totals = cellKind + "_TOTALS ";
    for (String line : report.split("\n")) {
      if (line.startsWith(cell) || line.startsWith(totals)) System.out.println(line);
    }
    System.out.flush();
  }

  /**
   * The bit-exact conformance probes: every {@code PRIMITIVE_CELL} line must
   * parse, and none may carry a MISMATCH verdict (a probe's reference-lane
   * pair disagreeing with each other, or with the row's own native
   * execution, on raw bits). NOT_RUN-shaped verdicts (DECLINED, SAMPLE_INVALID,
   * REFERENCE_DECLINES:*, NO_PROGRAM, REFERENCE_UNIMPLEMENTED:*) are allowed
   * and logged, never asserted against: see the class javadoc.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void primitiveConformanceReportHasNoMismatch() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");

    final List<String> mismatches = new ArrayList<>();
    final List<String> mustRunNotMatched = new ArrayList<>();
    final Set<String> mustRunSeen = new HashSet<>();
    final Set<String> mustMatchSeen = new HashSet<>();
    final Set<String> mustDeclineSeen = new HashSet<>();
    final List<String> mustDeclineWrong = new ArrayList<>();
    printCellReport("PRIMITIVE_CELL", report);
    int cellCount = 0;
    for (String line : report.split("\n")) {
      // GEOMETRY_CELL/GEOMETRY_CELL_TOTALS lines share this same report (see
      // geometryConsistencyReportHasNoMismatch below) but are not a PRIMITIVE_CELL
      // line -- skipped here the same way PRIMITIVE_CELL_TOTALS already is, not
      // asserted against by this method.
      if (line.isEmpty() || !line.startsWith("PRIMITIVE_CELL ")) continue;
      final Matcher m = CELL_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_CELL line: " + line);
      ++cellCount;
      final String verdict = m.group(4);
      // A reference lane that threw, broke its output contract or disagreed with its twin is an
      // incomplete or wrong lane, the same failure as wrong bits. ORDER_UNOWED is a contracting cell
      // whose native and reference folds are not both FRAMEWORK-ordered (ContractionUlpBounds.h
      // contractionOrdersOweBits): its bits prove nothing, so the cell is unjudged, never a pass.
      if (verdict.startsWith("MISMATCH") || verdict.startsWith("LANE_THREW") || verdict.startsWith("CONTRACT_VIOLATION")
          || verdict.startsWith("MODE_DIVERGENCE") || verdict.startsWith("ORDER_UNOWED")) {
        mismatches.add(line);
      }
      final String probeName = m.group(1);
      final int colon = probeName.indexOf(':');
      final String probeClass = colon < 0 ? probeName : probeName.substring(0, colon);
      if (MUST_RUN_PROBE_CLASSES.contains(probeClass)) {
        mustRunSeen.add(probeClass);
        if (!verdict.equals("MATCH")) mustRunNotMatched.add(line);
      }
      if (MUST_MATCH_PROBES.contains(probeName)) {
        mustMatchSeen.add(probeName);
        if (!verdict.equals("MATCH")) mustRunNotMatched.add(line);
      }
      final String declineReason = MUST_DECLINE_PROBE_CLASSES.get(probeClass);
      if (declineReason != null) {
        mustDeclineSeen.add(probeClass);
        if (!verdict.startsWith("DECLINED:") || !verdict.contains(declineReason)) mustDeclineWrong.add(line);
      }
    }
    assertTrue(cellCount > 0, "kernelSpecPrimitiveConformanceReport() produced no PRIMITIVE_CELL lines");
    assertEquals(MUST_RUN_PROBE_CLASSES, mustRunSeen,
        "a lane-free probe class produced no PRIMITIVE_CELL lines -- probe table drifted out of sync");
    assertEquals(MUST_MATCH_PROBES, mustMatchSeen,
        "a must-match composition probe produced no PRIMITIVE_CELL lines -- probe table drifted out of sync");
    assertEquals(MUST_DECLINE_PROBE_CLASSES.keySet(), mustDeclineSeen,
        "a must-decline probe class produced no PRIMITIVE_CELL lines -- probe table drifted out of sync");
    assertTrue(mustDeclineWrong.isEmpty(),
        "must-decline probe(s) were not DECLINED with their stated reason -- a live bound was baked or the decline "
            + "names another cause:\n" + String.join("\n", mustDeclineWrong) + "\n\nFull report:\n" + report);
    assertTrue(mustRunNotMatched.isEmpty(),
        "lane-free building-block probe(s) did not MATCH native -- the block was never checked or is wrong:\n"
            + String.join("\n", mustRunNotMatched) + "\n\nFull report:\n" + report);
    assertTrue(mismatches.isEmpty(),
        "primitive conformance MISMATCH(es) -- a lane building-block primitive disagrees with the reference "
            + "lane on raw bits:\n" + String.join("\n", mismatches) + "\n\nFull report:\n" + report);
  }

  /**
   * PRIMITIVE_CLOSURE consistency: the reverse index of PRIMITIVE_ROW/PRIMITIVE_WITNESS above
   * (primitive -&gt; one representative row) is, for every registered KernelSpec row, the
   * complete ExprOp/TensorOp/referenced-row set its own declared program is built from. This test
   * does not re-derive that closure (the native side owns the derivation); it checks the exported
   * report is internally consistent: the declared universe count matches the actual line count,
   * every row appears exactly once, every ROWS reference names a row that has its own ROW line,
   * and every ExprOp/TensorOp name a ROW line uses is
   * one this SAME report's own PRIMITIVE_ROW lines already declared (never a name invented only
   * here) -- never a hand-maintained Java name list.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void primitiveClosureReportIsConsistent() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final Set<String> validExprNames = new HashSet<>();
    final Set<String> validTensorNames = new HashSet<>();
    for (String line : report.split("\n")) {
      if (line.startsWith("PRIMITIVE_ROW EXPR ")) {
        validExprNames.add(line.split(" ")[2]);
      } else if (line.startsWith("PRIMITIVE_ROW TENSOR ")) {
        validTensorNames.add(line.split(" ")[2]);
      }
    }
    assertFalse(validExprNames.isEmpty(), "no PRIMITIVE_ROW EXPR lines found to validate closure op names against");
    assertFalse(validTensorNames.isEmpty(), "no PRIMITIVE_ROW TENSOR lines found to validate closure op names against");

    Integer universeRows = null;
    final Set<String> rowNamesSeen = new HashSet<>();
    final Map<String, String> referencedBy = new LinkedHashMap<>();
    final List<String> invalidTokens = new ArrayList<>();
    final Map<String, Integer> underivedReasons = new TreeMap<>();
    final Map<String, Integer> exprUnderivedReasons = new TreeMap<>();
    final List<String> exprUnderivedDefects = new ArrayList<>();
    int derivedRowCount = 0;
    int underivedRowCount = 0;
    // row -> ("<presentation>/REDUCE=<mode>/CONTRACT=<mode>" -> TENSOR list, null for UNDERIVED)
    final Map<String, Map<String, String>> pathsByRow = new LinkedHashMap<>();
    final Map<String, String> rowTensorFields = new HashMap<>();
    final Map<String, String> rowTensorExpandedFields = new HashMap<>();
    final Map<String, String> rowUnderivedFields = new HashMap<>();

    for (String line : report.split("\n")) {
      final Matcher universe = CLOSURE_UNIVERSE_LINE.matcher(line);
      if (universe.matches()) {
        assertTrue(universeRows == null, "duplicate PRIMITIVE_CLOSURE_UNIVERSE line: " + line);
        universeRows = Integer.parseInt(universe.group(1));
        continue;
      }
      final Matcher row = CLOSURE_ROW_LINE.matcher(line);
      if (row.matches()) {
        final String rowName = row.group(1);
        assertTrue(rowNamesSeen.add(rowName), "duplicate PRIMITIVE_CLOSURE ROW line for row: " + rowName);
        final String exprField = row.group(2);
        final String tensorField = row.group(3);
        final String rowsField = row.group(4);
        final String tensorExpandedField = row.group(5);
        final String exprUnderived = row.group(6);
        final String underived = row.group(7);
        rowTensorFields.put(rowName, tensorField);
        rowTensorExpandedFields.put(rowName, tensorExpandedField);
        rowUnderivedFields.put(rowName, underived);
        if (!"-".equals(exprField)) {
          for (String name : exprField.split(",")) {
            if (!validExprNames.contains(name)) invalidTokens.add("row " + rowName + " EXPR " + name);
          }
        }
        if (!"-".equals(tensorField)) {
          for (String name : tensorField.split(",")) {
            if (!validTensorNames.contains(name)) invalidTokens.add("row " + rowName + " TENSOR " + name);
          }
        }
        if (tensorExpandedField != null && !"-".equals(tensorExpandedField)) {
          for (String name : tensorExpandedField.split(",")) {
            if (!validTensorNames.contains(name)) invalidTokens.add("row " + rowName + " TENSOR_EXPANDED " + name);
          }
        }
        if (!"-".equals(rowsField)) {
          for (String name : rowsField.split(",")) {
            if (name.isEmpty()) invalidTokens.add("row " + rowName + " ROWS has an empty entry");
            else referencedBy.putIfAbsent(name, rowName);
          }
        }
        if (underived == null) {
          ++derivedRowCount;
        } else {
          ++underivedRowCount;
          final int colon = underived.indexOf(':');
          underivedReasons.merge(colon < 0 ? underived : underived.substring(0, colon), 1, Integer::sum);
        }
        if (exprUnderived != null) {
          // Native sets EXPR_UNDERIVED only for a row with no UNDERIVED reason (deriveRowProgram skips the
          // expression derivation for an UNDERIVED row), so the two trailers never appear together.
          if (underived != null)
            exprUnderivedDefects.add("row " + rowName + " carries both EXPR_UNDERIVED and UNDERIVED");
          if (!EXPR_UNDERIVED_REASON.matcher(exprUnderived).matches())
            exprUnderivedDefects.add("row " + rowName + " EXPR_UNDERIVED:" + exprUnderived
                + " is not a reason the native formatter emits");
          // dispatch-declined is set only when no dtype derived an ExprOp, so native prints EXPR "-" for it.
          if ("dispatch-declined".equals(exprUnderived) && !"-".equals(exprField))
            exprUnderivedDefects.add("row " + rowName + " is EXPR_UNDERIVED:dispatch-declined but EXPR is "
                + exprField + ", not \"-\"");
          final int colon = exprUnderived.indexOf(':');
          exprUnderivedReasons.merge(colon < 0 ? exprUnderived : exprUnderived.substring(0, colon), 1,
              Integer::sum);
        }
        continue;
      }
      final Matcher path = CLOSURE_PATH_LINE.matcher(line);
      if (path.matches()) {
        final String pathRow = path.group(1);
        final String pathKey = path.group(2) + "/REDUCE=" + path.group(3) + "/CONTRACT=" + path.group(4);
        final Map<String, String> rowPaths = pathsByRow.computeIfAbsent(pathRow, key -> new LinkedHashMap<>());
        assertFalse(rowPaths.containsKey(pathKey), "duplicate PRIMITIVE_CLOSURE_PATH line: " + line);
        final String pathTensor = path.group(5);
        rowPaths.put(pathKey, pathTensor);
        if (pathTensor != null && !"-".equals(pathTensor)) {
          for (String name : pathTensor.split(",")) {
            if (!validTensorNames.contains(name))
              invalidTokens.add("row " + pathRow + " PATH " + pathKey + " TENSOR " + name);
          }
        }
        continue;
      }
      assertFalse(line.startsWith("PRIMITIVE_CLOSURE"), "unparseable PRIMITIVE_CLOSURE line: " + line);
    }

    assertTrue(universeRows != null, "no PRIMITIVE_CLOSURE_UNIVERSE line found");
    assertEquals(universeRows.intValue(), rowNamesSeen.size(),
        "PRIMITIVE_CLOSURE_UNIVERSE ROWS does not match the number of PRIMITIVE_CLOSURE ROW lines");
    for (Map.Entry<String, String> reference : referencedBy.entrySet()) {
      if (!rowNamesSeen.contains(reference.getKey()))
        invalidTokens.add("row " + reference.getValue() + " ROWS names " + reference.getKey()
            + ", which has no PRIMITIVE_CLOSURE ROW line");
    }
    assertTrue(invalidTokens.isEmpty(), "PRIMITIVE_CLOSURE line(s) named an op outside the ExprOp/TensorOp "
        + "vocabulary this SAME report's own PRIMITIVE_ROW lines declare, or an unknown row:\n"
        + String.join("\n", invalidTokens));
    assertTrue(exprUnderivedDefects.isEmpty(), "PRIMITIVE_CLOSURE ROW EXPR_UNDERIVED trailer(s) contradict the "
        + "native formatter's grammar:\n" + String.join("\n", exprUnderivedDefects));

    final List<String> pathDefects = new ArrayList<>();
    for (String pathRow : pathsByRow.keySet()) {
      if (!rowNamesSeen.contains(pathRow))
        pathDefects.add("PRIMITIVE_CLOSURE_PATH names row " + pathRow + ", which has no PRIMITIVE_CLOSURE ROW line");
    }
    final Map<String, Integer> derivedRowsByPresentation = new TreeMap<>();
    int rowsWithPaths = 0;
    int rowsWithNoDerivedPath = 0;
    for (String rowName : rowNamesSeen) {
      final Map<String, String> paths = pathsByRow.get(rowName);
      final String underived = rowUnderivedFields.get(rowName);
      final boolean admissionDeclined = underived != null && underived.startsWith("admission-declined");
      if (underived != null && !admissionDeclined) {
        // Failed before probing (missing-referenced-row, no-admitted-dtype, sample-invalid, no-program).
        if (paths != null)
          pathDefects.add("row " + rowName + " failed before probing (UNDERIVED:" + underived
              + ") but has PRIMITIVE_CLOSURE_PATH lines");
        continue;
      }
      if (paths == null || paths.size() != 8) {
        pathDefects.add("row " + rowName + " was probed but has " + (paths == null ? 0 : paths.size())
            + " PRIMITIVE_CLOSURE_PATH lines, expected exactly 8");
        continue;
      }
      ++rowsWithPaths;
      int derivedPaths = 0;
      for (String presentation : CLOSURE_PRESENTATIONS) {
        boolean presentationDerived = false;
        for (String reduceMode : CLOSURE_MODES) {
          for (String contractMode : CLOSURE_MODES) {
            final String key = presentation + "/REDUCE=" + reduceMode + "/CONTRACT=" + contractMode;
            if (!paths.containsKey(key)) {
              pathDefects.add("row " + rowName + " has no PRIMITIVE_CLOSURE_PATH line for " + key);
            } else if (paths.get(key) != null) {
              ++derivedPaths;
              presentationDerived = true;
            }
          }
        }
        if (presentationDerived) derivedRowsByPresentation.merge(presentation, 1, Integer::sum);
      }
      if (admissionDeclined && derivedPaths != 0)
        pathDefects.add("row " + rowName + " is UNDERIVED:" + underived + " but " + derivedPaths
            + " of its 8 PATH lines are derived");
      if (!admissionDeclined && derivedPaths == 0)
        pathDefects.add("row " + rowName + " has no UNDERIVED field but all 8 PATH lines are UNDERIVED");
      if (derivedPaths == 0) ++rowsWithNoDerivedPath;
      final String wholeEmit = paths.get("whole/REDUCE=emit/CONTRACT=emit");
      if (!(wholeEmit == null ? "-" : wholeEmit).equals(rowTensorFields.get(rowName)))
        pathDefects.add("row " + rowName + " ROW TENSOR " + rowTensorFields.get(rowName)
            + " differs from its (whole, emit, emit) PATH " + (wholeEmit == null ? "UNDERIVED" : wholeEmit));
      final String wholeExpand = paths.get("whole/REDUCE=expand/CONTRACT=expand");
      final String expandedField = rowTensorExpandedFields.get(rowName);
      if (wholeExpand == null ? expandedField != null : !wholeExpand.equals(expandedField))
        pathDefects.add("row " + rowName + " ROW TENSOR_EXPANDED " + expandedField
            + " differs from its (whole, expand, expand) PATH " + (wholeExpand == null ? "UNDERIVED" : wholeExpand));
    }
    assertTrue(pathDefects.isEmpty(), "PRIMITIVE_CLOSURE_PATH line(s) are inconsistent with the PRIMITIVE_CLOSURE ROW "
        + "lines:\n" + String.join("\n", pathDefects));

    System.out.println("PRIMITIVE_CLOSURE summary: rows=" + rowNamesSeen.size() + " fullyDerived=" + derivedRowCount
        + " underived=" + underivedRowCount + " underivedReasons=" + underivedReasons
        + " exprUnderivedReasons=" + exprUnderivedReasons);
    System.out.println("PRIMITIVE_CLOSURE_PATH summary: rowsWithPaths=" + rowsWithPaths + " rowsWithNoDerivedPath="
        + rowsWithNoDerivedPath + " derivedRowsByPresentation=" + derivedRowsByPresentation);
  }

  private static final Pattern PROGRAM_DECLARED_LINE = Pattern.compile(
      "^PROGRAM_PRIMITIVES (\\S+) (WHOLE|POSITION) DECLARED BASE (\\S+) EXPR (\\S+) MONOIDS (\\S+)$");
  private static final Pattern PROGRAM_UNDECLARED_LINE =
      Pattern.compile("^PROGRAM_PRIMITIVES (\\S+) (WHOLE|POSITION) UNDECLARED:(\\S+)$");
  private static final Pattern PROGRAM_WHEN_LINE = Pattern.compile(
      "^PROGRAM_PRIMITIVES_WHEN (\\S+) (WHOLE|POSITION) (\\S+) (\\S+) TENSOR (\\S+) EXPR (\\S+) MONOIDS (\\S+)$");
  private static final Pattern PROGRAM_ROW_LINE = Pattern.compile("^PROGRAM_ROW (\\S+) (\\S+) (\\S+) (\\S+)$");
  private static final Pattern PROGRAM_CHECK_LINE = Pattern.compile(
      "^PROGRAM_CHECK (\\S+) (\\S+) (whole|streamed) REDUCE=(emit|expand) CONTRACT=(emit|expand) (\\S+)$");
  private static final Pattern PROGRAM_TOTALS_LINE = Pattern.compile(
      "^PROGRAM_CHECK_TOTALS MATCH (\\d+) MISSING (\\d+) EXTRA (\\d+) UNDECLARED (\\d+) UNOBSERVED (\\d+) DECLINED (\\d+)$");
  private static final Pattern PROGRAM_LANE_LINE = Pattern.compile(
      "^PROGRAM_PRIMITIVES_LANE (\\S+) (WHOLE|POSITION) DECLINES (YES|NO) LIFTED_BY (\\S+) REQUIRES (\\S+) UNDECLARED_FOR (\\S+)$");
  private static final Pattern PROGRAM_WHEN_LANE_LINE = Pattern.compile(
      "^PROGRAM_PRIMITIVES_WHEN_LANE (\\S+) (WHOLE|POSITION) (\\S+) (\\S+) DECLINES (YES|NO) LIFTED_BY (\\S+) REQUIRES (\\S+)$");
  private static final Pattern PROGRAM_SLOT_RULE_LINE =
      Pattern.compile("^PROGRAM_PRIMITIVES_SLOT_RULE (\\S+) (\\S+) REQUIRES (\\S+)$");

  // The closed lists of ProgramPrimitives.h, spelled out: a kind, presentation or condition the native
  // side adds (or drops) must be mirrored here on purpose, never be silently accepted.
  private static final Set<String> PROGRAM_KINDS = new HashSet<>(Arrays.asList("MAP", "CAST", "REDUCE", "NORM",
      "LOSS_REDUCTION", "MATMUL", "ORDER", "ATTENTION", "RECURRENT_SCAN", "SCAN", "ARITHMETIC_SEQUENCE", "ROTATION",
      "POSITION_BIAS", "LAYOUT", "ONE_HOT", "EYE", "SEQUENCE_MASK", "LINSPACE", "SHAPE_METADATA", "BROADCAST_SHAPE",
      "REDUCTION_SHAPE", "DTYPE_LIMIT", "FILL", "SCALAR_FILL", "TOKEN_FILTER", "TOKEN_SAMPLER", "ATTENTION_BP",
      "CONVOLUTION", "WINDOW", "EINSUM", "TRIANGULAR_SOLVE", "DENSE_RECURRENCE", "COMPACTION", "SCATTER_UPDATE",
      "OPTIMIZER_UPDATER", "RANDOM_GENERATION", "SCATTER_INDEX", "LINALG", "CTC", "SPATIAL_TRANSFORM",
      "KV_CACHE_UPDATE", "KV_SCATTER", "KV_SCATTER_DYNAMIC", "VISION_EMBEDDING_MERGE", "TAD_SLOT_MOVE",
      "INDEPENDENT_COPY", "PAGED_KV_APPEND", "ROW_GRAPH"));
  // The kinds a staged dispatch (MATMUL_STAGED: it runs its parts and combines) carries: RowDispatch.h stagesAsMatmul.
  private static final Set<String> STAGED_KINDS = new HashSet<>(Arrays.asList("MATMUL", "ROW_GRAPH"));
  // The program-condition vocabulary in native ordinal order: the one table KernelSpecCatalogConsistencyTest's
  // programConditionVocabularyMatchesNative checks whole against the artifact on every gate pass. The ROWFACTS_LANE
  // comparison below sees only its LANE half.
  private static final Map<String, String> PROGRAM_CONDITION_SOURCES = ProgramConditionSources.SOURCES;

  /**
   * Stage 0 of the program-primitive table (ProgramPrimitives.h): the {@code PROGRAM_PRIMITIVES*} table
   * lines and the {@code PROGRAM_ROW} / {@code PROGRAM_CHECK} lines the native report appends are
   * parsed strictly (an unknown kind, presentation, condition or token name, a duplicate, a missing
   * presentation, a check for a row/dtype with no {@code PROGRAM_ROW}, or totals that do not equal the
   * lines all fail), the totals and the first 40 non-MATCH lines are printed, and a declared table that
   * omits a token the program needs ({@code MISSING}) fails: that would over-claim coverage. EXTRA
   * (declared, never observed by the single-token ablation, which cannot see a token a parallel
   * alternative satisfies) and UNDECLARED are reported, not failed, in this stage. A row holding
   * {@code DISPATCH_DECLINED} (its own contract, plan or program carries a reason, so the table says no lane
   * runs it) is UNDECLARED on every path that declines it; a path that nonetheless admits it is reported
   * {@code MISSING:<observed tokens>} ({@code MISSING:-} when it needs none) and fails like any other MISSING.
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void programPrimitiveTableAndCheckAreConsistent() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final Set<String> tensorNames = new HashSet<>();
    final Set<String> exprNames = new HashSet<>();
    for (String line : report.split("\n")) {
      final Matcher decl = DECL_LINE.matcher(line);
      if (!decl.matches()) continue;
      if ("TENSOR".equals(decl.group(2))) tensorNames.add(decl.group(3));
      if ("EXPR".equals(decl.group(2))) exprNames.add(decl.group(3));
    }
    assertFalse(tensorNames.isEmpty(), "the report declares no TENSOR primitive names to validate PROGRAM_* tokens against");

    final Map<String, Boolean> declaredByKey = new LinkedHashMap<>();
    final Set<String> keysWithWhen = new HashSet<>();
    final Set<String> rowKeys = new HashSet<>();
    final Map<String, String> rowKinds = new HashMap<>();
    final Set<String> stagedRows = new HashSet<>();
    final Set<String> declinedRows = new HashSet<>();
    final Set<String> laneGatedKeys = new HashSet<>();
    // The slot rules (PROGRAM_PRIMITIVES_SLOT_RULE): each is the list of ROW conditions that must all hold. A row whose
    // PROGRAM_ROW holds every condition of a rule is slot gated: admission declines it before it consults the kind, so a
    // decline of it (or a comparison verdict on its not-DECLARED kind) is stated by the rule.
    final List<List<String>> slotRules = new ArrayList<>();
    final Set<String> slotGatedRows = new HashSet<>();
    final Set<String> otherRouteKeys = new HashSet<>();
    int declinedVerdicts = 0;
    final Map<String, Integer> pathsPerRow = new HashMap<>();
    final Set<String> checkKeys = new HashSet<>();
    final List<String> defects = new ArrayList<>();
    final List<String> nonMatch = new ArrayList<>();
    final List<String> missingLines = new ArrayList<>();
    // Comparison verdicts grouped by (kind, path, verdict): one line per distinct disagreement, with how
    // many (row, dtype) checks share it.
    final Map<String, Integer> comparisonGroups = new TreeMap<>();
    int match = 0;
    int missing = 0;
    int extra = 0;
    int undeclared = 0;
    int unobserved = 0;
    int checkLines = 0;
    int[] totals = null;

    for (String line : report.split("\n")) {
      if (!line.startsWith("PROGRAM_")) continue;
      Matcher m = PROGRAM_DECLARED_LINE.matcher(line);
      if (m.matches()) {
        final String key = m.group(1) + " " + m.group(2);
        if (!PROGRAM_KINDS.contains(m.group(1))) defects.add("unknown program kind: " + line);
        if (declaredByKey.put(key, Boolean.TRUE) != null) defects.add("duplicate (kind, presentation): " + line);
        checkTokenList(m.group(3), tensorNames, line, defects);
        checkExpressionList(m.group(4), exprNames, line, defects);
        checkExpressionList(m.group(5), null, line, defects);
        continue;
      }
      m = PROGRAM_UNDECLARED_LINE.matcher(line);
      if (m.matches()) {
        final String key = m.group(1) + " " + m.group(2);
        if (!PROGRAM_KINDS.contains(m.group(1))) defects.add("unknown program kind: " + line);
        if (declaredByKey.put(key, Boolean.FALSE) != null) defects.add("duplicate (kind, presentation): " + line);
        continue;
      }
      m = PROGRAM_WHEN_LINE.matcher(line);
      if (m.matches()) {
        final String key = m.group(1) + " " + m.group(2);
        if (!Boolean.TRUE.equals(declaredByKey.get(key)))
          defects.add("PROGRAM_PRIMITIVES_WHEN for a (kind, presentation) not DECLARED before it: " + line);
        keysWithWhen.add(key);
        final String[] conditions = m.group(3).split("&");
        final String[] sources = m.group(4).split("&");
        if (conditions.length != sources.length) {
          defects.add("condition and source lists differ in length: " + line);
        } else {
          for (int i = 0; i < conditions.length; i++) {
            final String expectedSource = PROGRAM_CONDITION_SOURCES.get(conditions[i]);
            if (expectedSource == null) defects.add("unknown condition " + conditions[i] + ": " + line);
            else if (!expectedSource.equals(sources[i]))
              defects.add("condition " + conditions[i] + " is " + expectedSource + ", the line says " + sources[i] + ": "
                  + line);
          }
        }
        checkTokenList(m.group(5), tensorNames, line, defects);
        checkExpressionList(m.group(6), exprNames, line, defects);
        checkExpressionList(m.group(7), null, line, defects);
        continue;
      }
      m = PROGRAM_LANE_LINE.matcher(line);
      if (m.matches()) {
        final String key = m.group(1) + " " + m.group(2);
        if (!declaredByKey.containsKey(key))
          defects.add("PROGRAM_PRIMITIVES_LANE for a (kind, presentation) with no PROGRAM_PRIMITIVES line before it: " + line);
        if (!laneGatedKeys.add(key)) defects.add("duplicate PROGRAM_PRIMITIVES_LANE: " + line);
        final boolean declines = "YES".equals(m.group(3));
        if (!declines && !"-".equals(m.group(4))) defects.add("LIFTED_BY without DECLINES YES: " + line);
        if (!declines && "-".equals(m.group(5)) && "-".equals(m.group(6)))
          defects.add("a PROGRAM_PRIMITIVES_LANE line that states nothing: " + line);
        // "No statement for a lane that holds X" belongs to an entry that states the other lanes.
        if (!"-".equals(m.group(6))) {
          if (!Boolean.TRUE.equals(declaredByKey.get(key))) defects.add("UNDECLARED_FOR on a not-DECLARED entry: " + line);
          otherRouteKeys.add(key);
        }
        for (String list : new String[] {m.group(4), m.group(5), m.group(6)}) {
          if ("-".equals(list)) continue;
          for (String condition : list.split(",")) {
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown condition " + condition + ": " + line);
            else if (!"LANE".equals(source)) defects.add("a lane prerequisite names a condition decided from the dispatch: " + line);
          }
        }
        continue;
      }
      m = PROGRAM_WHEN_LANE_LINE.matcher(line);
      if (m.matches()) {
        final String key = m.group(1) + " " + m.group(2);
        if (!declaredByKey.containsKey(key))
          defects.add("PROGRAM_PRIMITIVES_WHEN_LANE for a (kind, presentation) with no PROGRAM_PRIMITIVES line before it: " + line);
        laneGatedKeys.add(key);
        final String[] conditions = m.group(3).split("&");
        final String[] sources = m.group(4).split("&");
        if (conditions.length != sources.length) {
          defects.add("condition and source lists differ in length: " + line);
        } else {
          for (int i = 0; i < conditions.length; i++) {
            final String expectedSource = PROGRAM_CONDITION_SOURCES.get(conditions[i]);
            if (expectedSource == null) defects.add("unknown condition " + conditions[i] + ": " + line);
            else if (!expectedSource.equals(sources[i]))
              defects.add("condition " + conditions[i] + " is " + expectedSource + ", the line says " + sources[i] + ": "
                  + line);
          }
        }
        final boolean declines = "YES".equals(m.group(5));
        if (!declines && !"-".equals(m.group(6))) defects.add("LIFTED_BY without DECLINES YES: " + line);
        if (!declines && "-".equals(m.group(7))) defects.add("a PROGRAM_PRIMITIVES_WHEN_LANE line that states nothing: " + line);
        for (String list : new String[] {m.group(6), m.group(7)}) {
          if ("-".equals(list)) continue;
          for (String condition : list.split(",")) {
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown condition " + condition + ": " + line);
            else if (!"LANE".equals(source)) defects.add("a lane prerequisite names a condition decided from the dispatch: " + line);
          }
        }
        continue;
      }
      m = PROGRAM_SLOT_RULE_LINE.matcher(line);
      if (m.matches()) {
        final String[] conditions = m.group(1).split("&");
        final String[] sources = m.group(2).split("&");
        if (conditions.length != sources.length) {
          defects.add("condition and source lists differ in length: " + line);
        } else {
          for (int i = 0; i < conditions.length; i++) {
            final String expectedSource = PROGRAM_CONDITION_SOURCES.get(conditions[i]);
            if (expectedSource == null) defects.add("unknown condition " + conditions[i] + ": " + line);
            else if (!expectedSource.equals(sources[i]))
              defects.add("condition " + conditions[i] + " is " + expectedSource + ", the line says " + sources[i] + ": "
                  + line);
            // slotConditionsOf decides the allOf of a slot rule, a ROW condition.
            else if (!"ROW".equals(expectedSource)) defects.add("a slot rule names a condition that is not ROW: " + line);
          }
        }
        if ("-".equals(m.group(3))) defects.add("a slot rule that states no lane prerequisite: " + line);
        else {
          for (String condition : m.group(3).split(",")) {
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown condition " + condition + ": " + line);
            else if (!"LANE".equals(source)) defects.add("a slot rule's prerequisite names a condition decided from the dispatch: " + line);
          }
        }
        final List<String> rule = Arrays.asList(conditions);
        if (slotRules.contains(rule)) defects.add("duplicate PROGRAM_PRIMITIVES_SLOT_RULE: " + line);
        slotRules.add(rule);
        continue;
      }
      m = PROGRAM_ROW_LINE.matcher(line);
      if (m.matches()) {
        final String key = m.group(1) + " " + m.group(2);
        if (!rowKeys.add(key)) defects.add("duplicate PROGRAM_ROW: " + line);
        if (!PROGRAM_KINDS.contains(m.group(3))) defects.add("unknown program kind: " + line);
        rowKinds.put(key, m.group(3));
        final String conditions = m.group(4);
        // programConditionsOf has no designed throw: an ERROR here is a broken table, never a row fact.
        if (conditions.startsWith("ERROR:")) defects.add("programConditionsOf threw for a PROGRAM_ROW: " + line);
        if (!"-".equals(conditions) && !conditions.startsWith("ERROR:")) {
          final List<String> held = Arrays.asList(conditions.split(","));
          for (String condition : held) {
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown condition " + condition + ": " + line);
            else if ("LANE".equals(source)) defects.add("a PROGRAM_ROW names a LANE condition " + condition + ": " + line);
            if ("MATMUL_STAGED".equals(condition)) stagedRows.add(key);
            if ("DISPATCH_DECLINED".equals(condition)) declinedRows.add(key);
          }
          for (List<String> rule : slotRules)
            if (held.containsAll(rule)) slotGatedRows.add(key);
        }
        continue;
      }
      m = PROGRAM_CHECK_LINE.matcher(line);
      if (m.matches()) {
        checkLines++;
        final String rowKey = m.group(1) + " " + m.group(2);
        final String pathKey = rowKey + " " + m.group(3) + " " + m.group(4) + " " + m.group(5);
        if (!checkKeys.add(pathKey)) defects.add("duplicate PROGRAM_CHECK: " + line);
        if (!rowKeys.contains(rowKey)) defects.add("PROGRAM_CHECK has no PROGRAM_ROW for " + rowKey + ": " + line);
        pathsPerRow.merge(rowKey, 1, Integer::sum);
        final String verdict = m.group(6);
        final String kind = rowKinds.get(rowKey);
        final String presentation = "whole".equals(m.group(3)) ? "WHOLE" : "POSITION";
        final Boolean declared = kind == null ? null : declaredByKey.get(kind + " " + presentation);
        final boolean hasMissing = verdict.startsWith("MISSING:");
        final boolean hasExtra = verdict.startsWith("EXTRA:") || verdict.contains(";EXTRA:");
        if ("MATCH".equals(verdict)) {
          match++;
          if (!Boolean.TRUE.equals(declared)) defects.add("MATCH for a not-DECLARED (kind, presentation): " + line);
        } else if ("DECLINED".equals(verdict)) {
          // The table says this path's lane does not run the dispatch by translation, and the path declined it
          // too. That needs a stated reason: the row's own DISPATCH_DECLINED, a lane prerequisite of the (kind,
          // presentation), a slot rule the row holds, or a staged MATMUL row (one of its parts is declined).
          declinedVerdicts++;
          final boolean stated = declinedRows.contains(rowKey) || laneGatedKeys.contains(kind + " " + presentation)
              || slotGatedRows.contains(rowKey) || (STAGED_KINDS.contains(kind) && stagedRows.contains(rowKey));
          if (!stated) defects.add("DECLINED with no declared decline for the row or its (kind, presentation): " + line);
        } else if ("UNDECLARED".equals(verdict)) {
          undeclared++;
          nonMatch.add(line);
          // UNDECLARED ("no statement") under a DECLARED entry is allowed only for a MATMUL row whose own
          // PROGRAM_ROW names MATMUL_STAGED (one of its parts has an undeclared entry and programTokens fails closed
          // over d.matmulParts) and for an entry that states UNDECLARED_FOR (the path's lane takes a route the
          // entry does not transcribe). A part that THROWS is not this case: it arrives as
          // UNOBSERVED:programTokens-threw, a defect below. A declined dispatch is DECLINED or MISSING, never
          // UNDECLARED.
          final boolean undeclaredByItsRow = (STAGED_KINDS.contains(kind) && stagedRows.contains(rowKey))
              || otherRouteKeys.contains(kind + " " + presentation);
          if (!Boolean.FALSE.equals(declared) && !undeclaredByItsRow)
            defects.add("UNDECLARED for a DECLARED (kind, presentation): " + line);
        } else if (verdict.startsWith("UNOBSERVED:") && verdict.length() > "UNOBSERVED:".length()) {
          unobserved++;
          nonMatch.add(line);
          // The native side counts a declaration that threw as UNOBSERVED so it can never read as MATCH.
          // It is still a defect: neither programConditionsOf nor programTokens has a designed throw.
          if (verdict.startsWith("UNOBSERVED:conditions-threw:") || verdict.startsWith("UNOBSERVED:programTokens-threw:"))
            defects.add("computing the declaration threw: " + line);
        } else if (hasMissing || hasExtra) {
          for (String part : verdict.split(";")) {
            final int colon = part.indexOf(':');
            if (colon < 0 || !("MISSING".equals(part.substring(0, colon)) || "EXTRA".equals(part.substring(0, colon)))) {
              defects.add("unparseable verdict part " + part + ": " + line);
              continue;
            }
            checkTokenList(part.substring(colon + 1), tensorNames, line, defects);
          }
          if (hasMissing) {
            missing++;
            missingLines.add(line);
          }
          if (hasExtra) extra++;
          nonMatch.add(line);
          comparisonGroups.merge(kind + " " + m.group(3) + " REDUCE=" + m.group(4) + " CONTRACT=" + m.group(5) + " "
              + verdict, 1, Integer::sum);
          // A MISSING on a row or a (kind, presentation) the table declines is the decline claim contradicted,
          // whatever the kind's own declaration; it fails through missingLines below and is not also a
          // "not-DECLARED" defect.
          if (!Boolean.TRUE.equals(declared) && !declinedRows.contains(rowKey)
              && !slotGatedRows.contains(rowKey) && !laneGatedKeys.contains(kind + " " + presentation))
            defects.add("a comparison verdict for a not-DECLARED (kind, presentation): " + line);
        } else {
          defects.add("unknown PROGRAM_CHECK verdict: " + line);
        }
        continue;
      }
      m = PROGRAM_TOTALS_LINE.matcher(line);
      if (m.matches()) {
        assertTrue(totals == null, "duplicate PROGRAM_CHECK_TOTALS line: " + line);
        totals = new int[6];
        for (int i = 0; i < 6; i++) totals[i] = Integer.parseInt(m.group(i + 1));
        continue;
      }
      defects.add("unparseable PROGRAM_* line: " + line);
    }

    assertTrue(totals != null, "no PROGRAM_CHECK_TOTALS line found");
    assertFalse(slotRules.isEmpty(), "no PROGRAM_PRIMITIVES_SLOT_RULE line found");
    // Every kind appears with both presentations, nothing else does.
    final Set<String> kindsSeen = new HashSet<>();
    for (String key : declaredByKey.keySet()) kindsSeen.add(key.substring(0, key.indexOf(' ')));
    for (String kind : PROGRAM_KINDS) {
      for (String presentation : new String[] {"WHOLE", "POSITION"}) {
        if (!declaredByKey.containsKey(kind + " " + presentation))
          defects.add("kind " + kind + " has no PROGRAM_PRIMITIVES line for " + presentation);
      }
    }
    assertEquals(PROGRAM_KINDS.size(), kindsSeen.size(), "PROGRAM_PRIMITIVES kind count");
    for (Map.Entry<String, Boolean> entry : declaredByKey.entrySet()) {
      if (entry.getValue() && !keysWithWhen.contains(entry.getKey()))
        System.out.println("PROGRAM_PRIMITIVES note: DECLARED entry with no WHEN block: " + entry.getKey());
    }
    for (Map.Entry<String, Integer> entry : pathsPerRow.entrySet()) {
      if (entry.getValue() != 8) defects.add("PROGRAM_ROW " + entry.getKey() + " has " + entry.getValue()
          + " PROGRAM_CHECK lines, expected exactly 8");
    }
    for (String rowKey : rowKeys) {
      if (!pathsPerRow.containsKey(rowKey)) defects.add("PROGRAM_ROW " + rowKey + " has no PROGRAM_CHECK line");
    }
    final int[] counted = {match, missing, extra, undeclared, unobserved, declinedVerdicts};
    final String[] names = {"MATCH", "MISSING", "EXTRA", "UNDECLARED", "UNOBSERVED", "DECLINED"};
    for (int i = 0; i < 6; i++) {
      if (totals[i] != counted[i])
        defects.add("PROGRAM_CHECK_TOTALS " + names[i] + " says " + totals[i] + " but the lines say " + counted[i]);
    }
    // Printed before any assertion below, so a failing run still states what it measured.
    System.out.println("PROGRAM_CHECK totals: MATCH " + match + " MISSING " + missing + " EXTRA " + extra + " UNDECLARED "
        + undeclared + " UNOBSERVED " + unobserved + " DECLINED " + declinedVerdicts + " (checkLines=" + checkLines + ", rows="
        + rowKeys.size() + ")");
    for (Map.Entry<String, Integer> group : comparisonGroups.entrySet())
      System.out.println("PROGRAM_CHECK disagreement x" + group.getValue() + ": " + group.getKey());
    for (int i = 0; i < Math.min(40, nonMatch.size()); i++) System.out.println("PROGRAM_CHECK non-MATCH: " + nonMatch.get(i));

    assertTrue(checkLines > 0, "no PROGRAM_CHECK line found");
    assertTrue(defects.isEmpty(), "PROGRAM_* line(s) are inconsistent:\n" + String.join("\n", defects));

    // A DECLARED table that omits a token the program needs over-claims coverage.
    assertTrue(missingLines.isEmpty(), missingLines.size() + " PROGRAM_CHECK line(s) observed a token the DECLARED table "
        + "omits, or admitted a dispatch the table declines (MISSING:-); first " + Math.min(40, missingLines.size()) + ":\n"
        + String.join("\n", missingLines.subList(0, Math.min(40, missingLines.size()))));
  }

  private static final Pattern EXPR_CHECK_LINE = Pattern.compile(
      "^EXPR_CHECK (\\S+) (\\S+) (whole|streamed) REDUCE=(emit|expand) CONTRACT=(emit|expand) (\\S+)$");
  private static final Pattern EXPR_TOTALS_LINE = Pattern.compile(
      "^EXPR_CHECK_TOTALS MATCH (\\d+) MISSING (\\d+) EXTRA (\\d+) UNDECLARED (\\d+) UNOBSERVED (\\d+) DECLINED (\\d+)$");
  // EXPR_CHECK_FIELD_UNASKED <row> <ExprOp,...>: ops of the row's own KernelSpec fields no graph of programExprSources
  // holds (KernelPrimitiveConformance.cpp, the field-walk cross-check). The row's EXPR_CHECK lines decide each one.
  private static final Pattern EXPR_FIELD_UNASKED_LINE = Pattern.compile("^EXPR_CHECK_FIELD_UNASKED (\\S+) (\\S+)$");

  /**
   * The kinds whose expression sources ProgramPrimitives.h (programExprSources) states: ONE set, the union of every
   * kind exprSourcesOfKind in ProgramPrimitives.cpp declares (all 48 RowProgramKind values). Grown on purpose, one
   * kind at a time, as a kind's source function lands: a declared kind must agree with admission (no MISSING, no EXTRA)
   * and must never be UNDECLARED; every other kind is only counted. A declared kind may state an empty list (CAST, FILL,
   * SCALAR_FILL and PAGED_KV_APPEND: no expression graph); LINALG states the graphs of its
   * carried programs (LinalgTemplates.h) on POSITION and none on WHOLE; CTC states the graphs of its forward-backward
   * lattice (CtcLatticeTemplates.h ctcLatticeGraphUses) on both presentations, on a lane that carries the region of its
   * presentation (a streamed lane with the index bridge, a whole-space lane with the tensorized carried region) and
   * none on any other. OPTIMIZER_UPDATER is read from
   * updater_stage::Walk's own ask sink (UpdaterStageHooks.h Walk::recordAsksTo).
   */
  private static final Set<String> EXPR_DECLARED_KINDS =
      new HashSet<>(
          Arrays.asList(
              // The pilot kinds.
              "MAP", "REDUCE", "CAST", "FILL", "SCALAR_FILL",
              // The contraction family.
              "MATMUL", "ROW_GRAPH", "EINSUM", "TRIANGULAR_SOLVE", "DENSE_RECURRENCE",
              // The normalisation, loss and attention programs.
              "NORM", "LOSS_REDUCTION", "ATTENTION", "ATTENTION_BP",
              // The position and shape-constant kinds.
              "LAYOUT", "EYE", "SHAPE_METADATA", "DTYPE_LIMIT", "LINSPACE", "ARITHMETIC_SEQUENCE", "ONE_HOT",
              "SEQUENCE_MASK", "BROADCAST_SHAPE", "REDUCTION_SHAPE", "ROTATION", "POSITION_BIAS",
              // The indexed-write families and the cache / movement families.
              "ORDER", "COMPACTION", "SCATTER_INDEX", "SCATTER_UPDATE", "TAD_SLOT_MOVE", "INDEPENDENT_COPY",
              "PAGED_KV_APPEND", "KV_CACHE_UPDATE", "KV_SCATTER", "KV_SCATTER_DYNAMIC", "VISION_EMBEDDING_MERGE",
              // The scan, spatial-transform, linear-algebra and CTC lattice kinds.
              "SCAN", "RECURRENT_SCAN", "SPATIAL_TRANSFORM", "LINALG", "CTC",
              // The token programs, the window program, the convolution schedule and the random walk.
              "TOKEN_FILTER", "TOKEN_SAMPLER", "WINDOW", "CONVOLUTION", "RANDOM_GENERATION",
              // The optimizer-updater walk.
              "OPTIMIZER_UPDATER"));

  /**
   * The expression half of the program-primitive table: {@code EXPR_CHECK} lines compare the ExprOps real admission asks
   * of the lane's expression table (recorded) with the ones the central walk asks over the graphs
   * programExprSources states (derived). Asserts the totals equal the counted lines, that every {@code PROGRAM_CHECK}
   * has exactly one {@code EXPR_CHECK}, that MATCH only ever appears for a declared kind, and that a declared kind
   * has no MISSING, no EXTRA, no UNDECLARED and no derivation failure. Other kinds' lines are counted and the first
   * 40 non-MATCH lines are printed.
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void programExpressionSourcesAgreeWithAdmission() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final Map<String, String> kindByRowDtype = new HashMap<>();
    final Map<String, Integer> programChecksPerRowDtype = new HashMap<>();
    final Map<String, Integer> exprChecksPerRowDtype = new HashMap<>();
    final Set<String> exprPathKeys = new HashSet<>();
    final List<String> defects = new ArrayList<>();
    final List<String> nonMatch = new ArrayList<>();
    int match = 0;
    int missing = 0;
    int extra = 0;
    int undeclared = 0;
    int unobserved = 0;
    int declined = 0;
    int exprLines = 0;
    int[] totals = null;
    // The field-walk cross-check: per row, the field ops no source holds, and what the row's EXPR_CHECK paths observed
    // (how many paths reached a comparison, and every op the recording table saw that the derivation lacked).
    final Map<String, Set<String>> fieldUnaskedByRow = new LinkedHashMap<>();
    final Map<String, Integer> observedPathsByRow = new HashMap<>();
    final Map<String, Set<String>> recordedMissingByRow = new HashMap<>();
    for (String line : report.split("\n")) {
      Matcher m = PROGRAM_ROW_LINE.matcher(line);
      if (m.matches()) {
        kindByRowDtype.put(m.group(1) + " " + m.group(2), m.group(3));
        continue;
      }
      m = EXPR_FIELD_UNASKED_LINE.matcher(line);
      if (m.matches()) {
        if (fieldUnaskedByRow.put(m.group(1), new TreeSet<>(Arrays.asList(m.group(2).split(",")))) != null)
          defects.add("duplicate EXPR_CHECK_FIELD_UNASKED row: " + line);
        continue;
      }
      m = PROGRAM_CHECK_LINE.matcher(line);
      if (m.matches()) {
        programChecksPerRowDtype.merge(m.group(1) + " " + m.group(2), 1, Integer::sum);
        continue;
      }
      m = EXPR_TOTALS_LINE.matcher(line);
      if (m.matches()) {
        assertTrue(totals == null, "duplicate EXPR_CHECK_TOTALS line: " + line);
        totals = new int[6];
        for (int i = 0; i < 6; i++) totals[i] = Integer.parseInt(m.group(i + 1));
        continue;
      }
      if (!line.startsWith("EXPR_CHECK")) continue;
      m = EXPR_CHECK_LINE.matcher(line);
      if (!m.matches()) {
        defects.add("unparseable EXPR_CHECK line: " + line);
        continue;
      }
      exprLines++;
      final String rowDtype = m.group(1) + " " + m.group(2);
      exprChecksPerRowDtype.merge(rowDtype, 1, Integer::sum);
      final String pathKey = rowDtype + " " + m.group(3) + " " + m.group(4) + " " + m.group(5);
      if (!exprPathKeys.add(pathKey)) defects.add("duplicate EXPR_CHECK path: " + line);
      final String verdict = m.group(6);
      final String kind = kindByRowDtype.get(rowDtype);
      final boolean declaredKind = kind != null && EXPR_DECLARED_KINDS.contains(kind);
      if (kind == null) defects.add("EXPR_CHECK for a row/dtype with no preceding PROGRAM_ROW: " + line);
      if ("MATCH".equals(verdict) || verdict.startsWith("MISSING:") || verdict.startsWith("EXTRA:"))
        observedPathsByRow.merge(m.group(1), 1, Integer::sum);
      if (verdict.startsWith("MISSING:")) {
        final int end = verdict.indexOf(';');
        recordedMissingByRow.computeIfAbsent(m.group(1), key -> new TreeSet<>())
            .addAll(Arrays.asList(verdict.substring("MISSING:".length(), end < 0 ? verdict.length() : end).split(",")));
      }
      if ("MATCH".equals(verdict)) {
        match++;
        if (!declaredKind) defects.add("MATCH for a kind programExprSources does not declare (" + kind + "): " + line);
        continue;
      }
      nonMatch.add(line);
      if ("DECLINED".equals(verdict)) {
        declined++;
      } else if ("UNDECLARED".equals(verdict)) {
        undeclared++;
        if (declaredKind) defects.add("UNDECLARED for a declared kind (" + kind + "): " + line);
      } else if (verdict.startsWith("UNOBSERVED:")) {
        unobserved++;
        // A derivation failure on a declared kind is a transcription defect: the source graph the table states was
        // declined by the very walk admission runs.
        if (declaredKind && verdict.contains("derive-"))
          defects.add("derivation failed for a declared kind (" + kind + "): " + line);
      } else if (verdict.startsWith("MISSING:") || verdict.startsWith("EXTRA:")) {
        // MISSING;EXTRA counts in both, like PROGRAM_CHECK.
        if (verdict.startsWith("MISSING:")) missing++;
        if (verdict.contains("EXTRA:")) extra++;
        if (declaredKind) defects.add("declared kind (" + kind + ") disagrees with admission: " + line);
      } else {
        defects.add("unknown EXPR_CHECK verdict: " + line);
      }
    }

    assertTrue(totals != null, "no EXPR_CHECK_TOTALS line found");
    assertTrue(exprLines > 0, "no EXPR_CHECK line found");
    final int[] counted = {match, missing, extra, undeclared, unobserved, declined};
    final String[] names = {"MATCH", "MISSING", "EXTRA", "UNDECLARED", "UNOBSERVED", "DECLINED"};
    for (int i = 0; i < 6; i++) {
      if (totals[i] != counted[i])
        defects.add("EXPR_CHECK_TOTALS " + names[i] + " says " + totals[i] + " but the lines say " + counted[i]);
    }
    for (Map.Entry<String, Integer> entry : programChecksPerRowDtype.entrySet()) {
      final Integer exprChecks = exprChecksPerRowDtype.get(entry.getKey());
      if (exprChecks == null || !exprChecks.equals(entry.getValue()))
        defects.add("PROGRAM_ROW " + entry.getKey() + " has " + entry.getValue() + " PROGRAM_CHECK line(s) but "
            + (exprChecks == null ? 0 : exprChecks) + " EXPR_CHECK line(s)");
    }
    for (String rowDtype : exprChecksPerRowDtype.keySet()) {
      if (!programChecksPerRowDtype.containsKey(rowDtype))
        defects.add("EXPR_CHECK row/dtype " + rowDtype + " has no PROGRAM_CHECK line");
    }
    // A field op no source holds is a table defect when the recorded run saw admission ask it (MISSING on the row), and
    // undecided when no path of the row reached a comparison; otherwise admission never asks it as an expression (the
    // dispatch rewrote it away, or it is a fold step's root asked as the REDUCE token's monoid) and the line states it.
    for (Map.Entry<String, Set<String>> entry : fieldUnaskedByRow.entrySet()) {
      final String row = entry.getKey();
      if (observedPathsByRow.getOrDefault(row, 0) == 0) {
        defects.add("EXPR_CHECK_FIELD_UNASKED " + row + " " + entry.getValue()
            + ": no EXPR_CHECK path of the row was observed, so the recorded run cannot decide these field ops");
        continue;
      }
      final Set<String> asked = new TreeSet<>(entry.getValue());
      asked.retainAll(recordedMissingByRow.getOrDefault(row, new HashSet<>()));
      if (!asked.isEmpty())
        defects.add("EXPR_CHECK_FIELD_UNASKED " + row + " " + asked
            + ": admission asks these field ops (recorded MISSING) and no graph of programExprSources holds them");
    }
    System.out.println("EXPR_CHECK_FIELD_UNASKED rows: " + fieldUnaskedByRow);
    // Printed before the assertion, so a failing run still states what it measured.
    System.out.println("EXPR_CHECK totals: MATCH " + match + " MISSING " + missing + " EXTRA " + extra + " UNDECLARED "
        + undeclared + " UNOBSERVED " + unobserved + " DECLINED " + declined + " (lines=" + exprLines + ")");
    for (int i = 0; i < Math.min(40, nonMatch.size()); i++) System.out.println("EXPR_CHECK non-MATCH: " + nonMatch.get(i));
    assertTrue(defects.isEmpty(), "EXPR_* line(s) are inconsistent:\n" + String.join("\n", defects));
  }

  private static final Pattern ROWFACT_LINE = Pattern.compile("^ROWFACT (\\S+) (\\S+) (\\S+) (\\S+)$");
  // The two statics the ACL derived-helper filter decides on, one line per row (not per dtype group): BODY is
  // KernelSpec::hasBody, BODY_INPUTS the number of distinct INPUT indices in the body (1 = the filter's single-tensor
  // test; `-` iff BODY=no), OUTPUTS the registered op descriptor's getNumberOfOutputs() (0 = no resolvable op or a
  // variable count; the consumer declines every count other than 1).
  private static final Pattern ROWSTATIC_LINE =
      Pattern.compile("^ROWSTATIC (\\S+) BODY=(yes|no) BODY_INPUTS=([0-9]+|-) OUTPUTS=([0-9]+)$");
  private static final Pattern ROWREGION_LINE = Pattern.compile("^ROWREGION (\\S+) (\\S+) (\\S+)$");
  private static final Pattern ROWREGION_PART_LINE = Pattern.compile("^ROWREGION_PART (\\S+) (\\S+) ([0-9]+) (\\S+)$");
  private static final Pattern ROWTOKENS_LINE =
      Pattern.compile("^ROWTOKENS (\\S+) (\\S+) (WHOLE|POSITION) (\\S+) (\\S+)$");
  private static final Set<String> ROWTOKENS_STATES =
      new HashSet<>(Arrays.asList("UNDECLARED:KIND", "UNDECLARED:STAGED_PART", "DECLINED:DISPATCH", "DECLINED:PRESENTATION",
          "DECLINED:LANE_PREREQUISITE"));
  // ROWFACTS_FORMAT 2: ROWEXPR and ROWEXPR_TEMPLATE are 6-field lines in their own dtype partitions, per
  // (presentation, lane set), derived from the program the dispatch builds; ROWEXPR_UNDECLARED states why a dtype's
  // expression columns are UNDECLARED; ROWUNDERIVED is the only line of a row whose central program is UNDERIVED.
  private static final Pattern ROWEXPR_LINE =
      Pattern.compile("^ROWEXPR (\\S+) (\\S+) (WHOLE|POSITION) (\\S+) (\\S+)$");
  private static final Pattern ROWEXPR_TEMPLATE_LINE =
      Pattern.compile("^ROWEXPR_TEMPLATE (\\S+) (\\S+) (WHOLE|POSITION) (\\S+) (\\S+)$");
  private static final Pattern ROWEXPR_UNDECLARED_LINE = Pattern.compile("^ROWEXPR_UNDECLARED (\\S+) (\\S+) (\\S+)$");
  private static final Pattern ROWUNDERIVED_LINE = Pattern.compile("^ROWUNDERIVED (\\S+) (\\S+)$");
  // A PRIMITIVE_CLOSURE ROW line of a row the report calls UNDERIVED: its last field is UNDERIVED:<reason>.
  private static final Pattern CLOSURE_UNDERIVED_LINE = Pattern.compile("^PRIMITIVE_CLOSURE ROW (\\S+) .* UNDERIVED:(\\S+)$");
  private static final Pattern ROWTYPES_LINE =
      Pattern.compile("^ROWTYPES (\\S+) ([A-Z][A-Z0-9_]*) ([A-Z][A-Z0-9_]*) (\\S+)$");
  private static final Pattern ROWTYPES_PART_LINE =
      Pattern.compile("^ROWTYPES_PART (\\S+) ([0-9]+) ([A-Z][A-Z0-9_]*) ([A-Z][A-Z0-9_]*) (\\S+)$");
  private static final Pattern ROWMONOID_LINE =
      Pattern.compile("^ROWMONOID (\\S+) (\\S+) (WHOLE|POSITION) (\\S+) (\\S+)$");
  private static final Pattern ROWFACTS_LANE_LINE =
      Pattern.compile("^ROWFACTS_LANE ([A-Z][A-Z0-9_]*) (TYPE|PER_CALL) (\\S+)$");
  // The lane conditions a lane decides for each call, and the exclusive groups of lane conditions.
  private static final Set<String> PER_CALL_LANE_CONDITIONS = new HashSet<>(Arrays.asList(
      "CONTRACT_EXPANDED_FOR_CALL", "LANE_WHOLE_SPACE_COORDINATES_FOR_CALL", "COMPACTION_SELECT_BY_OPERANDS_FOR_CALL",
      "COMPACTION_SELECT_BY_POSITION_FOR_CALL", "FOLD_ORDER_CHUNKED_FOR_CALL", "CONTRACT_STATEMENT_USED_FOR_CALL",
      "MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL"));
  private static final Map<String, String> LANE_CONDITION_GROUPS = new HashMap<>();
  static {
    LANE_CONDITION_GROUPS.put("LANE_FOLD_ORDER_HOST_CHUNKS", "FOLD_ORDER");
    LANE_CONDITION_GROUPS.put("LANE_FOLD_ORDER_DEVICE_BLOCK", "FOLD_ORDER");
    LANE_CONDITION_GROUPS.put("COMPACTION_SELECT_BY_OPERANDS_FOR_CALL", "COMPACTION_SELECT");
    LANE_CONDITION_GROUPS.put("COMPACTION_SELECT_BY_POSITION_FOR_CALL", "COMPACTION_SELECT");
  }
  // One REDUCE legality pair: <MONOID>@<ACCUMULATOR dtype label>.
  private static final Pattern ROWMONOID_PAIR = Pattern.compile("^[A-Z][A-Z0-9_]*@[A-Z][A-Z0-9_]*$");

  /**
   * The lines of one expression column ({@code ROWEXPR} or {@code ROWEXPR_TEMPLATE}), each its own dtype partition like
   * {@code ROWMONOID}: a (row, dtype, presentation) is in exactly one partition, a partition's lines are exactly the
   * subsets of the lane conditions they name, and a dtype is {@code UNDECLARED} on every line or on none.
   */
  private static final class ExprColumnLines {
    final String tag;
    final Set<String> keys = new HashSet<>();
    final Map<String, Set<String>> laneSets = new LinkedHashMap<>();
    final Map<String, Set<String>> partitionsOfRowDtype = new HashMap<>();
    final Map<String, Set<String>> answersOfRowDtype = new HashMap<>();
    int lines = 0;

    ExprColumnLines(String tag) {
      this.tag = tag;
    }

    void accept(Matcher m, String line, Set<String> exprNames, Set<String> laneNamesUsed, List<String> defects) {
      lines++;
      final String partition = m.group(1) + " " + m.group(2);
      final String laneSet = m.group(4);
      if (!"-".equals(laneSet)) {
        for (String condition : laneSet.split("&")) {
          laneNamesUsed.add(condition);
          final String source = PROGRAM_CONDITION_SOURCES.get(condition);
          if (source == null) defects.add("unknown lane-set condition " + condition + ": " + line);
          else if (!"LANE".equals(source)) defects.add("a lane set names a condition decided from the dispatch: " + line);
        }
      }
      if (!keys.add(partition + " " + m.group(3) + " " + laneSet))
        defects.add("duplicate (partition, presentation, lane set): " + line);
      laneSets.computeIfAbsent(partition + " " + m.group(3), key -> new HashSet<>()).add(laneSet);
      final String answer = m.group(5);
      if (!"-".equals(answer) && !"UNDECLARED".equals(answer)) {
        for (String name : answer.split(",")) {
          if (!exprNames.contains(name)) defects.add("unknown ExprOp name " + name + ": " + line);
        }
      }
      for (String dtype : m.group(2).split(",")) {
        // A partition holds one line per lane set, so the same partition recurs here; a (row, dtype, presentation) in
        // more than one partition is the size check below.
        partitionsOfRowDtype.computeIfAbsent(m.group(1) + " " + dtype + " " + m.group(3), key -> new HashSet<>())
            .add(m.group(2));
        answersOfRowDtype.computeIfAbsent(m.group(1) + " " + dtype, key -> new HashSet<>()).add(answer);
      }
    }

    void finish(Set<String> rowDtypes, Set<String> undeclaredRowDtypes, List<String> defects) {
      for (String key : rowDtypes) {
        for (String presentation : Arrays.asList("WHOLE", "POSITION")) {
          final Set<String> partitions = partitionsOfRowDtype.get(key + " " + presentation);
          if (partitions == null) defects.add("a ROWFACT (row, dtype) in no " + tag + " partition on " + presentation + ": " + key);
          else if (partitions.size() != 1)
            defects.add("a ROWFACT (row, dtype) in " + partitions.size() + " " + tag + " partitions on " + presentation + ": "
                + key + " " + partitions);
        }
        final Set<String> answers = answersOfRowDtype.getOrDefault(key, new HashSet<>());
        if (undeclaredRowDtypes.contains(key)) {
          if (!(answers.size() == 1 && answers.contains("UNDECLARED")))
            defects.add(tag + " of a dtype named by ROWEXPR_UNDECLARED must be UNDECLARED and nothing else: " + key + " " + answers);
        } else if (answers.contains("UNDECLARED")) {
          defects.add(tag + " is UNDECLARED for a dtype no ROWEXPR_UNDECLARED line explains: " + key);
        }
      }
      for (String key : partitionsOfRowDtype.keySet()) {
        if (!rowDtypes.contains(key.substring(0, key.lastIndexOf(' '))))
          defects.add("a " + tag + " (row, dtype, presentation) in no ROWFACT group: " + key);
      }
      for (Map.Entry<String, Set<String>> entry : laneSets.entrySet()) {
        final Set<String> names = new HashSet<>();
        for (String laneSet : entry.getValue()) {
          if (!"-".equals(laneSet)) names.addAll(Arrays.asList(laneSet.split("&")));
        }
        if (!entry.getValue().contains("-")) defects.add("no " + tag + " line for the empty lane set: " + entry.getKey());
        if (entry.getValue().size() != (1 << names.size()))
          defects.add(tag + " lane sets " + new TreeSet<>(entry.getValue()) + " are not every subset of " + new TreeSet<>(names)
              + ": " + entry.getKey());
      }
    }
  }

  /**
   * The row-facts lines ({@code ROWFACT} / {@code ROWREGION} / {@code ROWEXPR} / {@code ROWTOKENS} /
   * {@code ROWTYPES} / {@code ROWSTATIC}, the content of {@code libnd4j/KERNELSPEC_ROW_FACTS.<artifact>.txt}, ROWFACTS_FORMAT 2) are
   * what a reader joins with lane and delegation declarations to answer coverage without loading an artifact, so
   * they are parsed strictly:
   * a {@code ROWFACT_ERROR} line, an unknown kind, condition, token, expression op or answer state, a ROW /
   * DTYPE / SHAPE condition in a lane set (or a LANE condition among a row's own conditions), a (row, dtype)
   * that has a {@code PROGRAM_ROW} line and no group or more than one (a row the report calls UNDERIVED has a
   * {@code ROWUNDERIVED} line, no group, and its reason equals the {@code PRIMITIVE_CLOSURE ROW} line's), a group whose
   * kind or conditions differ
   * from its {@code PROGRAM_ROW} lines, a group with no line for the empty lane set on either presentation, a
   * duplicate (group, presentation, lane set), a (row, dtype, presentation) in no {@code ROWEXPR} or
   * {@code ROWEXPR_TEMPLATE} partition or in more than one, an expression column UNDECLARED for a dtype no
   * {@code ROWEXPR_UNDECLARED} line names (or the reverse), a
   * (row, dtype) in no {@code ROWTYPES} class or in more than one, or a staged (row, dtype) whose
   * {@code ROWTYPES_PART} lines do not cover exactly the parts its group's {@code ROWREGION_PART} lines number,
   * a row with a ROWFACT group and no {@code ROWSTATIC} line (or the reverse, or more than one), and a
   * {@code ROWSTATIC} line whose {@code BODY=yes} has no numeric {@code BODY_INPUTS} or whose {@code BODY=no} has
   * one, all fail ({@code OUTPUTS} is any non-negative number: 0 states an unresolvable or variable output count,
   * which the consumer declines like every count other than 1).
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void rowFactLinesAreWellFormed() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final Set<String> tensorNames = new HashSet<>();
    final Map<String, String> programRows = new LinkedHashMap<>();
    final List<String> defects = new ArrayList<>();
    final Map<String, String> groupOfRowDtype = new HashMap<>();
    final Map<String, String> factOfGroup = new LinkedHashMap<>();
    final Set<String> tokenKeys = new HashSet<>();
    final Map<String, Integer> answerClasses = new TreeMap<>();
    final Set<String> regionGroups = new HashSet<>();
    final Map<String, Integer> partsOfGroup = new HashMap<>();
    final Map<String, Integer> regionClasses = new TreeMap<>();
    final Set<String> exprNames = new HashSet<>();
    final ExprColumnLines exprColumn = new ExprColumnLines("ROWEXPR");
    final ExprColumnLines templateColumn = new ExprColumnLines("ROWEXPR_TEMPLATE");
    // ROWEXPR_UNDECLARED: the "<row> <dtype>" pairs whose expression columns are UNDECLARED; ROWUNDERIVED: the rows with
    // no central program and the reason each states, against the PRIMITIVE_CLOSURE ROW lines' UNDERIVED reasons.
    final Set<String> undeclaredRowDtypes = new HashSet<>();
    final Map<String, String> underivedRows = new LinkedHashMap<>();
    final Map<String, String> closureUnderived = new LinkedHashMap<>();
    final Map<String, String> typesOfRowDtype = new HashMap<>();
    final Map<String, Set<Integer>> partTypesOfRowDtype = new HashMap<>();
    final Map<String, Integer> typeClasses = new TreeMap<>();
    // ROWMONOID: a partition is "<row> <dtypes>"; its lines are keyed by (partition, presentation, lane set).
    final Set<String> monoidKeys = new HashSet<>();
    final Map<String, Set<String>> monoidLaneSets = new LinkedHashMap<>();
    final Map<String, Set<String>> monoidPartitionsOfRowDtype = new HashMap<>();
    int monoidLines = 0;
    // ROWFACTS_LANE: the lane vocabulary in report order, and the lane-set names the ROWTOKENS / ROWMONOID lines use.
    final List<String> laneVocabulary = new ArrayList<>();
    final Set<String> laneNamesUsed = new HashSet<>();
    int factLines = 0;
    int tokenLines = 0;
    // ROWSTATIC: the rows that state one (a row states it at most once) and the rows that have a ROWFACT group.
    final Set<String> staticRows = new HashSet<>();
    final Set<String> factRows = new HashSet<>();

    final String[] lines = report.split("\n");
    for (String line : lines) {
      final Matcher decl = DECL_LINE.matcher(line);
      if (decl.matches() && "TENSOR".equals(decl.group(2))) tensorNames.add(decl.group(3));
      if (decl.matches() && "EXPR".equals(decl.group(2))) exprNames.add(decl.group(3));
      final Matcher row = PROGRAM_ROW_LINE.matcher(line);
      if (row.matches()) programRows.put(row.group(1) + " " + row.group(2), row.group(3) + " " + row.group(4));
      final Matcher underived = CLOSURE_UNDERIVED_LINE.matcher(line);
      if (underived.matches()) closureUnderived.put(underived.group(1), underived.group(2));
    }
    assertFalse(tensorNames.isEmpty(), "the report declares no TENSOR primitive names to validate ROWTOKENS against");
    assertFalse(exprNames.isEmpty(), "the report declares no EXPR primitive names to validate ROWEXPR against");

    for (String line : lines) {
      if (!line.startsWith("ROWFACT") && !line.startsWith("ROWTOKENS ") && !line.startsWith("ROWREGION")
          && !line.startsWith("ROWEXPR") && !line.startsWith("ROWTYPES") && !line.startsWith("ROWMONOID ")
          && !line.startsWith("ROWSTATIC ") && !line.startsWith("ROWUNDERIVED ")) continue;
      // The report's artifact line is checked by rowFactsFileIsCurrent.
      if (line.startsWith("ROWFACTS_ARTIFACT ")) continue;
      if (line.startsWith("ROWFACT_ERROR ")) {
        defects.add("row facts could not be computed: " + line);
        continue;
      }
      Matcher m = ROWFACTS_LANE_LINE.matcher(line);
      if (m.matches()) {
        final String condition = m.group(1);
        laneVocabulary.add(condition);
        if (!"LANE".equals(PROGRAM_CONDITION_SOURCES.get(condition)))
          defects.add("a ROWFACTS_LANE line for a condition that is not a LANE condition: " + line);
        final String expectedScope = PER_CALL_LANE_CONDITIONS.contains(condition) ? "PER_CALL" : "TYPE";
        if (!expectedScope.equals(m.group(2))) defects.add("a ROWFACTS_LANE scope that is not " + expectedScope + ": " + line);
        final String expectedGroup = LANE_CONDITION_GROUPS.getOrDefault(condition, "-");
        if (!expectedGroup.equals(m.group(3))) defects.add("a ROWFACTS_LANE group that is not " + expectedGroup + ": " + line);
        continue;
      }
      m = ROWTYPES_PART_LINE.matcher(line);
      if (m.matches()) {
        final int part = Integer.parseInt(m.group(2));
        for (String dtype : m.group(5).split(",")) {
          if (!partTypesOfRowDtype.computeIfAbsent(m.group(1) + " " + dtype, key -> new HashSet<>()).add(part))
            defects.add("a (row, part, dtype) in more than one ROWTYPES_PART class (" + dtype + "): " + line);
        }
        continue;
      }
      m = ROWMONOID_LINE.matcher(line);
      if (m.matches()) {
        monoidLines++;
        final String partition = m.group(1) + " " + m.group(2);
        final String laneSet = m.group(4);
        if (!"-".equals(laneSet)) {
          for (String condition : laneSet.split("&")) {
            laneNamesUsed.add(condition);
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown lane-set condition " + condition + ": " + line);
            else if (!"LANE".equals(source)) defects.add("a lane set names a condition decided from the dispatch: " + line);
          }
        }
        if (!monoidKeys.add(partition + " " + m.group(3) + " " + laneSet))
          defects.add("duplicate (partition, presentation, lane set): " + line);
        monoidLaneSets.computeIfAbsent(partition + " " + m.group(3), key -> new HashSet<>()).add(laneSet);
        final String answer = m.group(5);
        if (!"-".equals(answer) && !"UNDECLARED".equals(answer) && !"DECLINED:DISPATCH".equals(answer)) {
          for (String pair : answer.split(",")) {
            if (!ROWMONOID_PAIR.matcher(pair).matches())
              defects.add("a ROWMONOID answer that is not MONOID@ACCUMULATOR (" + pair + "): " + line);
          }
        }
        for (String dtype : m.group(2).split(",")) {
          // A partition holds one line per lane set, so the same partition recurs here; a (row, dtype, presentation) in
          // more than one partition is the size check after the loop.
          monoidPartitionsOfRowDtype.computeIfAbsent(m.group(1) + " " + dtype + " " + m.group(3), key -> new HashSet<>())
              .add(m.group(2));
        }
        continue;
      }
      m = ROWTYPES_LINE.matcher(line);
      if (m.matches()) {
        typeClasses.merge(m.group(2) + "/" + m.group(3), 1, Integer::sum);
        for (String dtype : m.group(4).split(",")) {
          if (typesOfRowDtype.put(m.group(1) + " " + dtype, m.group(2) + " " + m.group(3)) != null)
            defects.add("a (row, dtype) in more than one ROWTYPES class (" + dtype + "): " + line);
        }
        continue;
      }
      m = ROWEXPR_TEMPLATE_LINE.matcher(line);
      if (m.matches()) {
        templateColumn.accept(m, line, exprNames, laneNamesUsed, defects);
        continue;
      }
      m = ROWEXPR_UNDECLARED_LINE.matcher(line);
      if (m.matches()) {
        for (String dtype : m.group(2).split(",")) {
          if (!undeclaredRowDtypes.add(m.group(1) + " " + dtype))
            defects.add("a (row, dtype) in more than one ROWEXPR_UNDECLARED line (" + dtype + "): " + line);
        }
        continue;
      }
      m = ROWUNDERIVED_LINE.matcher(line);
      if (m.matches()) {
        if (underivedRows.put(m.group(1), m.group(2)) != null) defects.add("more than one ROWUNDERIVED line for a row: " + line);
        continue;
      }
      m = ROWEXPR_LINE.matcher(line);
      if (m.matches()) {
        exprColumn.accept(m, line, exprNames, laneNamesUsed, defects);
        continue;
      }
      m = ROWREGION_PART_LINE.matcher(line);
      if (m.matches()) {
        final String group = m.group(1) + " " + m.group(2);
        if (!regionGroups.contains(group)) defects.add("ROWREGION_PART before / without its ROWREGION line: " + line);
        // Parts are numbered from 0 in order, with no gap.
        final int expectedPart = partsOfGroup.merge(group, 1, Integer::sum) - 1;
        if (Integer.parseInt(m.group(3)) != expectedPart)
          defects.add("ROWREGION_PART index out of order (expected " + expectedPart + "): " + line);
        final String region = m.group(4);
        if (region.startsWith("NONE:") ? region.length() == "NONE:".length() : !region.matches("[A-Z][A-Z0-9_]*/[0-9]+"))
          defects.add("a ROWREGION_PART that is neither <KEY>/<revision> nor NONE:<reason>: " + line);
        continue;
      }
      m = ROWREGION_LINE.matcher(line);
      if (m.matches()) {
        final String group = m.group(1) + " " + m.group(2);
        if (!factOfGroup.containsKey(group)) defects.add("ROWREGION before / without its ROWFACT group: " + line);
        if (!regionGroups.add(group)) defects.add("more than one ROWREGION line for a group: " + line);
        final String region = m.group(3);
        if (region.startsWith("NONE:") ? region.length() == "NONE:".length() : !region.matches("[A-Z][A-Z0-9_]*/[0-9]+"))
          defects.add("a ROWREGION that is neither <KEY>/<revision> nor NONE:<reason>: " + line);
        regionClasses.merge(region.startsWith("NONE:") ? "NONE" : region, 1, Integer::sum);
        continue;
      }
      m = ROWSTATIC_LINE.matcher(line);
      if (m.matches()) {
        if (!staticRows.add(m.group(1))) defects.add("more than one ROWSTATIC line for a row: " + line);
        final boolean body = "yes".equals(m.group(2));
        final boolean bodyInputsNumeric = !"-".equals(m.group(3));
        if (body != bodyInputsNumeric)
          defects.add("ROWSTATIC BODY=" + m.group(2) + " disagrees with BODY_INPUTS=" + m.group(3) + ": " + line);
        continue;
      }
      m = ROWFACT_LINE.matcher(line);
      if (m.matches()) {
        factLines++;
        factRows.add(m.group(1));
        final String group = m.group(1) + " " + m.group(2);
        if (!PROGRAM_KINDS.contains(m.group(3))) defects.add("unknown program kind: " + line);
        if (!"-".equals(m.group(4))) {
          for (String condition : m.group(4).split(",")) {
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown condition " + condition + ": " + line);
            else if ("LANE".equals(source)) defects.add("a LANE condition among a row's own conditions: " + line);
          }
        }
        if (factOfGroup.put(group, m.group(3) + " " + m.group(4)) != null) defects.add("duplicate ROWFACT group: " + line);
        for (String dtype : m.group(2).split(",")) {
          final String key = m.group(1) + " " + dtype;
          if (groupOfRowDtype.put(key, group) != null) defects.add("a (row, dtype) in more than one ROWFACT group: " + line);
          final String programRow = programRows.get(key);
          if (programRow == null) defects.add("a ROWFACT dtype with no PROGRAM_ROW line (" + dtype + "): " + line);
          else if (!programRow.equals(m.group(3) + " " + m.group(4)))
            defects.add("ROWFACT disagrees with PROGRAM_ROW " + key + " " + programRow + ": " + line);
        }
        continue;
      }
      m = ROWTOKENS_LINE.matcher(line);
      if (m.matches()) {
        tokenLines++;
        final String group = m.group(1) + " " + m.group(2);
        if (!factOfGroup.containsKey(group)) defects.add("ROWTOKENS before / without its ROWFACT group: " + line);
        if (!"-".equals(m.group(4))) {
          for (String condition : m.group(4).split("&")) {
            laneNamesUsed.add(condition);
            final String source = PROGRAM_CONDITION_SOURCES.get(condition);
            if (source == null) defects.add("unknown lane-set condition " + condition + ": " + line);
            else if (!"LANE".equals(source)) defects.add("a lane set names a condition decided from the dispatch: " + line);
          }
        }
        if (!tokenKeys.add(group + " " + m.group(3) + " " + m.group(4)))
          defects.add("duplicate (group, presentation, lane set): " + line);
        final String answer = m.group(5);
        if (ROWTOKENS_STATES.contains(answer)) {
          answerClasses.merge(answer, 1, Integer::sum);
        } else {
          checkTokenList(answer, tensorNames, line, defects);
          answerClasses.merge("-".equals(answer) ? "declared, no token" : "declared, tokens", 1, Integer::sum);
        }
        continue;
      }
      defects.add("malformed row-facts line: " + line);
    }

    // The lane vocabulary is exactly the LANE-sourced conditions, in enum order, and every lane-set name a
    // ROWTOKENS or ROWMONOID line uses is in it.
    final List<String> expectedLaneVocabulary = new ArrayList<>();
    for (Map.Entry<String, String> source : PROGRAM_CONDITION_SOURCES.entrySet()) {
      if ("LANE".equals(source.getValue())) expectedLaneVocabulary.add(source.getKey());
    }
    if (!laneVocabulary.equals(expectedLaneVocabulary))
      defects.add("the ROWFACTS_LANE lines " + laneVocabulary + " are not the LANE conditions in order " + expectedLaneVocabulary);
    for (String name : laneNamesUsed) {
      if (!laneVocabulary.contains(name)) defects.add("a lane-set name with no ROWFACTS_LANE line: " + name);
    }

    // ROWSTATIC is one line per row that has a ROWFACT group, and nothing else states it.
    for (String row : factRows) {
      if (!staticRows.contains(row)) defects.add("a row with a ROWFACT group and no ROWSTATIC line: " + row);
    }
    for (String row : staticRows) {
      if (!factRows.contains(row)) defects.add("a ROWSTATIC line for a row with no ROWFACT group: " + row);
    }
    // A row the report calls UNDERIVED (no central program, or admission declines it on every lane with every token
    // emitted) is rendered like a row with no program: ROWUNDERIVED and no group, no ROWSTATIC. Its PROGRAM_ROW lines
    // belong to the program-check half of the report, not to the row facts.
    for (Map.Entry<String, String> underived : closureUnderived.entrySet()) {
      final String stated = underivedRows.get(underived.getKey());
      if (stated == null) defects.add("a row whose PRIMITIVE_CLOSURE ROW line is UNDERIVED has no ROWUNDERIVED line: " + underived.getKey());
      else if (!stated.equals(underived.getValue()))
        defects.add("ROWUNDERIVED reason " + stated + " differs from the closure's " + underived.getValue() + ": " + underived.getKey());
    }
    for (String row : underivedRows.keySet()) {
      if (!closureUnderived.containsKey(row)) defects.add("a ROWUNDERIVED line for a row whose closure is not UNDERIVED: " + row);
      if (factRows.contains(row)) defects.add("a ROWUNDERIVED row that also has a ROWFACT group: " + row);
    }
    for (String key : programRows.keySet()) {
      if (programRows.get(key).contains(" ERROR:")) continue;  // reported by ROWFACT_ERROR above
      if (underivedRows.containsKey(key.substring(0, key.indexOf(' ')))) continue;
      if (!groupOfRowDtype.containsKey(key)) defects.add("a PROGRAM_ROW (row, dtype) in no ROWFACT group: " + key);
    }
    for (String key : undeclaredRowDtypes) {
      if (!groupOfRowDtype.containsKey(key)) defects.add("a ROWEXPR_UNDECLARED (row, dtype) in no ROWFACT group: " + key);
    }
    exprColumn.finish(groupOfRowDtype.keySet(), undeclaredRowDtypes, defects);
    templateColumn.finish(groupOfRowDtype.keySet(), undeclaredRowDtypes, defects);
    for (String group : factOfGroup.keySet()) {
      if (!regionGroups.contains(group)) defects.add("no ROWREGION line for the group: " + group);
      for (String presentation : Arrays.asList("WHOLE", "POSITION")) {
        if (!tokenKeys.contains(group + " " + presentation + " -"))
          defects.add("no ROWTOKENS line for the empty lane set on " + presentation + ": " + group);
      }
    }
    // Every (row, dtype) of a group states its compute / storage pair once, and a staged one states the pair of
    // each part its group numbers (0 .. parts-1), no more and no fewer.
    for (Map.Entry<String, String> entry : groupOfRowDtype.entrySet()) {
      final String key = entry.getKey();
      if (!typesOfRowDtype.containsKey(key)) defects.add("a ROWFACT (row, dtype) in no ROWTYPES class: " + key);
      final int parts = partsOfGroup.getOrDefault(entry.getValue(), 0);
      final Set<Integer> expectedParts = new HashSet<>();
      for (int part = 0; part < parts; part++) expectedParts.add(part);
      final Set<Integer> statedParts = partTypesOfRowDtype.getOrDefault(key, new HashSet<>());
      if (!statedParts.equals(expectedParts))
        defects.add("ROWTYPES_PART parts " + new TreeSet<>(statedParts) + " differ from the group's " + parts
            + " ROWREGION_PART line(s): " + key);
    }
    for (String key : typesOfRowDtype.keySet()) {
      if (!groupOfRowDtype.containsKey(key)) defects.add("a ROWTYPES (row, dtype) in no ROWFACT group: " + key);
    }
    for (String key : partTypesOfRowDtype.keySet()) {
      if (!groupOfRowDtype.containsKey(key)) defects.add("a ROWTYPES_PART (row, dtype) in no ROWFACT group: " + key);
    }
    // Every (row, dtype) of a group is in exactly one ROWMONOID partition per presentation, and nothing else is.
    for (String key : groupOfRowDtype.keySet()) {
      for (String presentation : Arrays.asList("WHOLE", "POSITION")) {
        final Set<String> partitions = monoidPartitionsOfRowDtype.get(key + " " + presentation);
        if (partitions == null) defects.add("a ROWFACT (row, dtype) in no ROWMONOID partition on " + presentation + ": " + key);
        else if (partitions.size() != 1)
          defects.add("a ROWFACT (row, dtype) in " + partitions.size() + " ROWMONOID partitions on " + presentation + ": "
              + key + " " + partitions);
      }
    }
    for (String key : monoidPartitionsOfRowDtype.keySet()) {
      if (!groupOfRowDtype.containsKey(key.substring(0, key.lastIndexOf(' '))))
        defects.add("a ROWMONOID (row, dtype, presentation) in no ROWFACT group: " + key);
    }
    // Within a partition and presentation the lines are exactly the subsets of the lane conditions they name: one
    // line for each, the empty lane set among them.
    for (Map.Entry<String, Set<String>> entry : monoidLaneSets.entrySet()) {
      final Set<String> names = new HashSet<>();
      for (String laneSet : entry.getValue()) {
        if (!"-".equals(laneSet)) names.addAll(Arrays.asList(laneSet.split("&")));
      }
      if (!entry.getValue().contains("-")) defects.add("no ROWMONOID line for the empty lane set: " + entry.getKey());
      if (entry.getValue().size() != (1 << names.size()))
        defects.add("ROWMONOID lane sets " + new TreeSet<>(entry.getValue()) + " are not every subset of " + new TreeSet<>(names)
            + ": " + entry.getKey());
    }

    System.out.println("ROWFACT groups " + factLines + " over " + groupOfRowDtype.size() + " (row, dtype) pairs; ROWTOKENS lines "
        + tokenLines + "; ROWMONOID lines " + monoidLines + "; answers " + answerClasses + "; regions " + regionClasses + "; compute/storage classes " + typeClasses);
    assertTrue(factLines > 0, "no ROWFACT line found");
    assertTrue(defects.isEmpty(), defects.size() + " row-facts defect(s); first " + Math.min(40, defects.size()) + ":\n"
        + String.join("\n", defects.subList(0, Math.min(40, defects.size()))));
  }

  // libnd4j/KERNELSPEC_ROW_FACTS.<artifact>.txt, relative to the platform-tests basedir surefire runs in: the
  // row-facts lines of the report under a format header and the report's own artifact line. Rewritten only by
  // -Dnd4j.kernelspec.goldenUpdate=true; a change of what a row needs is reviewed as this file's diff.
  private static final String ROW_FACTS_HEADER = "ROWFACTS_FORMAT 2";
  private static final Pattern ROW_FACTS_ARTIFACT_LINE =
      Pattern.compile("^ROWFACTS_ARTIFACT (cuda|tpu|hexagon|vulkan|levelzero|cpu)$");

  /**
   * {@code libnd4j/KERNELSPEC_ROW_FACTS.<artifact>.txt} is the checked-in copy of the report's row-facts lines, so
   * that coverage can be joined from declarations with no artifact loaded. It must equal what the loaded library
   * states: a stale file is a coverage statement about rows that no longer exist in that form. Row facts are
   * lane-independent but not build-independent (a dispatch's program can follow the build's native math and fold
   * order), so there is one file per artifact, named by the report's own {@code ROWFACTS_ARTIFACT} line, and
   * the loaded library is compared with the file of its artifact only. Regenerate with
   * {@code -Dnd4j.kernelspec.goldenUpdate=true}; a report that holds a {@code ROWFACT_ERROR} line is never
   * written.
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void rowFactsFileIsCurrent() throws IOException {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final List<String> facts = new ArrayList<>();
    final List<String> artifactLines = new ArrayList<>();
    final List<String> laneLines = new ArrayList<>();
    final List<String> errors = new ArrayList<>();
    for (String line : report.split("\n")) {
      if (line.startsWith("ROWFACT_ERROR ")) errors.add(line);
      else if (line.startsWith("ROWFACTS_ARTIFACT")) artifactLines.add(line);
      else if (line.startsWith("ROWFACTS_LANE ")) laneLines.add(line);
      else if (line.startsWith("ROWFACT ") || line.startsWith("ROWREGION ") || line.startsWith("ROWREGION_PART ")
          || line.startsWith("ROWEXPR ") || line.startsWith("ROWEXPR_TEMPLATE ") || line.startsWith("ROWEXPR_UNDECLARED ")
          || line.startsWith("ROWTOKENS ") || line.startsWith("ROWTYPES ")
          || line.startsWith("ROWTYPES_PART ") || line.startsWith("ROWMONOID ") || line.startsWith("ROWSTATIC ")
          || line.startsWith("ROWUNDERIVED "))
        facts.add(line);
    }
    assertTrue(errors.isEmpty(), errors.size() + " row(s) have no computable facts; first " + Math.min(20, errors.size())
        + ":\n" + String.join("\n", errors.subList(0, Math.min(20, errors.size()))));
    assertFalse(facts.isEmpty(), "the report holds no row-facts line (a native library older than ROWFACTS_FORMAT 2?)");
    assertEquals(1, artifactLines.size(), "the report must name its artifact exactly once: " + artifactLines);
    final Matcher artifact = ROW_FACTS_ARTIFACT_LINE.matcher(artifactLines.get(0));
    assertTrue(artifact.matches(), "malformed artifact line: " + artifactLines.get(0));
    final Path rowFactsFile = Paths.get("..", "libnd4j", "KERNELSPEC_ROW_FACTS." + artifact.group(1) + ".txt");

    final List<String> rendered = new ArrayList<>();
    rendered.add(ROW_FACTS_HEADER);
    rendered.add(artifactLines.get(0));
    rendered.addAll(laneLines);
    rendered.addAll(facts);

    if (Boolean.getBoolean(ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE)) {
      Files.write(rowFactsFile, rendered, StandardCharsets.UTF_8);
      System.out.println("ROW_FACTS written: " + rowFactsFile.toAbsolutePath().normalize() + " (" + rendered.size() + " lines)");
      return;
    }

    assertTrue(Files.isRegularFile(rowFactsFile), rowFactsFile.toAbsolutePath().normalize()
        + " is missing; generate it with -D" + ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE + "=true");
    final List<String> checkedIn = Files.readAllLines(rowFactsFile, StandardCharsets.UTF_8);
    if (checkedIn.equals(rendered)) return;
    int first = 0;
    while (first < checkedIn.size() && first < rendered.size() && checkedIn.get(first).equals(rendered.get(first))) first++;
    final Set<String> checkedInSet = new HashSet<>(checkedIn);
    final Set<String> renderedSet = new HashSet<>(rendered);
    int onlyInFile = 0;
    for (String line : checkedIn) if (!renderedSet.contains(line)) onlyInFile++;
    int onlyInLibrary = 0;
    for (String line : rendered) if (!checkedInSet.contains(line)) onlyInLibrary++;
    assertTrue(false, rowFactsFile.toAbsolutePath().normalize() + " is stale: " + onlyInFile + " line(s) only in the file, "
        + onlyInLibrary + " only in the loaded library (" + checkedIn.size() + " vs " + rendered.size() + " lines). First difference at line "
        + (first + 1) + ":\n  file:    " + (first < checkedIn.size() ? checkedIn.get(first) : "<end of file>")
        + "\n  library: " + (first < rendered.size() ? rendered.get(first) : "<end of report>")
        + "\nRegenerate with -D" + ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE + "=true and review the diff.");
  }

  /**
   * The seven attention rows a whole-tensor lane composes from its own primitives (AttentionWholeTemplates.h): the six
   * that read Q/K/V directly, and {@code multi_head_dot_product_attention}, whose Wq / Wk / Wv / Wo projections are
   * CONTRACTs around the same composition.
   */
  private static final List<String> WHOLE_COMPOSED_ATTENTION_ROWS = Arrays.asList("dot_product_attention",
      "dot_product_attention_v2", "flash_attention", "grouped_query_attention", "multi_head_dot_product_attention",
      "onnx_multi_head_attention", "sliding_window_attention");

  /**
   * A whole-tensor lane reaches attention through the central composition -- {@code attention_whole} in
   * AttentionWholeTemplates.h, over WIDEN / NARROW / FILL / BROADCAST / RESHAPE / PERMUTE / CONTRACT / REDUCE and,
   * for a bounded or split-KV dispatch, a bias wider than the key extent or an in-place KV cache write, OFFSET / TAKE
   * -- never through a vendor fused scaled-dot-product-attention mapping. The closure probe therefore derives all
   * seven rows: none is a {@code ROWUNDERIVED} row ("a whole-tensor lane reaches attention only through its
   * scaled_dot_product_attention mapping" was the declined state; a projected row, a wider bias and an in-place cache
   * write were declines of their own), each has a program ({@code ROWFACT}), and its unconditioned WHOLE presentation
   * declares the composition's tokens. The program-check half of the report ({@code PROGRAM_CHECK} / {@code
   * EXPR_CHECK}, held by the cross checks above) states that those tokens are what the composition's admission asks of
   * a lane.
   */
  @Test
  @Tag("fast")
  @Timeout(120)
  public void attentionRowsAreDerivedOnWholeTensorLanes() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final Map<String, String> underived = new HashMap<>();
    final Set<String> factRows = new HashSet<>();
    final Map<String, List<String>> wholeAnswers = new HashMap<>();
    for (String line : report.split("\n")) {
      Matcher m = ROWUNDERIVED_LINE.matcher(line);
      if (m.matches()) {
        underived.put(m.group(1), m.group(2));
        continue;
      }
      m = ROWFACT_LINE.matcher(line);
      if (m.matches()) {
        factRows.add(m.group(1));
        continue;
      }
      m = ROWTOKENS_LINE.matcher(line);
      if (m.matches() && "WHOLE".equals(m.group(3)) && "-".equals(m.group(4)))
        wholeAnswers.computeIfAbsent(m.group(1), row -> new ArrayList<>()).add(m.group(5));
    }

    final List<String> defects = new ArrayList<>();
    final Set<String> composition = new HashSet<>(Arrays.asList("WIDEN", "NARROW", "FILL", "BROADCAST", "RESHAPE",
        "PERMUTE", "CONTRACT", "REDUCE"));
    for (String row : WHOLE_COMPOSED_ATTENTION_ROWS) {
      if (underived.containsKey(row)) {
        defects.add(row + " is still a ROWUNDERIVED row (" + underived.get(row) + "): the closure probe found no lane that "
            + "admits its composition");
        continue;
      }
      if (!factRows.contains(row)) {
        defects.add(row + " has no ROWFACT group: the report states no program for it");
        continue;
      }
      final List<String> answers = wholeAnswers.get(row);
      if (answers == null || answers.isEmpty()) {
        defects.add(row + " has no WHOLE ROWTOKENS line for the empty lane set");
        continue;
      }
      for (String answer : answers) {
        if (ROWTOKENS_STATES.contains(answer)) {
          defects.add(row + "'s WHOLE presentation is " + answer + ": a whole-tensor lane does not reach it");
          continue;
        }
        final Set<String> tokens = new HashSet<>(Arrays.asList(answer.split(",")));
        final Set<String> missing = new TreeSet<>(composition);
        missing.removeAll(tokens);
        if (!missing.isEmpty())
          defects.add(row + "'s WHOLE presentation declares " + answer + " without the composition's " + missing);
      }
    }
    assertTrue(defects.isEmpty(), "attention is not composed centrally on a whole-tensor lane:\n" + String.join("\n", defects));
  }

  private static final Pattern COVERAGE_TABLE_LANES_LINE = Pattern.compile("^COVERAGE_TABLE_LANES (.*)$", Pattern.MULTILINE);

  /**
   * MLX and StableHLO admit the attention rows from the central composition: at FLOAT each row's census cell is an
   * admission ({@code CENTRAL_TYPED_ADMISSION}) -- never {@code SUPPLY} or {@code NATIVE_DEFERRED}, which is native
   * running the row, and never a decline: both lanes hold every primitive the composition asks of them. PAD, which a
   * key extent that is not a power of two asks of a lane that folds in halves (the legacy {@code
   * dot_product_attention}, {@code onnx_multi_head_attention} and {@code multi_head_dot_product_attention} samples
   * hold five keys), is a StableHLO statement ({@code stablehlo.pad}) as it is MLX's; the projected row's Wq / Wk /
   * Wv / Wo are the lane's own CONTRACTs; a bias wider than the key extent and an in-place KV cache write (which asks
   * the lane to write an input operand: {@code LANE_INPUT_WRITE}) are composed rows, not declines. A decline of any
   * of the seven rows is therefore a defect. A lane this artifact registers no tables for is not asserted (the report
   * names it).
   */
  @Test
  @Tag("fast")
  @Timeout(300)
  public void attentionRowsAreAdmittedNotNativeOnMlxAndStableHlo() {
    final String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    assertTrue(inventory != null && !inventory.isEmpty() && !inventory.startsWith("CATALOG_INVENTORY_ERROR"),
        "kernelSpecCatalogInventoryReport() returned nothing usable: " + inventory);
    final Matcher lanes = COVERAGE_TABLE_LANES_LINE.matcher(inventory);
    assertTrue(lanes.find(), "kernelSpecCatalogInventoryReport() carries no COVERAGE_TABLE_LANES line");
    final List<String> registered = Arrays.asList(lanes.group(1).trim().split(","));

    final List<String> defects = new ArrayList<>();
    int assertedEngines = 0;
    for (String engine : Arrays.asList("mlx", "stablehlo")) {
      if (!registered.contains(engine)) {
        System.out.println("ATTENTION_CENSUS " + engine + " NOT_REGISTERED in this artifact (lanes: " + registered + ")");
        continue;
      }
      assertedEngines++;
      for (String row : WHOLE_COMPOSED_ATTENTION_ROWS) {
        final KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, engine, DataType.FLOAT);
        if (cell == null) {
          defects.add(engine + " " + row + " FLOAT: the census carries no cell");
          continue;
        }
        final String verdict = cell.getVerdict();
        System.out.println("ATTENTION_CENSUS " + engine + " " + row + " FLOAT " + verdict + " " + cell.getCause());
        if ("CENTRAL_TYPED_ADMISSION".equals(verdict)) continue;
        if (!"DECLINE".equals(verdict)) {
          defects.add(engine + " " + row + " FLOAT is " + verdict + " (" + cell.getCause() + "): native runs the row, the "
              + "lane composes none of it");
          continue;
        }
        // Both lanes hold every primitive of the composition (MLX's mx::pad, StableHLO's stablehlo.pad, each lane's
        // CONTRACT and its written-input write): a decline names the primitive that is missing, and is a defect.
        final String detail = cell.getDetail();
        defects.add(engine + " " + row + " FLOAT must be an admission but declines"
            + (detail == null || detail.trim().isEmpty() ? " without naming the missing primitive"
                : detail.contains("scaled_dot_product_attention mapping") ? " through the removed vendor SDPA mapping: " + detail
                : ": " + detail));
      }
    }
    Assumptions.assumeTrue(assertedEngines > 0, "neither mlx nor stablehlo registered lane tables in this artifact");
    assertTrue(defects.isEmpty(), "attention rows are not admitted by a whole-tensor lane:\n" + String.join("\n", defects));
  }

  private static void checkTokenList(String list, Set<String> names, String line, List<String> defects) {
    if ("-".equals(list)) return;
    for (String name : list.split(",")) {
      if (!names.contains(name)) defects.add("unknown TensorOp name " + name + ": " + line);
    }
  }

  private static void checkExpressionList(String list, Set<String> names, String line, List<String> defects) {
    if ("-".equals(list) || "UNDECLARED".equals(list)) return;
    for (String name : list.split(",")) {
      if (names != null ? !names.contains(name) : !name.matches("[A-Z][A-Z0-9_]*"))
        defects.add("unknown ExprOp / ReduceMonoid name " + name + ": " + line);
    }
  }

  /**
   * Geometry-derivation consistency: every {@code GEOMETRY_CELL} line (appended to this SAME
   * report by {@code KernelPrimitiveConformance.cpp}'s geometry probes -- DENSE_RECURRENCE's
   * {@code lstmLayer}/{@code gru}/{@code sru} and TRIANGULAR_SOLVE's {@code triangular_solve})
   * must parse, and none may carry a MISMATCH verdict. Each cell re-derives that family's own
   * standalone geometry function ({@code CarriedStageHooks.cpp}'s {@code denseRecurrenceGeometryOf}/
   * {@code triangularSolveGeometryOf}) against a real harness sample instance and cross-checks it
   * against the row's own declared operand shapes (hidden*numGates == Wx's gate axis, hInit/cInit ==
   * [batch, hidden], output extents, A/b/output's triangular-solve shapes) -- a silent wrong-SIZE
   * derivation bug that a bit-exact MATCH/MISMATCH diff alone would never exercise, since both sides
   * of that diff would still agree on the (now wrong) extent. DECLINED/SAMPLE_INVALID are allowed and
   * logged, never asserted against, the same NOT_RUN-shaped tolerance {@link
   * #primitiveConformanceReportHasNoMismatch} already applies to PRIMITIVE_CELL.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void geometryConsistencyReportHasNoMismatch() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");

    final List<String> mismatches = new ArrayList<>();
    int cellCount = 0;
    for (String line : report.split("\n")) {
      if (line.isEmpty() || !line.startsWith("GEOMETRY_CELL ")) continue;
      final Matcher m = GEOMETRY_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable GEOMETRY_CELL line: " + line);
      ++cellCount;
      final String verdict = m.group(3);
      if (verdict.startsWith("MISMATCH")) {
        mismatches.add(line);
      }
    }
    assertTrue(cellCount > 0, "kernelSpecPrimitiveConformanceReport() produced no GEOMETRY_CELL lines");
    assertTrue(mismatches.isEmpty(),
        "geometry-derivation MISMATCH(es) -- a family geometry function disagrees with the row's own "
            + "declared operand shapes:\n" + String.join("\n", mismatches) + "\n\nFull report:\n" + report);
  }

  private static final Pattern TYPE_MAXIMUM_LINE =
      Pattern.compile("^TYPE_MAXIMUM_CELL (\\S+) (\\S+) (AGREE|DISAGREE) (\\S+) (RAN|THREW|EXCLUDED)(?: (.*))?$");

  /**
   * ADR-0184 Q2 ruling C: a RowGraph's {@code typeMaximum} binding (a symmetric grid's qmax in the call's accumulator)
   * binds exactly the code types native {@code fused_norm_quantize} quantizes onto. Every one of the 15 code types x 3
   * input dtypes must be present and AGREE (the rule binds iff native runs), never EXCLUDED; and the cells whose bound
   * the ruling names are pinned. A code type whose maximum the FLOAT32 accumulator does not hold exactly (INT32, INT64,
   * DOUBLE) is not refused under it: symmetricGridAccumulator widens the quantize accumulator to DOUBLE, where native
   * and the rule both bind it -- INT64's at 2^63 - 1024, DataTypeUtils::max's largest double below the type's range,
   * DOUBLE's at Double.MAX_VALUE -- so those cells bind the same bound under every input dtype. An unsigned type
   * (UINT64) has no symmetric grid at all.
   */
  @Test
  @Tag("fast")
  @Timeout(60)
  public void typeMaximumRuleAgreesWithNativeFusedNormQuantize() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");

    final Map<String, String> rules = new HashMap<>();
    final List<String> failures = new ArrayList<>();
    for (String line : report.split("\n")) {
      if (!line.startsWith("TYPE_MAXIMUM_CELL ")) continue;
      final Matcher m = TYPE_MAXIMUM_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable TYPE_MAXIMUM_CELL line: " + line);
      rules.put(m.group(1) + "/" + m.group(2), m.group(4));
      if (!m.group(3).equals("AGREE") || m.group(5).equals("EXCLUDED")) failures.add(line);
    }
    assertEquals(45, rules.size(), "expected 15 code types x 3 input dtypes of TYPE_MAXIMUM_CELL:\n" + report);
    assertTrue(failures.isEmpty(),
        "typeMaximum binds a different set of code types than native fused_norm_quantize runs:\n"
            + String.join("\n", failures));

    for (String input : new String[] {"HALF", "FLOAT", "DOUBLE"}) {
      assertEquals(127.0, boundOf(rules, "INT8/" + input), "INT8 codes under " + input);
      assertEquals("REJECT", rules.get("UINT64/" + input), "UINT64 codes under " + input);
    }
    assertEquals(448.0, boundOf(rules, "FLOAT8/FLOAT"), "FLOAT8 codes under FLOAT");
    // INT32 / INT64 / DOUBLE codes: widened to the DOUBLE quantize accumulator under the FLOAT32-accumulating HALF and
    // FLOAT inputs, so every input dtype binds the DOUBLE bound.
    for (String input : new String[] {"HALF", "FLOAT", "DOUBLE"}) {
      assertEquals(2147483647.0, boundOf(rules, "INT32/" + input), "INT32 codes under " + input);
      assertEquals(Math.nextDown(0x1p63), boundOf(rules, "INT64/" + input), "INT64 codes under " + input);
      assertEquals(Double.MAX_VALUE, boundOf(rules, "DOUBLE/" + input), "DOUBLE codes under " + input);
    }
  }

  private static double boundOf(Map<String, String> rules, String cell) {
    final String rule = rules.get(cell);
    assertTrue(rule != null && rule.startsWith("BOUND:"), cell + " binds no bound: " + rule);
    return Double.parseDouble(rule.substring("BOUND:".length()));
  }

  /**
   * ADR-0165 Decision 4: a lane-free {@code CONVERSION_CELL} block (appended to this SAME {@code
   * kernelSpecPrimitiveConformanceReport()} report) exercising every (from, to) {@code DataType}
   * pair {@code conversionRuleOf} ({@code ConversionCompositions.h}) declares, against curated
   * edge values (NaN/+-inf/+-max/subnormals/round-half cases/half-bf16 rounding midpoints/the
   * destination's own saturating bounds, or min/max/-1/0/1/255/256/65535/65536/2^31-1/2^31/2^53+1
   * for an integer source), bit-exact against both the registered "cast" row's own native op and
   * the reference lane's evaluation of that same row, with an independently computed EXPECTED
   * value from {@code sd::sd_cast} (via {@code refConvertElement}). Asserts the block actually ran
   * (non-empty, a {@code CONVERSION_CELL_TOTALS} line present) and fails listing every verdict
   * that is neither {@code MATCH} nor {@code DECLINED} (a {@code MISMATCH}, {@code NATIVE_THREW}
   * or {@code LANE_THREW}) -- the same NOT_RUN-shaped tolerance {@link
   * #primitiveConformanceReportHasNoMismatch} already applies to {@code PRIMITIVE_CELL}. Every
   * {@code DECLINED} cell must carry an explicit {@code :<reason>} and is listed alongside the
   * failures, never silently accepted.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void conversionRuleConformanceReportHasNoMismatch() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");

    final List<String> failures = new ArrayList<>();
    final List<String> declined = new ArrayList<>();
    printCellReport("CONVERSION_CELL", report);
    int cellCount = 0;
    boolean sawTotals = false;
    for (String line : report.split("\n")) {
      if (line.isEmpty()) continue;
      if (line.startsWith("CONVERSION_CELL_TOTALS ")) {
        sawTotals = true;
        continue;
      }
      if (!line.startsWith("CONVERSION_CELL ")) continue;
      final Matcher m = CONVERSION_CELL_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable CONVERSION_CELL line: " + line);
      ++cellCount;
      final String verdict = m.group(4);
      if (verdict.equals("MATCH")) {
        continue;
      } else if (verdict.startsWith("DECLINED")) {
        assertTrue(verdict.startsWith("DECLINED:") && verdict.length() > "DECLINED:".length(),
            "DECLINED CONVERSION_CELL carries no reason: " + line);
        declined.add(line);
      } else {
        failures.add(line);
      }
    }
    assertTrue(cellCount > 0, "kernelSpecPrimitiveConformanceReport() produced no CONVERSION_CELL lines");
    assertTrue(sawTotals, "kernelSpecPrimitiveConformanceReport() produced no CONVERSION_CELL_TOTALS line");
    assertTrue(failures.isEmpty(),
        "conversion rule conformance MISMATCH/THREW -- a (from, to) conversion disagrees with the central "
            + "ConversionRule (sd::sd_cast) on raw bits:\n" + String.join("\n", failures)
            + "\n\nDECLINED cells (informational):\n" + String.join("\n", declined)
            + "\n\nFull report:\n" + report);
  }

  /**
   * The {@code REINTERPRET_CELL} block of the same report: the "bitcast" row at every (from, to)
   * storage-type pair whose target element is no wider than the source's, bit-exact against the
   * row's native op and the reference lane's evaluation of that row, with the expected element
   * cut from the source element's stored bytes. The row's own sample states one target type, so
   * no other gate reaches the remaining pairs; an equal-width pair runs a different program from
   * the sampled one.
   *
   * <p>The third field names what was compared: {@code both} for a pair with an elementwise
   * program (native and the reference lane against the expected elements), {@code native} for a
   * pair that is the row's byte transport, which a plan performs itself and no kernel lane has a
   * program for (native against the expected elements).
   *
   * <p>Every cell must be {@code MATCH}. A pair with a program that the reference lane declines is
   * a failure here, as a mismatch is: the block exists so that each program has an oracle. A cell
   * whose sample could not be built is reported with its reason and fails too, since it leaves
   * the pair unchecked.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void reinterpretConformanceReportHasOnlyMatches() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");

    final List<String> failures = new ArrayList<>();
    printCellReport("REINTERPRET_CELL", report);
    int cellCount = 0;
    boolean sawTotals = false;
    for (String line : report.split("\n")) {
      if (line.startsWith("REINTERPRET_CELL_TOTALS ")) {
        sawTotals = true;
        continue;
      }
      if (!line.startsWith("REINTERPRET_CELL ")) continue;
      final Matcher m = REINTERPRET_CELL_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable REINTERPRET_CELL line: " + line);
      ++cellCount;
      if (!m.group(4).equals("MATCH")) failures.add(line);
    }
    assertTrue(cellCount > 0, "kernelSpecPrimitiveConformanceReport() produced no REINTERPRET_CELL lines");
    assertTrue(sawTotals, "kernelSpecPrimitiveConformanceReport() produced no REINTERPRET_CELL_TOTALS line");
    assertTrue(failures.isEmpty(),
        failures.size() + " of " + cellCount + " bitcast (from, to) pairs are not MATCH:\n"
            + String.join("\n", failures));
  }

  // ── ADR-0201 DWU-1.1: oneDNN Graph EMISSION_DEFECT regression ────────────
  //
  // reduce_norm1_bp is gradO * sign(x), and sign's inner Select chooses between two scalar constants over a
  // full-shape test. oneDNN Graph infers a Select's destination from its two data operands alone
  // (infer_select_output_shape), so a condition larger than both branches had no Select and the row's emission
  // threw. kexprSelectOnCondition (OneDnnGraphKernelExprLane.cpp) now repeats both branches into the joint shape
  // through the copy forms measured bit-exact (materializeOutput) before the Select. The cell runs through the
  // production path namedLanePrimitiveConformance uses (KernelSpecLaneRowParityTest#primitiveConformanceCases:
  // forced lane, admission audit, raw-bit diff against native); an emission that throws again is
  // CoverageOutcome.DEFECT there and FAILS its case. Every float dtype the row declares is listed; a cell the lane
  // declines for another cause runs native and yields no case, so the list never narrows to what the lane serves.
  static Stream<Object[]> oneDnnEmissionDefectRegressionCases() {
    final Map<String, Set<DataType>> rows = new HashMap<>();
    rows.put("reduce_norm1_bp",
        new HashSet<>(Arrays.asList(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)));
    return KernelSpecLaneRowParityTest.primitiveConformanceCases(rows, EnumSet.of(LaneUnderTest.ONEDNN_GRAPH));
  }

  /**
   * ADR-0201 DWU-1.1: each {@link #oneDnnEmissionDefectRegressionCases()} cell emits on the oneDNN Graph lane and
   * matches native. The method selector needs the trailing wildcard
   * ({@code -Dtest=KernelPrimitiveConformanceTest#oneDnnEmissionDefectRegression*}).
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("oneDnnEmissionDefectRegressionCases")
  @Tag("fast")
  public void oneDnnEmissionDefectRegression(String label, Runnable parity) {
    parity.run();
  }

  // ── Named-lane tier ──────────────────────────────────────────────────────
  //
  // The four multi-lane primitive classes added this round (SCALAR_MEETS_TILE,
  // CARRIED_LOOP, MULTI_OUTPUT_REGION, NARROW_LANE_DTYPE) checked on the four
  // named production lanes through the REAL production path -- a single-op
  // SameDiff plan, the lane forced and its admission audited, diffed against
  // the reference-lane oracle -- instead of this class's own reference-pair
  // Tier 2 above. No new native code: this reuses
  // {@link KernelSpecLaneRowParityTest#primitiveConformanceCases} (the same
  // Case construction / lane forcing / admission audit / oracle comparison
  // {@link KernelSpecLaneRowParityTest#laneRowParity} already uses, and the
  // same sanctioned cross-class reuse seam {@code KernelTwoProductFmaPolicyTest}
  // already demonstrates against {@code twoProductFmaCases()}), never a copy
  // of its logic.
  //
  // The probe table itself stays single-sourced in the native
  // KernelPrimitiveConformance.cpp: this parses the SAME
  // {@code kernelSpecPrimitiveConformanceReport()} {@code PRIMITIVE_CELL}
  // lines {@link #primitiveConformanceReportHasNoMismatch} already asserts
  // on, picking out only the four multi-lane classes' (row, dtype) cells.

  private static final Set<String> NAMED_LANE_PROBE_CLASSES =
      new HashSet<>(Arrays.asList(
          "SCALAR_MEETS_TILE", "CARRIED_LOOP", "MULTI_OUTPUT_REGION", "NARROW_LANE_DTYPE",
          // RefWholeLane/RefStreamedLane's MOMENTS/FIRST_MATCH/LAST_MATCH REDUCE kinds
          // (ReferenceKernelLane.cpp's tokenReduceWhole), forced through each named
          // production lane the same way as every other class above. None of
          // CPU_MLIR/MLX/OPENVINO/ONEDNN_GRAPH declares coversMonoid for these three
          // today, so every cell presently resolves to the same named, explained
          // assumeTrue(false, ...) skip ACL/NNAPI's own supplyMonoid declines already
          // use elsewhere -- never a silent pass -- and starts asserting the real
          // bits the moment any of the four lanes adds coverage.
          "REDUCE_MOMENTS", "REDUCE_FIRST_MATCH", "REDUCE_LAST_MATCH"));

  // Every {@link LaneUnderTest} value, exactly the set {@link
  // KernelPrimitiveAllLaneConformanceTest#allLaneProbeCases} passes at its own call site: a
  // lane this backend artifact does not load aborts with the same named, explained
  // {@code LaneUnderTest#assumptionMessage()} text ({@code "Requires lane <X> ... on backend
  // artifact <Y>"}) {@code KernelSpecLaneRowParityTest#laneRowParity} already emits, which the
  // ledger's PRIMITIVE_ABORT_NOT_RUNNABLE_RE recognizes as NOT_RUNNABLE rather than a real
  // per-primitive decline -- never a silent absence from the case list.
  private static final Set<LaneUnderTest> NAMED_LANE_PROBE_LANES = EnumSet.allOf(LaneUnderTest.class);

  /**
   * Parses {@code kernelSpecPrimitiveConformanceReport()}'s {@code PRIMITIVE_CELL}
   * lines down to a {@code row -> {dtype...}} map for just the four multi-lane
   * probe classes, then hands that filter to
   * {@link KernelSpecLaneRowParityTest#primitiveConformanceCases} to build one
   * named-lane case per (probe row, dtype, lane) triple the live coverage
   * report actually carries.
   */
  static Stream<Object[]> namedLaneProbeCases() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    final Map<String, Set<DataType>> rowDtypes = new HashMap<>();
    for (String line : report.split("\n")) {
      // GEOMETRY_CELL/GEOMETRY_CELL_TOTALS lines share this report but are not a
      // PRIMITIVE_CELL line (see geometryConsistencyReportHasNoMismatch's own skip).
      if (line.isEmpty() || !line.startsWith("PRIMITIVE_CELL ")) continue;
      final Matcher m = CELL_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_CELL line: " + line);
      final String probe = m.group(1);
      final int colon = probe.indexOf(':');
      if (colon < 0) continue;
      final String probeClass = probe.substring(0, colon);
      if (!NAMED_LANE_PROBE_CLASSES.contains(probeClass)) continue;
      final String row = probe.substring(colon + 1);
      final DataType dtype = KernelCatalogConstruction.dtypeFromCode(m.group(2));
      assertTrue(dtype != null, "unrecognized PRIMITIVE_CELL dtype code: " + line);
      rowDtypes.computeIfAbsent(row, k -> new HashSet<>()).add(dtype);
    }
    assertFalse(rowDtypes.isEmpty(),
        "no SCALAR_MEETS_TILE/CARRIED_LOOP/MULTI_OUTPUT_REGION/NARROW_LANE_DTYPE cells found in "
            + "kernelSpecPrimitiveConformanceReport() -- probe table drifted out of sync with this test");
    return KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, NAMED_LANE_PROBE_LANES);
  }

  /**
   * SCALAR_MEETS_TILE / CARRIED_LOOP / MULTI_OUTPUT_REGION / NARROW_LANE_DTYPE (plus the three
   * REDUCE_* classes the same probe table carries), each on EVERY {@link LaneUnderTest} lane, through
   * the exact same production path {@link KernelSpecLaneRowParityTest#laneRowParity} runs:
   * a forced single-op SameDiff plan, an admission audit that proves the
   * named lane actually compiled/ran the row (not a silent native
   * fallback), and a raw-bit diff against the reference-lane oracle. A lane
   * that declines a probe row surfaces as a named, explained
   * {@code assumeTrue(false, ...)} skip (see {@code primitiveConformanceCases}),
   * never a silent pass and never a hard failure; a lane not loaded in this
   * build aborts with the existing NOT_RUNNABLE wording the coverage ledger already recognizes
   * ({@code LaneUnderTest#assumptionMessage()}).
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("namedLaneProbeCases")
  @Tag("fast")
  public void namedLanePrimitiveConformance(String label, Runnable parity) {
    parity.run();
  }

  // ── ADR-0201 DWU-1.1: EMISSION_DEFECT regressions ─────────────────────────
  //
  // One case per primitive-lowering fix that cleared an EMISSION_DEFECT census cell, run through the same
  // production path namedLanePrimitiveConformance uses ({@link KernelSpecLaneRowParityTest#primitiveConformanceCases}
  // -> laneRowParity: forced lane, admission audit, raw-bit diff against native). A cell whose emission throws
  // again is CoverageOutcome.DEFECT there and FAILS its case; it never resolves to a native-run skip.
  //
  // MLX holds the typed plan's integer types (MlxKernelExprLane.cpp):
  //   - POSITION_WORD returns the type the plan holds the node in (an INT64 block-decode scope), never a fixed
  //     UINT32: ggml_dequantize, quantize_q4_0, quantize_q8_0 (kexprPositionWord).
  //   - A scoped node reads an integer operand in the plan's integer type (a BITCAST's INT32 pattern read as
  //     UINT32 by a bit op), so mx's own int32 | uint32 -> int64 promotion never holds the result:
  //     fp8_dequantize (MlxComputeScope::operand).
  // OpenVINO's whole-space token program sorts an INT64 key (firstOf's column sort, TokenTensorPrograms.h) on
  // the key's two i32 words (OpenVinoKernelExprLane.cpp checkWholeStatement's wideWords, sortAxis /
  // sortPairsAxis): token_sample, token_sample_probabilities.
  // A separable convolution part's hasBias is its own binding's (RowDispatch.cpp separableConvolutionPart): the
  // depthwise part of a pointwise-wired sconv2d with a bias (sconv2d@alt0) projected a bias its window region had no
  // role for, and OpenVINO's window lowering threw. The row's sweep includes its alternative extent sets: sconv2d.
  //
  // Every float dtype the rows declare is listed. A cell the lane declines for another cause runs native and
  // yields no case, so the list never narrows to the dtypes a lane serves today.
  static Stream<Object[]> emissionDefectRegressionCases() {
    final Set<DataType> floats =
        new HashSet<>(Arrays.asList(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE));
    // OpenVINO broadcasts an INT64 / UINT64 value as its two i32 words (OpenVinoKernelExprLane.cpp tokenBroadcast):
    // the plugin's Broadcast node has no oneDNN element type at eight bytes.
    final Set<DataType> eightByteIntegers = new HashSet<>(Arrays.asList(DataType.LONG, DataType.UINT64));
    final Map<String, Set<DataType>> mlxRows = new HashMap<>();
    mlxRows.put("fp8_dequantize", floats);
    mlxRows.put("ggml_dequantize", floats);
    mlxRows.put("quantize_q4_0", floats);
    mlxRows.put("quantize_q8_0", floats);
    // A flushing device decides a predicate on bit patterns only when every operand is a float
    // (KernelExprEmitter.h routesPredicateOnBits): a BOOL-compute walk's comparisons and a float walk's comparison
    // of integer coordinates run the lane's own exact statement.
    for (String row : Arrays.asList("crelu", "deformable_conv2d", "matrix_set_diag")) mlxRows.put(row, floats);
    final Set<DataType> floatsAndBool = new HashSet<>(floats);
    floatsAndBool.add(DataType.BOOL);
    for (String row : Arrays.asList("broadcast_bool/Epsilon", "pairwise_bool/Epsilon", "reduce_bool/All",
        "reduce_bool/Any", "reduce_bool/IsFinite", "reduce_bool/IsInf", "reduce_bool/IsInfOrNan", "reduce_bool/IsNan",
        "reduce_bool/IsNegative", "reduce_bool/IsPositive", "reduce_long/CountNonZero", "reduce_long/CountZero",
        "reduce_same/AMax", "reduce_same/AMin")) {
      mlxRows.put(row, floatsAndBool);
    }
    final Map<String, Set<DataType>> openVinoRows = new HashMap<>();
    // A BFLOAT16 selection on bits reads a moved literal's UINT16 bits through the movement
    // (OpenVinoKernelExprLane.cpp bfloat16Bits): its folded chain never meets a bitcast at f32.
    openVinoRows.put("reduce_max_bp", floats);
    openVinoRows.put("reduce_min_bp", floats);
    // A real input scanned into an integer output: the scan's WIDEN converts each element into the INTEGRAL compute
    // by the saturating float->int rule (OpenVinoKernelExprLane.cpp tokenWiden -> exactFloatToInt), as native's
    // helpers::prefix sd_cast does. The cells are keyed <float base>><integer output>.
    openVinoRows.put("cumsum", floats);
    openVinoRows.put("token_sample", floats);
    openVinoRows.put("assign", eightByteIntegers);
    openVinoRows.put("scalar/CopyPws", eightByteIntegers);
    openVinoRows.put("matrix_diag", eightByteIntegers);
    openVinoRows.put("token_sample_probabilities", floats);
    openVinoRows.put("sconv2d", floats);
    // An INT64 coordinate the limb arithmetic splits into its words is split below its Broadcast
    // (OpenVinoKernelExprLane.cpp storageWordsOf): a held Broadcast node has no oneDNN element type at eight bytes.
    for (String row : Arrays.asList("flash_attention", "grouped_query_attention", "gated_delta_rule")) {
      openVinoRows.put(row, floats);
    }
    return Stream.concat(
        KernelSpecLaneRowParityTest.primitiveConformanceCases(mlxRows, EnumSet.of(LaneUnderTest.MLX)),
        KernelSpecLaneRowParityTest.primitiveConformanceCases(openVinoRows, EnumSet.of(LaneUnderTest.OPENVINO)));
  }

  /**
   * ADR-0201 DWU-1.1: each {@link #emissionDefectRegressionCases()} cell emits in its lane and matches native.
   * Select one lane with {@code -Dtest.cases.match='^(MLX|OPENVINO)/'}; the method selector needs the trailing
   * wildcard ({@code -Dtest=KernelPrimitiveConformanceTest#emissionDefectRegression*}).
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("emissionDefectRegressionCases")
  @Tag("fast")
  public void emissionDefectRegression(String label, Runnable parity) {
    parity.run();
  }

  // ── Catalog-derived witness tier ─────────────────────────────────────────
  //
  // Unlike the curated kProbes table the two tiers above both read from, this tier names no row
  // by hand: {@code kernelSpecPrimitiveDeclarationReport()}'s {@code PRIMITIVE_WITNESS
  // <EXPR|TENSOR> <op> <dtype> <row>} lines (KernelPrimitiveConformance.cpp's Tier 4) already name,
  // for every declared ExprOp/TensorOp primitive, the smallest registered row whose REAL program
  // reaches it (its own full ExprGraph closure for EXPR, its own admission-probed TensorOp closure
  // for TENSOR -- not necessarily isolates it, unlike PRIMITIVE_ROW), at one representative dtype
  // per DtypeClass the row declares (every class, never a fixed subset). This exists because a
  // Triton-CPU target failing to legalize {@code arith.negf} (float NEG/SUB) went uncaught by
  // every tier above -- none of them forced a NEG/SUB witness row onto the Triton lane -- until a
  // full integration test finally hit it. Each witness cell is run through the exact same {@link
  // KernelSpecLaneRowParityTest#primitiveConformanceCases}/{@code laneRowParity} production path
  // as every other named-lane case, named {@code <lane>/<EXPR|TENSOR>/<op>/<dtype>/<row>} so a
  // failure points at exactly that cell. A primitive with {@code - NONE} (no row's real program
  // reaches it) falls back to its own {@code PRIMITIVE_TRANSIENT_PROBE} isolation row in the SAME
  // report and runs through that identical path, still on every {@code NAMED_LANE_PROBE_LANES}
  // lane; a primitive with neither FAILS the factory by name (fail-closed, never a silent hole).
  private static final Pattern WITNESS_LINE =
      Pattern.compile("^PRIMITIVE_WITNESS (EXPR|TENSOR) (\\S+) (\\S+) (\\S+)$");
  // Agent B's transient-row probe tier, appended to this SAME report
  // (NativeOps_dsp_shared.cpp): the row name a primitive with no registered witness isolates
  // through. Copied from KernelPrimitiveAllLaneConformanceTest's own copy (private there, not
  // reachable from this sibling class).
  // ROWGRAPH lines (RowGraph composition probes) parse too; no PRIMITIVE_WITNESS names that family.
  private static final Pattern TRANSIENT_PROBE_LINE =
      Pattern.compile("^PRIMITIVE_TRANSIENT_PROBE (EXPR|TENSOR|ROWGRAPH) (\\S+) (\\S+) (\\S+)$");

  /**
   * Parses {@code kernelSpecPrimitiveDeclarationReport()}'s {@code PRIMITIVE_WITNESS} lines into
   * a {@code row -> {dtype...}} map (for {@link
   * KernelSpecLaneRowParityTest#primitiveConformanceCases}) plus a {@code "row|dtype" ->
   * ["EXPR/op", ...]} ownership map, since the smallest "uses" row a witness names can be shared
   * by more than one primitive (unlike {@code PRIMITIVE_ROW}'s stricter isolating pick) and every
   * owning primitive must still get its own named cell.
   *
   * <p>A {@code PRIMITIVE_WITNESS <kind> <primitive> - NONE} line (no registered row's real program
   * reaches that primitive) no longer silently drops out of this tier: the report's own
   * {@code PRIMITIVE_TRANSIENT_PROBE <kind> <primitive> <dtypeLabel> <transientRowName>} lines for
   * that same primitive are used instead. The transient row is unregistered (no COVERAGE cell), so
   * its case is the lane's own {@code kernelSpecPrimitiveLaneProbe} verdict at the first declared
   * label the lane probed, one case per {@link #NAMED_LANE_PROBE_LANES} lane the build registers.
   * A primitive with NEITHER line, or whose transient row no lane probed, FAILS this factory by
   * name -- fail-closed, never a silent hole in the suite.
   */
  static Stream<Object[]> witnessLaneProbeCases() {
    final String declarationReport = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(declarationReport != null && !declarationReport.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() returned nothing");

    // primitive -> every declared transient dtypeLabel, in report order: the CONVERT/BITCAST
    // cross-dtype matrix emits one PRIMITIVE_TRANSIENT_PROBE line per (from, to) pair for the SAME
    // primitive. A transient row is unregistered, so the catalog never carries a COVERAGE cell for
    // it and primitiveConformanceCases cannot build its case; its per-lane execution verdict is
    // read back through kernelSpecPrimitiveLaneProbe (KernelPrimitiveLaneProbe.cpp), the same
    // probe KernelPrimitiveTransientLaneProbeTest runs.
    final Map<String, List<String>> transientLabels = new LinkedHashMap<>();
    for (String line : declarationReport.split("\n")) {
      if (line.isEmpty() || !line.startsWith("PRIMITIVE_TRANSIENT_PROBE ")) continue;
      final Matcher m = TRANSIENT_PROBE_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_TRANSIENT_PROBE line: " + line);
      // TRANSIENT_PROBE_LINE groups: 1 = kind, 2 = primitive, 3 = dtypeLabel, 4 = transientRowName.
      transientLabels.computeIfAbsent(m.group(1) + "/" + m.group(2), k -> new ArrayList<>()).add(m.group(3));
    }

    final Map<String, Set<DataType>> rowDtypes = new HashMap<>();
    final Map<String, List<String>> owners = new HashMap<>();
    final List<String> unwitnessed = new ArrayList<>();
    final Set<String> fallbackTags = new HashSet<>();
    int witnessCount = 0;
    for (String line : declarationReport.split("\n")) {
      if (line.isEmpty() || !line.startsWith("PRIMITIVE_WITNESS ")) continue;
      final Matcher m = WITNESS_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_WITNESS line: " + line);
      final String kind = m.group(1);
      final String primitive = m.group(2);
      final String dtypeCode = m.group(3);
      final String rowOrNone = m.group(4);
      final String tag = kind + "/" + primitive;
      if ("-".equals(dtypeCode) && "NONE".equals(rowOrNone)) {
        if (!transientLabels.containsKey(tag)) {
          unwitnessed.add(tag);
          continue;
        }
        fallbackTags.add(tag);
        continue;
      }
      final DataType dtype = KernelCatalogConstruction.dtypeFromCode(dtypeCode);
      assertTrue(dtype != null, "unrecognized PRIMITIVE_WITNESS dtype code: " + line);
      ++witnessCount;
      rowDtypes.computeIfAbsent(rowOrNone, k -> new HashSet<>()).add(dtype);
      owners.computeIfAbsent(rowOrNone + "|" + dtype, k -> new ArrayList<>()).add(tag);
    }
    assertTrue(witnessCount > 0,
        "kernelSpecPrimitiveDeclarationReport() produced no real PRIMITIVE_WITNESS cells -- "
            + "native/Java drifted out of sync (see KernelPrimitiveConformance.cpp's Tier 4 section)");
    assertTrue(unwitnessed.isEmpty(),
        "declared primitives with neither a PRIMITIVE_WITNESS row nor a PRIMITIVE_TRANSIENT_PROBE "
            + "isolation row (KernelPrimitiveConformance.cpp / TransientElementwiseRow.cpp): "
            + unwitnessed);

    final List<Object[]> result = new ArrayList<>();
    final Set<String> attributedTags = new HashSet<>();
    KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, NAMED_LANE_PROBE_LANES).forEach(args -> {
      final String coverageLabel = (String) args[0];
      final int firstSlash = coverageLabel.indexOf('/');
      final int lastSlash = coverageLabel.lastIndexOf('/');
      final int secondLastSlash = lastSlash < 0 ? -1 : coverageLabel.lastIndexOf('/', lastSlash - 1);
      if (firstSlash < 0 || secondLastSlash <= firstSlash) {
        result.add(args);
        return;
      }
      final String lane = coverageLabel.substring(0, firstSlash);
      final String row = coverageLabel.substring(firstSlash + 1, secondLastSlash);
      final String dtype = coverageLabel.substring(secondLastSlash + 1, lastSlash);
      final List<String> tags = owners.get(row + "|" + dtype);
      if (tags == null) {
        // Not one of this tier's own (row, dtype) cells -- e.g. the UNKNOWN_ENGINE census-
        // integrity case every primitiveConformanceCases call site unconditionally includes.
        result.add(args);
        return;
      }
      for (String tag : tags) {
        attributedTags.add(tag);
        result.add(new Object[] {lane + "/" + tag + "/" + dtype + "/" + row, args[1]});
      }
    });
    // A -NONE primitive's case on each named lane: the first of its declared transient dtype
    // labels that lane actually probed (kernelSpecPrimitiveLaneProbe answers
    // "NOT_RUN:no-such-cell" for a label the lane never built), judged by
    // KernelPrimitiveTransientLaneProbeTest#transientPrimitiveProbe's own verdict policy.
    final List<String> probeEngines = KernelPrimitiveTransientLaneProbeTest.probeEngines();
    for (String tag : fallbackTags) {
      final int slash = tag.indexOf('/');
      final String kind = tag.substring(0, slash);
      final String primitive = tag.substring(slash + 1);
      for (String engine : probeEngines) {
        final LaneUnderTest lane = KernelSpecLaneRowParityTest.laneForEngineName(engine);
        if (lane == null || !NAMED_LANE_PROBE_LANES.contains(lane)) continue;
        for (String dtypeLabel : transientLabels.get(tag)) {
          final String verdict = Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe(engine, kind, primitive, dtypeLabel);
          if (verdict == null || verdict.startsWith("NOT_RUN:no-such-cell")) continue;
          final String label = lane + "/" + tag + "/" + dtypeLabel + "/transient";
          attributedTags.add(tag);
          result.add(new Object[] {label,
              (Runnable) () -> new KernelPrimitiveTransientLaneProbeTest().transientPrimitiveProbe(label, verdict)});
          break;
        }
      }
    }
    // Fail closed: every -NONE primitive that reached this point must have produced at least one
    // named, attributed case, or the fallback was silently a no-op -- the exact hole this tier
    // exists to close.
    final List<String> silentFallbacks = new ArrayList<>();
    for (String tag : fallbackTags) {
      if (!attributedTags.contains(tag)) silentFallbacks.add(tag);
    }
    assertTrue(silentFallbacks.isEmpty(),
        "PRIMITIVE_TRANSIENT_PROBE fallback primitives no named lane probed at any declared dtype "
            + "label (kernelSpecPrimitiveLaneProbe answered NOT_RUN:no-such-cell everywhere): "
            + silentFallbacks);
    return result.stream();
  }

  /**
   * Every (lane, primitive, dtype, row) witness cell the live catalog actually derives, run
   * through the exact same production path {@link #namedLanePrimitiveConformance} uses -- now on
   * every {@link LaneUnderTest} lane, and including every {@code - NONE} primitive through its own
   * {@code PRIMITIVE_TRANSIENT_PROBE} isolation row instead of silently contributing no case (see
   * {@link #witnessLaneProbeCases}); a real cell that a lane declines at admission skips the same
   * named way every other {@code primitiveConformanceCases} case does.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("witnessLaneProbeCases")
  @Tag("fast")
  public void witnessPrimitiveConformance(String label, Runnable parity) {
    parity.run();
  }

  // ── ADR-0201 DWU-1.1: Triton segment-row EMISSION_DEFECT regressions ──────
  //
  // The row-shaped segment programs (ScatterIndexTemplates.h emitSegmentRowOwnerComputes) LOOP over the call's
  // rows a run-time number of times: the count is a SHAPE_TABLE word TAKEn at its constant position (ADR-0194),
  // held per presented position (ADR-0162). Triton read that token through the table's masked gather, which
  // leaves masked-off lanes undefined, so runtimeTripCount could not prove the count uniform and every row's
  // emission threw ("a run-time LOOP trip count must be one uniform value, not a tile"). tritonTableWord
  // (TritonKernelExprLane.cpp) reads a word at a constant position on the scalar path and splats it, which
  // tritonUniformScalar proves uniform. Each cell runs through the production path namedLanePrimitiveConformance
  // uses (KernelSpecLaneRowParityTest#primitiveConformanceCases: forced lane, admission audit, raw-bit diff
  // against native); an emission that throws again is CoverageOutcome.DEFECT there and FAILS its case.
  //
  // Every dtype each row declares is listed (KernelSpecRowsSG.cpp: the max/min backprops every float and
  // integer type, the prod/mean/sqrt_n backprops and both softmax rows the float types). A cell the lane
  // declines for another cause runs native and yields no case, so the list never narrows to what Triton
  // serves today.
  static Stream<Object[]> tritonSegmentRowEmissionRegressionCases() {
    final Set<DataType> floats =
        new HashSet<>(Arrays.asList(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE));
    final Set<DataType> numeric = new HashSet<>(floats);
    numeric.addAll(Arrays.asList(DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT,
        DataType.UINT32, DataType.LONG, DataType.UINT64));
    final Map<String, Set<DataType>> rows = new HashMap<>();
    for (String extremum : Arrays.asList("segment_max_bp", "segment_min_bp", "unsorted_segment_max_bp",
        "unsorted_segment_min_bp"))
      rows.put(extremum, numeric);
    for (String floating : Arrays.asList("segment_mean_bp", "segment_prod_bp", "unsorted_segment_mean_bp",
        "unsorted_segment_prod_bp", "unsorted_segment_sqrt_n_bp", "segment_softmax", "segment_softmax_bp"))
      rows.put(floating, floats);
    return KernelSpecLaneRowParityTest.primitiveConformanceCases(rows, EnumSet.of(LaneUnderTest.TRITON));
  }

  /**
   * ADR-0201 DWU-1.1: each {@link #tritonSegmentRowEmissionRegressionCases()} cell emits on the Triton lane and
   * matches native. The method selector needs the trailing wildcard
   * ({@code -Dtest=KernelPrimitiveConformanceTest#tritonSegmentRowEmissionRegression*}).
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("tritonSegmentRowEmissionRegressionCases")
  @Tag("fast")
  public void tritonSegmentRowEmissionRegression(String label, Runnable parity) {
    parity.run();
  }
}
