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
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.DynamicTest.dynamicTest;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

/**
 * ADR-0141 standing invariant: {@code KernelLaneCoverage.cpp}'s coverage census and real DSP
 * admission must never disagree for the same (lane, row, dtype) cell. This is the "cannot
 * diverge" claim that {@code lane.admit(dispatch)} is the one predicate both {@code
 * KernelLaneCoverage.cpp}'s census and the real {@code setSegmentBackendOverride}/{@code
 * admitDispatch} runtime admission call (the same claim {@link LaneUnderTest#coverageVerdict}'s
 * own doc comment makes). It was found broken for {@code onednn_graph}/{@code cumsum}/FLOAT: the
 * census answered a non-{@code DECLINE} verdict while the live DSP, forced onto {@code onednn_graph},
 * failed to compile the segment at all ("graph backend cascade: no backend admitted segment ...
 * scan collective phases require position IO and an exact scalar index/value bridge"). See
 * {@code /tmp/census-runtime-invariant.md} for the full root-cause trace.
 *
 * <p>For every lane {@link LaneUnderTest#available()} on the active backend artifact, and every
 * distinct (row, dtype) cell a {@link KernelPrimitiveValueTest} case provides a minimal graph for
 * ({@link KernelPrimitiveValueTest#casesForCoverageInvariant}, deduplicated to one representative
 * case per (op, dtype) pair -- admission does not depend on which numeric example a case carries),
 * this test compiles that graph through the lane's own forced mode
 * ({@link KernelPrimitiveValueTest#attemptRealAdmission}, the identical placeholders/{@code
 * identityPad}/{@code buildOut}/{@code feeds} construction and {@code sd.output()}/{@link
 * LaneUnderTest#selectForPlan} admission {@link KernelPrimitiveValueTest#runOnLane} itself uses --
 * never a second, parallel harness) and holds the outcome to {@link LaneUnderTest#coverageVerdict}:
 *
 * <ul>
 *   <li>a non-{@code DECLINE} verdict (CENTRAL_TYPED_ADMISSION / SUPPLY / NATIVE_DEFERRED /
 *       DEVICE_BUILD_UNVERIFIED) must really admit -- real admission must not decline. Real admission
 *       is the live segment admission, which takes a SUPPLY cell as a native-region member of the
 *       lane's segment; the census itself counts only CENTRAL_TYPED_ADMISSION as admission (ADR-0184);</li>
 *   <li>a {@code DECLINE} verdict must really decline -- real admission must not silently admit,
 *       and must never crash the graph-backend cascade with anything other than a clean compile
 *       failure or a graceful per-segment decline.</li>
 * </ul>
 *
 * <p>A mismatch fails the case outright; it is never downgraded to a skip. The cells are only those of
 * the lanes this artifact runs ({@link LaneUnderTest#runnableHere}). A lane this artifact does not run
 * is no cell here, because a skipped cell asserts nothing. That lane's own backend batch runs its cells,
 * and there {@code runnableHere} FAILS when the lane is missing. {@link #cellsCoverEveryLaneThisArtifactRuns}
 * fails when no lane runs, and names the lanes left to other batches.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelLaneCoverageRuntimeInvariantTest {

  /**
   * ADR-0202 Decision 6: the batch-shared whole census, installed before any coverage read, so the lane cells the MLX
   * generator check reads (KernelSpecContract.laneCoverageCells, answered from a loaded whole census) and the cells
   * every forced-lane case holds real admission to are the batch's one sweep, never this JVM's own. Without a shared
   * file (or in the JVM that writes it) it does nothing and each read asks native as before.
   */
  @BeforeAll
  static void installSharedCensus() {
    SharedCatalogReport.useSharedCoverageCensus();
  }

  /**
   * One {@code (lane, representative case)} pair per distinct (engine, op, dtype) cell: {@link
   * KernelPrimitiveValueTest#casesForCoverageInvariant} often tables the same op at the same dtype
   * more than once (different shapes/values/layouts), and every one of those rows carries the
   * identical census cell and the identical real-admission answer -- admission is decided by the
   * op/dtype/lane triple, never by which numeric example a case carries. Deduplicating here, once,
   * keeps the real-DSP-compile cost at one call per distinct cell instead of one per table row,
   * the same order of magnitude {@link KernelPrimitiveValueTest#primitiveValueCases} already runs
   * in the normal CPU batch.
   */
  static Stream<Object[]> cells() {
    List<KernelPrimitiveValueTest.Case> cases = KernelPrimitiveValueTest.casesForCoverageInvariant();
    List<Object[]> out = new ArrayList<>();
    for (LaneUnderTest lane : LaneUnderTest.values()) {
      // Not a cell of this batch: the lane's own backend batch runs it (runnableHere FAILS there when it is missing).
      if (!lane.runnableHere()) continue;
      Set<String> seen = new LinkedHashSet<>();
      for (KernelPrimitiveValueTest.Case c : cases) {
        // The call's census cell: a row whose output type is a call argument (cast, bitcast) has one cell per
        // (dtype, target), so two cases of one dtype with different targets are two cells.
        String token = LaneUnderTest.callToken(c.row(), c.dtype, c.outputType);
        if (!seen.add(c.op + '\u001f' + token)) continue;
        String displayName = lane.coverageEngineName + "/" + c.op + "/" + token;
        out.add(new Object[] {displayName, lane, c});
      }
    }
    return out.stream();
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("cells")
  @Tag("fast")
  public void censusAgreesWithRealAdmission(
      String displayName, LaneUnderTest lane, KernelPrimitiveValueTest.Case c) {
    assertTrue(lane.runnableHere(), displayName + ": cells() gave a cell to lane " + lane + ", which does not run here");

    // The census is keyed by the registered KernelSpec row the case's graph resolves to, never by
    // the case's free-text label (c.op). A row the registry does not know has no census cell at all,
    // which LaneUnderTest#coverageVerdict reports as DECLINE: that is a wrong key, not a lane
    // decline, so it fails here before any verdict is compared.
    String row = c.row();
    assertNotNull(
        KernelSpecContract.contract(row),
        displayName
            + ": case label '"
            + c.op
            + "' resolves to KernelSpec row '"
            + row
            + "', which is not a registered row or alias; the census has no cell for it, so a "
            + "DECLINE verdict would be manufactured by the lookup. Map the label to the row the "
            + "case's graph resolves to (KernelPrimitiveValueTest.ROW_OF_LABEL)");

    // The census predicate evaluated on the case's OWN call (coordinator ruling 6c2725a5): the per-role operand types
    // (gather's index, Where's condition), call form and extents the plan's slot holds, never the row's representative
    // sample, which may be another call of the same (row, dtype).
    KernelSpecContract.LaneCallCoverage census = lane.coverageOfCall(row, KernelPrimitiveValueTest.realCallOf(c));
    String verdict = census.getVerdict();
    String declineReason = KernelPrimitiveValueTest.attemptRealAdmission(lane, c);

    if ("DECLINE".equals(verdict)) {
      assertNotNull(
          declineReason,
          displayName
              + ": census says DECLINE ("
              + census.getCause() + " " + census.getReason()
              + ") on this very call but real admission admitted the op -- the census answered ahead of (or "
              + "disagrees with) the real admission walk");
    } else {
      assertNull(
          declineReason,
          displayName
              + ": census says "
              + verdict
              + " on this very call but real admission declined: "
              + declineReason);
    }
  }

  /**
   * The population {@link #cells} checks: every lane this artifact runs gave cells, and at least one lane runs, so the
   * parameterized invariant never passes by checking nothing. Every lane left to another backend batch is named, with
   * the reason it does not run here.
   */
  @Test
  @Tag("fast")
  public void cellsCoverEveryLaneThisArtifactRuns() {
    Map<LaneUnderTest, Integer> cellsPerLane = new LinkedHashMap<>();
    cells().forEach(cell -> cellsPerLane.merge((LaneUnderTest) cell[1], 1, Integer::sum));
    Map<String, String> elsewhere = new LinkedHashMap<>();
    for (LaneUnderTest lane : LaneUnderTest.values()) {
      if (lane.runnableHere()) {
        assertTrue(cellsPerLane.getOrDefault(lane, 0) > 0,
            "lane " + lane + " runs on this artifact, but cells() gave it no cell");
      } else {
        elsewhere.put(lane.name(), lane.available() ? lane.executionRefusal() : lane.assumptionMessage());
      }
    }
    assertFalse(cellsPerLane.isEmpty(),
        "no lane runs on this artifact, so the census-vs-admission invariant checked nothing; lanes and why: "
            + elsewhere);
    log.info("COVERAGE_RUNTIME_INVARIANT_LANES ran={} lanes_left_to_their_own_batch={}", cellsPerLane, elsewhere);
  }

  /** How many disagreement lines one engine's failure quotes; the count line states the rest. */
  private static final int QUOTED_DISAGREEMENTS_PER_ENGINE = 200;

  /** How many leading report lines a failure with no coverage section quotes. */
  private static final int QUOTED_REPORT_HEAD_LINES = 40;

  /**
   * Why the runtime agreement report has no COVERAGE_LANE_TOTALS line. formatKernelLaneRuntimeAgreementReport
   * (KernelLaneCoverage.cpp) writes that line for every selected lane after its identity sweep, and with no lane named
   * every registered lane is selected, so its absence means the sweep threw. kernelSpecRuntimeAgreementReport
   * (NativeOps_dsp_shared.cpp) then returns one line, COVERAGE_RUNTIME_AGREEMENT_ERROR and the exception's text, in
   * place of the report. Quotes every *_ERROR line and the report's head so the failure names the throw.
   */
  private static String missingCoverageSection(String report) {
    String[] lines = report.split("\n");
    List<String> errors = new ArrayList<>();
    for (String raw : lines) {
      String line = raw.trim();
      int space = line.indexOf(' ');
      String first = space < 0 ? line : line.substring(0, space);
      if (first.endsWith("_ERROR")) errors.add(line);
    }
    StringBuilder message = new StringBuilder();
    message
        .append("the runtime agreement report names no lane (no COVERAGE_LANE_TOTALS line); report length=")
        .append(report.length())
        .append(" chars, ")
        .append(lines.length)
        .append(" lines\nthrown sections (")
        .append(errors.size())
        .append("):\n");
    for (String error : errors) message.append(error).append('\n');
    message.append("report head:\n");
    for (int i = 0; i < Math.min(lines.length, QUOTED_REPORT_HEAD_LINES); i++) message.append(lines[i]).append('\n');
    return message.toString();
  }

  /** nativeSlotRegionRejection's decline of a generator draw on a lane that binds none (NativeSlotRegion.cpp). */
  private static final String UNBOUND_GENERATOR_DECLINE = "a random op draws from the native generator";

  /**
   * ADR-0201 Decision 7.9: the census asks graph::admitSlotMemberOnLane, the planner's own member question, of each
   * cell's call slot. A central admission answers first. Only a member the lane supplies as a native region is then
   * asked whether the region can be built for the slot (nativeSlotRegionRejection), which includes whether the lane
   * binds the live RandomGenerator into the region (LaneTableTraits::bindsNativeRegionRandomGenerator).
   *
   * <p>A stateful random row does not need a native region to keep its generator. Its central program carries the
   * draw's state as a UINT32[4] GENERATOR runtime operand (RowDispatchSelect.cpp describeRuntimeState): LIVE when the
   * seed IArg is absent or 0, RESET when it is set. MLX loads those words at input slot.inputs.size()
   * (MlxKernelExprLane.cpp) and realizes POISSON's bounded attempt loop through its LOOP token. So random_poisson FLOAT
   * (OP_TRAIT_STATEFUL, seed IArg 0) is a CENTRAL_TYPED_ADMISSION on MLX, not a SUPPLY.
   *
   * <p>No MLX cell may be declined for an unbound generator: MLX declares the binding, and it is the only lane that
   * declares native regions at all.
   *
   * <p>A cell of lane MLX, under the same rule as {@link #cells}: it exists only where MLX runs
   * ({@link LaneUnderTest#runnableHere}, which FAILS in MLX's own batch when MLX is missing), never as a skip on an
   * artifact that does not build MLX (CUDA). A factory with no lane yields no test.
   */
  @TestFactory
  @Tag("fast")
  public Stream<DynamicTest> mlxAdmitsStatefulRandomRowsWithTheirGenerator() {
    LaneUnderTest lane = LaneUnderTest.MLX;
    if (!lane.runnableHere()) return Stream.empty();
    return Stream.of(dynamicTest(lane.coverageEngineName + "/random generator binding",
        () -> assertStatefulRandomRowsKeepTheirGenerator(lane)));
  }

  private static void assertStatefulRandomRowsKeepTheirGenerator(LaneUnderTest lane) {
    KernelSpecContract.CoverageCell poisson = null;
    List<String> unbound = new ArrayList<>();
    for (KernelSpecContract.CoverageCell cell : KernelSpecContract.laneCoverageCells(lane.coverageEngineName)) {
      if (!lane.coverageEngineName.equals(cell.getEngine())) continue;
      String detail = cell.getDetail() == null ? "" : cell.getDetail();
      if (detail.contains(UNBOUND_GENERATOR_DECLINE)) {
        unbound.add(cell.getRow() + "/" + cell.getKey() + " " + cell.getVerdict() + " " + detail);
      }
      if ("random_poisson".equals(cell.getRow()) && cell.getDtype() == DataType.FLOAT) poisson = cell;
    }
    assertNotNull(poisson, "the census has no mlx random_poisson FLOAT cell");
    assertEquals(
        "CENTRAL_TYPED_ADMISSION",
        poisson.getVerdict(),
        "mlx random_poisson FLOAT (central RNG program with a GENERATOR runtime operand): "
            + poisson.getCause()
            + " "
            + poisson.getDetail());
    assertTrue(
        unbound.isEmpty(),
        "mlx binds its native regions' generator, yet the census declined these cells for an unbound one: "
            + unbound);
  }

  /**
   * ADR-0200 WU-0.3 / ADR-0201 Decision 7.9: the census books the runtime member admission's own
   * answer ({@code admitMemberOnLane}, the call the segment planner makes per slot) for each cell's
   * dispatch. So per engine, the number of cells whose census verdict class (CENTRAL_TYPED_ADMISSION
   * = admitted, SUPPLY = native region, anything else = declined) differs from that answer must be 0.
   * The number of cells whose answer absorbed a defect that production would have thrown
   * ({@code kernelSpecCensusAbsorbsDefect}) must also be 0: such a throw is a disagreement by
   * definition. Every engine with a {@code COVERAGE_LANE_TOTALS} line must state
   * {@code COVERAGE_RUNTIME_AGREEMENT <engine> <asked> <disagreeing> <threw>}, and must have asked
   * about at least one cell; an engine that never asked the runtime measures nothing.
   */
  @Test
  @Tag("fast")
  public void censusVerdictsAgreeWithRuntimeMemberAdmissionOnEveryEngine() {
    // Every lane's identity sweep (minutes cold): batch-shared when run_test_batch.sh writes the shared report
    // (SharedCatalogReport, ADR-0202 Decision 6), rendered here otherwise. Only census facts are read below (lane
    // names, asked/disagreeing/threw), never TOTALS' per-process witnessed column.
    String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.RUNTIME_AGREEMENT);
    assertNotNull(report, "kernelSpecRuntimeAgreementReport returned no report");
    Set<String> engines = new LinkedHashSet<>();
    Map<String, long[]> agreement = new LinkedHashMap<>();
    Map<String, List<String>> disagreements = new LinkedHashMap<>();
    for (String raw : report.split("\n")) {
      String line = raw.trim();
      String[] fields = line.split(" ");
      if (fields.length < 2) continue;
      if ("COVERAGE_LANE_TOTALS".equals(fields[0])) {
        engines.add(fields[1]);
      } else if ("COVERAGE_RUNTIME_AGREEMENT".equals(fields[0])) {
        assertFalse(fields.length != 5, "malformed agreement line: " + line);
        agreement.put(
            fields[1],
            new long[] {
              Long.parseLong(fields[2]), Long.parseLong(fields[3]), Long.parseLong(fields[4])
            });
      } else if ("COVERAGE_RUNTIME_DISAGREEMENT".equals(fields[0])) {
        disagreements.computeIfAbsent(fields[1], k -> new ArrayList<>()).add(line);
      }
    }
    if (engines.isEmpty()) fail(missingCoverageSection(report));

    List<String> failures = new ArrayList<>();
    for (String engine : engines) {
      long[] counts = agreement.get(engine);
      if (counts == null) {
        failures.add(engine + ": no COVERAGE_RUNTIME_AGREEMENT line");
        continue;
      }
      long asked = counts[0];
      long disagreeing = counts[1];
      long threw = counts[2];
      if (asked == 0) {
        failures.add(engine + ": the census asked the runtime member admission about no cell");
      }
      if (disagreeing == 0 && threw == 0) continue;
      List<String> lines = disagreements.getOrDefault(engine, new ArrayList<>());
      failures.add(
          engine
              + ": asked="
              + asked
              + " disagreeing="
              + disagreeing
              + " threw="
              + threw
              + " ("
              + lines.size()
              + " cells listed)");
      failures.addAll(lines.subList(0, Math.min(lines.size(), QUOTED_DISAGREEMENTS_PER_ENGINE)));
    }
    if (!failures.isEmpty()) {
      fail(
          "census verdicts disagree with the runtime member admission:\n"
              + String.join("\n", failures));
    }
  }
}
