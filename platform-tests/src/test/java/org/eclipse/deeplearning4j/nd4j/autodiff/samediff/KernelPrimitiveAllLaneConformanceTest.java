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

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.eclipse.deeplearning4j.tests.extensions.CaseFilterExtension;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

/**
 * ADR-0141 W3 real-lane primitive tier. {@link KernelPrimitiveConformanceTest} proves every
 * {@code kernelSpecPrimitiveConformanceReport()} probe bit-matches the backend-free REFERENCE
 * lane; its own "Named-lane tier" forces every production lane through a curated set of 7 probe
 * classes (see its own {@code NAMED_LANE_PROBE_LANES}). This class generalizes both axes from
 * the SAME native probe table, deriving its case identity entirely from the live native reports --
 * never a hand-written per-backend row/primitive list:
 *
 * <ul>
 *   <li>{@link #allLanePrimitiveConformance}: EVERY probe class {@code
 *       kernelSpecPrimitiveConformanceReport()}'s {@code PRIMITIVE_CELL} lines actually carry
 *       today (FMA_POLICY, GEMM_CONTRACTION, TAKE_POSITIONS, SUM_FOLD_ORDER, STORAGE_ROUND,
 *       SELECT_IDIOM, INT_MINMAX_IDENTITY, SCALAR_MEETS_TILE, CARRIED_LOOP, MULTI_OUTPUT_REGION,
 *       NARROW_LANE_DTYPE, EXP_SCALED, REDUCE_MOMENTS, REDUCE_FIRST_MATCH, REDUCE_LAST_MATCH -- a
 *       future addition to {@code KernelPrimitiveConformance.cpp}'s {@code kProbes} is picked up
 *       automatically, no Java change required), forced through EVERY {@link LaneUnderTest} value
 *       (not just the named-lane-tier's four), via the exact production path {@link
 *       KernelSpecLaneRowParityTest#primitiveConformanceCases} / {@link
 *       KernelSpecLaneRowParityTest#laneRowParity} already uses: a forced single-op SameDiff plan,
 *       admission audit, raw-bit diff against the reference-lane oracle. A lane that declines a
 *       probe row, or is not loaded in this build, surfaces as the same named, explained {@code
 *       assumeTrue(false, ...)} skip every other row-parity case already uses -- never a silent
 *       pass. Each case's display name is reshaped to {@code
 *       <lane>/<EXPR|TENSOR>/<primitive>/<dtype>/<row>} for every {@code PRIMITIVE_CELL} whose own
 *       {@code PRIMITIVE_PROBE_TARGET} line names a declared primitive, so a passing cell credits
 *       exactly that primitive (see {@code tools/agent-workflow/coverage_ledger.py}'s
 *       {@code primitive_identity_from_display_name}) instead of vanishing into the
 *       {@code <lane>/<row>/<dtype>/<verdict>} shape no primitive can be recovered from.</li>
 *   <li>{@link #declaredPrimitiveGapsAreExplicit}: a HARD assertion, never a skip -- every
 *       declared EXPR/TENSOR primitive {@code kernelSpecPrimitiveDeclarationReport()}'s Tier 4
 *       {@code PRIMITIVE_WITNESS} lines name must have either a real witness row there or a
 *       {@code PRIMITIVE_TRANSIENT_PROBE} line (agent B's transient-row probe tier) naming it
 *       instead. A primitive with neither fails this test, listing every one by name -- a suite
 *       that skips an uncovered primitive is a partial suite, so this never degrades to
 *       {@code assumeTrue(false, ...)}.</li>
 * </ul>
 *
 * Reuses, without copying, {@link KernelSpecLaneRowParityTest#primitiveConformanceCases}
 * (package-private, same package) for Case construction / lane forcing / admission audit / oracle
 * comparison -- exactly what {@code KernelPrimitiveConformanceTest#namedLaneProbeCases} and {@code
 * KernelTwoProductFmaPolicyTest} already do. The {@code PRIMITIVE_DECL}/{@code PRIMITIVE_CELL}
 * line regexes below are copied verbatim from {@code KernelPrimitiveConformanceTest} because that
 * class's own copies are {@code private} and not reachable from this sibling class; dtype decoding
 * instead reuses {@link KernelCatalogConstruction#dtypeFromCode} directly (package-visible, same
 * package), never a second hand-maintained subset table.
 */
public class KernelPrimitiveAllLaneConformanceTest {

  private static final Pattern DECL_LINE =
      Pattern.compile("^PRIMITIVE_DECL (\\S+) (EXPR|TENSOR|DTYPE) (\\S+) (\\S+)$");
  private static final Pattern CELL_LINE = Pattern.compile("^PRIMITIVE_CELL (\\S+) (\\S+) (\\S+) (\\S+.*)$");
  private static final Pattern PROBE_TARGET_LINE =
      Pattern.compile("^PRIMITIVE_PROBE_TARGET (\\S+) (EXPR|TENSOR|STRUCTURAL) (\\S+)$");
  private static final Pattern PROBE_ROW_LINE = Pattern.compile("^PRIMITIVE_PROBE_ROW (\\S+) (\\S+)$");
  private static final Pattern WITNESS_LINE =
      Pattern.compile("^PRIMITIVE_WITNESS (EXPR|TENSOR) (\\S+) (\\S+) (\\S+)$");
  private static final Pattern TRANSIENT_PROBE_LINE =
      Pattern.compile("^PRIMITIVE_TRANSIENT_PROBE (EXPR|TENSOR) (\\S+) (\\S+) (\\S+)$");

  /**
   * Declaration report narrowed to a single trivial closure row ("add"): this class only parses
   * {@code PRIMITIVE_DECL}, {@code PRIMITIVE_WITNESS}, and {@code PRIMITIVE_TRANSIENT_PROBE} (all
   * emitted for the full universe regardless of the closure row filter), avoiding the ~10-minute
   * serial 600-row {@code PRIMITIVE_CLOSURE} derivation.
   */
  private static volatile String cachedDeclarationReport;

  private static String declarationReport() {
    String report = cachedDeclarationReport;
    if (report == null) {
      report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport(0L, "add");
      cachedDeclarationReport = report;
    }
    return report;
  }

  // ── Real-lane execution tier ─────────────────────────────────────────────

  /**
   * {@code probeLabel -> "EXPR:name" | "TENSOR:name"} for every {@code PRIMITIVE_PROBE_TARGET}
   * line whose target is a declared EXPR/TENSOR primitive (the same filter {@link
   * #probedPrimitives} applies): the owning primitive each {@code PRIMITIVE_CELL} label isolates,
   * keyed by the label itself so the (row, dtype) coverage cell below can splice it into the
   * case's display name.
   */
  private static Map<String, String> probeTargetsByLabel(String conformanceReport) {
    final Map<String, String> targets = new TreeMap<>();
    for (String line : conformanceReport.split("\n")) {
      final Matcher m = PROBE_TARGET_LINE.matcher(line);
      if (!m.matches()) continue;
      if ("STRUCTURAL".equals(m.group(2))) continue;
      targets.put(m.group(1), m.group(2) + ":" + m.group(3));
    }
    return targets;
  }

  /**
   * {@code probeLabel -> rowName} for every {@code PRIMITIVE_PROBE_ROW} line: the KernelSpec row
   * each row probe runs. A probe label's suffix is not always a row name (length and argument
   * variants), and a composition probe runs a graph with no catalog row, so it has no entry.
   */
  private static Map<String, String> probeRowsByLabel(String conformanceReport) {
    final Map<String, String> rows = new TreeMap<>();
    for (String line : conformanceReport.split("\n")) {
      final Matcher m = PROBE_ROW_LINE.matcher(line);
      if (m.matches()) rows.put(m.group(1), m.group(2));
    }
    return rows;
  }

  /**
   * {@code row -> {dtype...}} for EVERY probe class the live {@code
   * kernelSpecPrimitiveConformanceReport()} carries -- no class filter, unlike {@code
   * KernelPrimitiveConformanceTest#namedLaneProbeCases}'s curated 7 -- handed to {@link
   * KernelSpecLaneRowParityTest#primitiveConformanceCases} together with every {@link
   * LaneUnderTest} value, with the owning EXPR/TENSOR primitive token spliced into every
   * coverage label the same way {@code KernelPrimitiveConformanceTest#witnessLaneProbeCases}
   * already reshapes them, so a passing cell credits that primitive's ledger row instead of
   * vanishing into a lane/row/dtype/verdict name no primitive can be recovered from.
   */
  static Stream<Object[]> allLaneProbeCases() {
    if (CaseFilterExtension.fromLogProperty() != null
        && !CaseFilterExtension.fromLogNamesClass(KernelPrimitiveAllLaneConformanceTest.class)) {
      return Stream.empty();
    }
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveConformanceReport() returned nothing");
    final Map<String, String> targets = probeTargetsByLabel(report);
    assertFalse(targets.isEmpty(),
        "kernelSpecPrimitiveConformanceReport() carries no non-STRUCTURAL PRIMITIVE_PROBE_TARGET line -- "
            + "native/Java drifted out of sync (see KernelPrimitiveConformance.cpp's primitiveProbeTarget)");
    final Map<String, String> probeRows = probeRowsByLabel(report);
    assertFalse(probeRows.isEmpty(),
        "kernelSpecPrimitiveConformanceReport() carries no PRIMITIVE_PROBE_ROW line -- native/Java drifted out of sync");
    final Map<String, Set<DataType>> rowDtypes = new TreeMap<>();
    // probeLabel|dtype -> {owning primitive tags}, since two probe classes can reach the same
    // (row, dtype) cell while isolating different primitives: every owner needs its own named
    // case, exactly like witnessLaneProbeCases' owners map.
    final Map<String, List<String>> owners = new HashMap<>();
    int cellCount = 0;
    int attributed = 0;
    for (String line : report.split("\n")) {
      if (line.isEmpty() || !line.startsWith("PRIMITIVE_CELL ")) continue;
      final Matcher m = CELL_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_CELL line: " + line);
      ++cellCount;
      final String probe = m.group(1);
      // The row the probe runs, as native names it (a composition probe runs no row: skipped).
      final String row = probeRows.get(probe);
      if (row == null) continue;
      final DataType dtype = KernelCatalogConstruction.dtypeFromCode(m.group(2));
      assertTrue(dtype != null, "unrecognized PRIMITIVE_CELL dtype code: " + line);
      rowDtypes.computeIfAbsent(row, k -> new TreeSet<>()).add(dtype);
      final String target = targets.get(probe);
      if (target != null) {
        ++attributed;
        owners.computeIfAbsent(probe + "|" + dtype, k -> new ArrayList<>()).add(target);
      }
    }
    assertTrue(cellCount > 0, "kernelSpecPrimitiveConformanceReport() produced no PRIMITIVE_CELL lines");
    assertFalse(rowDtypes.isEmpty(), "no usable (row, dtype) pairs parsed from PRIMITIVE_CELL lines");
    assertTrue(attributed > 0,
        "no PRIMITIVE_CELL line named a primitive its own PRIMITIVE_PROBE_TARGET resolves -- the "
            + "probe table and its target wiring drifted apart (see KernelPrimitiveConformance.cpp)");

    Set<LaneUnderTest> selectedLanes = EnumSet.allOf(LaneUnderTest.class);
    Map<String, Set<DataType>> sweepRowDtypes = rowDtypes;
    final String matchProp = CaseFilterExtension.fromLogProperty() == null
        ? CaseFilterExtension.matchProperty() : null;
    if (matchProp != null) {
      final Pattern matchPattern = Pattern.compile(matchProp);
      final Map<String, Set<DataType>> filteredRows = new TreeMap<>();
      final Set<LaneUnderTest> matchedLanes = EnumSet.noneOf(LaneUnderTest.class);
      for (Map.Entry<String, Set<DataType>> entry : rowDtypes.entrySet()) {
        final String row = entry.getKey();
        for (DataType dt : entry.getValue()) {
          final List<String> tagsForCell = new ArrayList<>();
          for (Map.Entry<String, List<String>> owner : owners.entrySet()) {
            final int bar = owner.getKey().indexOf('|');
            final String probeRowName = probeRows.get(owner.getKey().substring(0, bar));
            final String probeDtype = owner.getKey().substring(bar + 1);
            if (row.equals(probeRowName) && dt.name().equals(probeDtype)) tagsForCell.addAll(owner.getValue());
          }
          boolean anyLaneMatched = false;
          for (LaneUnderTest lane : selectedLanes) {
            boolean laneMatched = false;
            if (tagsForCell.isEmpty()) {
              laneMatched = matchPattern.matcher(lane.name() + "/" + row + "/" + dt.name() + "/CENTRAL_TYPED_ADMISSION").find()
                  || matchPattern.matcher(lane.name() + "/" + row + "/" + dt.name() + "/SUPPLY").find();
            } else {
              for (String tag : tagsForCell) {
                final int colon = tag.indexOf(':');
                final String candidate = lane.name() + "/" + tag.substring(0, colon) + "/"
                    + tag.substring(colon + 1) + "/" + dt.name() + "/" + row;
                if (matchPattern.matcher(candidate).find()) {
                  laneMatched = true;
                  break;
                }
              }
            }
            if (laneMatched) {
              matchedLanes.add(lane);
              anyLaneMatched = true;
            }
          }
          if (anyLaneMatched) filteredRows.computeIfAbsent(row, k -> new TreeSet<>()).add(dt);
        }
      }
      if (filteredRows.isEmpty()) return Stream.empty();
      sweepRowDtypes = filteredRows;
      if (!matchedLanes.isEmpty()) selectedLanes = matchedLanes;
    }

    final List<Object[]> result = new ArrayList<>();
    KernelSpecLaneRowParityTest.primitiveConformanceCases(sweepRowDtypes, selectedLanes)
        .forEach(args -> {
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
          // The probe label that owns this coverage cell: the row alone is not unique across
          // probe classes (the same catalog row can carry two probes isolating different
          // primitives), so every probe label naming this row contributes its own tags and a
          // cell with no owner at all keeps the un-attributable label it already had.
          final List<String> tags = new ArrayList<>();
          for (Map.Entry<String, List<String>> owner : owners.entrySet()) {
            final int bar = owner.getKey().indexOf('|');
            final String probeRowName = probeRows.get(owner.getKey().substring(0, bar));
            final String probeDtype = owner.getKey().substring(bar + 1);
            if (row.equals(probeRowName) && probeDtype.equals(dtype)) tags.addAll(owner.getValue());
          }
          if (tags.isEmpty()) {
            result.add(args);
            return;
          }
          for (String tag : new TreeSet<>(tags)) {
            // tag is "EXPR:name" | "TENSOR:name" (probeTargetsByLabel's colon join, reused
            // verbatim against declaredPrimitivesByLane's own colon-joined set elsewhere in this
            // class); the coverage_ledger.py CASE_TIER4 shape witnessLaneProbeCases produces needs
            // EXPR|TENSOR and the primitive name as two SEPARATE slash-delimited tokens, not one
            // colon-joined token -- splice on the colon so the emitted label actually matches
            // <lane>/<EXPR|TENSOR>/<primitive>/<dtype>/<row>.
            final int colon = tag.indexOf(':');
            result.add(new Object[] {
                lane + "/" + tag.substring(0, colon) + "/" + tag.substring(colon + 1) + "/" + dtype + "/" + row,
                args[1]});
          }
        });
    return result.stream();
  }

  /**
   * Every probe class on every {@link LaneUnderTest} lane, through the real production DSP path.
   * A lane the running build does not load, or that declines a specific probe row, skips with a
   * named reason (see {@link KernelSpecLaneRowParityTest#laneRowParity}); it never silently
   * passes and never silently vanishes from the case list.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("allLaneProbeCases")
  @Tag("fast")
  public void allLanePrimitiveConformance(String label, Runnable parity) {
    parity.run();
  }

  // ── Declared-primitive gap ledger ───────────────────────────────────────

  /**
   * {@code lane -> {"EXPR:NAME" | "TENSOR:NAME", ...}} for every primitive {@code
   * kernelSpecPrimitiveDeclarationReport()} reports {@code TRANSLATED} or {@code COMPOSED} for
   * that lane (declaration/legality, never a correctness claim -- see that report's own doc
   * comment in {@code NativeOpsDsp.h}).
   */
  private static Map<String, Set<String>> declaredPrimitivesByLane(String declarationReport) {
    final Map<String, Set<String>> declared = new TreeMap<>();
    for (String line : declarationReport.split("\n")) {
      final Matcher m = DECL_LINE.matcher(line);
      if (!m.matches()) continue;
      final String lane = m.group(1), kind = m.group(2), name = m.group(3), verdict = m.group(4);
      if (!"EXPR".equals(kind) && !"TENSOR".equals(kind)) continue;
      if (!"TRANSLATED".equals(verdict) && !"COMPOSED".equals(verdict)) continue;
      declared.computeIfAbsent(lane, k -> new TreeSet<>()).add(kind + ":" + name);
    }
    return declared;
  }

  /**
   * {@code "EXPR:NAME" | "TENSOR:NAME"} for every {@code PRIMITIVE_PROBE_TARGET} line whose
   * target is not {@code STRUCTURAL} ({@code KernelPrimitiveConformance.cpp}'s {@code
   * primitiveProbeTarget}): the set of declared primitives this suite's probe table actually
   * isolates, lane-independent -- a probe either exists for a primitive or it does not; whether a
   * given lane ADMITS that probe's row is {@link #allLanePrimitiveConformance}'s concern, not this
   * ledger's.
   */
  private static Set<String> probedPrimitives(String conformanceReport) {
    final Set<String> probed = new TreeSet<>();
    for (String line : conformanceReport.split("\n")) {
      final Matcher m = PROBE_TARGET_LINE.matcher(line);
      if (!m.matches()) continue;
      if ("STRUCTURAL".equals(m.group(2))) continue;
      probed.add(m.group(2) + ":" + m.group(3));
    }
    return probed;
  }

  /**
   * One entry per (lane, declared primitive) pair with no isolating probe row -- see the class
   * javadoc. Each is deliberately prefixed {@code "GAP:"} so it can never be mistaken for a real
   * {@code LANE/row/dtype} case by tooling that scans this suite's display names (e.g. {@code
   * tools/agent-workflow/coverage_ledger.py}'s {@code CASE_TIER1_RE}, which anchors at the start
   * of the string and requires the row token to be lowercase).
   */
  static List<String> declaredPrimitiveGaps() {
    final String declarationReport = declarationReport();
    final String conformanceReport = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    final Map<String, Set<String>> declared = declaredPrimitivesByLane(declarationReport);
    final Set<String> probed = probedPrimitives(conformanceReport);
    final List<String> gaps = new ArrayList<>();
    for (Map.Entry<String, Set<String>> lane : declared.entrySet()) {
      for (String primitive : lane.getValue()) {
        if (!probed.contains(primitive)) gaps.add("GAP:" + lane.getKey() + "/" + primitive);
      }
    }
    return gaps;
  }

  /**
   * Every declared EXPR/TENSOR primitive (one {@code PRIMITIVE_WITNESS <EXPR|TENSOR> <name> ...}
   * line per primitive, lane-independent, {@code kernelSpecPrimitiveDeclarationReport()}'s Tier 4
   * -- see {@code KernelPrimitiveConformance.cpp}) that has neither a real witness row (a
   * {@code PRIMITIVE_WITNESS} line whose dtype/row fields are not {@code - NONE}) nor a {@code
   * PRIMITIVE_TRANSIENT_PROBE <EXPR|TENSOR> <name> <dtypeLabel> <transientRowName>} line naming it
   * (agent B's transient-row probe tier, same report): {@code "EXPR:NAME" | "TENSOR:NAME"}
   * entries, never silently dropped. A primitive covered by either mechanism is not a gap -- the
   * suite only requires ONE real executed test per primitive per lane class, not both.
   */
  static List<String> declaredPrimitiveWitnessGaps() {
    final String declarationReport = declarationReport();
    assertTrue(declarationReport != null && !declarationReport.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() returned nothing");
    final Set<String> universe = new TreeSet<>();
    final Set<String> witnessed = new TreeSet<>();
    final Set<String> transientProbed = new TreeSet<>();
    for (String line : declarationReport.split("\n")) {
      final Matcher witness = WITNESS_LINE.matcher(line);
      if (witness.matches()) {
        final String primitive = witness.group(1) + ":" + witness.group(2);
        universe.add(primitive);
        final boolean gap = "-".equals(witness.group(3)) && "NONE".equals(witness.group(4));
        if (!gap) witnessed.add(primitive);
        continue;
      }
      final Matcher transientProbe = TRANSIENT_PROBE_LINE.matcher(line);
      if (transientProbe.matches()) transientProbed.add(transientProbe.group(1) + ":" + transientProbe.group(2));
    }
    assertFalse(universe.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() produced no PRIMITIVE_WITNESS lines -- native/Java drifted "
            + "out of sync (see KernelPrimitiveConformance.cpp's Tier 4 section)");
    final List<String> gaps = new ArrayList<>();
    for (String primitive : universe) {
      if (!witnessed.contains(primitive) && !transientProbed.contains(primitive)) gaps.add(primitive);
    }
    return gaps;
  }

  /**
   * Hard failure, never a skip: a suite that skips an uncovered primitive is a partial suite.
   * Every declared EXPR/TENSOR primitive must be exercised by a real executed test on some lane --
   * either this file's own catalog-derived witness row ({@code PRIMITIVE_WITNESS}) or agent B's
   * transient-row probe tier ({@code PRIMITIVE_TRANSIENT_PROBE}). A primitive with neither is a
   * genuine, unacceptable hole in this suite, so this test fails and names every one of them.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void declaredPrimitiveGapsAreExplicit() {
    final List<String> gaps = declaredPrimitiveWitnessGaps();
    assertTrue(gaps.isEmpty(),
        "declared EXPR/TENSOR primitives with neither a PRIMITIVE_WITNESS row nor a "
            + "PRIMITIVE_TRANSIENT_PROBE line (KernelPrimitiveConformance.cpp): " + gaps);
  }

  /**
   * Sanity floor: the {@code PRIMITIVE_PROBE_TARGET} wiring itself must be present and at least
   * one declared primitive must actually be probed, or every case above is silently vacuous -- an
   * empty {@code @MethodSource} stream runs zero JUnit cases, which looks identical to "every
   * primitive is covered" unless something else asserts the wiring is alive.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void primitiveProbeTargetWiringIsPresent() {
    final String declarationReport = declarationReport();
    final String conformanceReport = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    final Map<String, Set<String>> declared = declaredPrimitivesByLane(declarationReport);
    assertFalse(declared.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() named no lane with a TRANSLATED/COMPOSED EXPR/TENSOR primitive");
    final Set<String> probed = probedPrimitives(conformanceReport);
    assertFalse(probed.isEmpty(),
        "kernelSpecPrimitiveConformanceReport() carries no non-STRUCTURAL PRIMITIVE_PROBE_TARGET line -- "
            + "native/Java drifted out of sync (see KernelPrimitiveConformance.cpp's primitiveProbeTarget)");
    System.out.println("KernelPrimitiveAllLaneConformanceTest: " + probed.size()
        + " distinct declared primitives have an isolating probe row; "
        + declaredPrimitiveGaps().size() + " (lane, primitive) pairs do not yet -- see "
        + "declaredPrimitiveGapsAreExplicit for the named list.");
  }

  /**
   * The reference harness's truth verdict, witnessed on constructed inputs (KernelPrimitiveConformance.cpp's
   * HARNESS_TRUTH_SELFCHECK lines through ReferenceTruthVerdict.h, the same functions nativeBaselineDetail
   * calls), independently of any op's current accuracy.
   * - Native is judged against the fp64 truth on its own: a lane sharing native's error does not turn
   *   native into the baseline (INC-19392576be92).
   * - An output is measured in its own storage type, so an INT32-input row's FLOAT32 output has a truth
   *   (INC-6a8e4357f777).
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void harnessTruthVerdictSelfCheck() {
    final String report = Nd4j.getNativeOps().kernelSpecPrimitiveConformanceReport();
    final Map<String, String> cases = new TreeMap<>();
    for (String line : report.split("\n")) {
      if (!line.startsWith("HARNESS_TRUTH_SELFCHECK ")) continue;
      final String rest = line.substring("HARNESS_TRUTH_SELFCHECK ".length());
      final int space = rest.indexOf(' ');
      assertTrue(space > 0, "unparseable HARNESS_TRUTH_SELFCHECK line: " + line);
      cases.put(rest.substring(0, space), rest.substring(space + 1));
    }
    assertEquals(4, cases.size(), "expected 4 HARNESS_TRUTH_SELFCHECK cases, got " + cases);
    assertEquals("truth: native 2636 ulp, lane 2636 ulp -> native loses half its mantissa: check native for a "
            + "narrowed intermediate; lane shares it (lane evaluates native's own scalar)",
        cases.get("native_and_lane_narrowed"));
    assertEquals("truth: native 2636 ulp, lane 3 ulp -> native loses half its mantissa: check native for a "
            + "narrowed intermediate",
        cases.get("native_narrowed_lane_exact"));
    assertEquals("truth: native 3 ulp, lane 2 ulp -> native is the baseline: the spec must change",
        cases.get("native_baseline"));
    assertEquals("compared=1 native=3 lane=0", cases.get("mixed_output_dtype"));
  }
}
