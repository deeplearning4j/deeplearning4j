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

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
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
import org.nd4j.linalg.factory.Nd4j;

/**
 * Agent B's transient-row probe tier (libnd4j graph/reference/KernelPrimitiveLaneProbe.h): EVERY
 * declared primitive this native factory isolates ({@code TransientElementwiseRow.cpp}'s {@code
 * transientPrimitiveRowSupported}) is executed and bit-checked on EVERY registered lane
 * ({@code kernelSpecPrimitiveProbeEngines()}), at every dtype the primitive's transient row
 * carries and the lane's own {@code ExprLaneTable::dtypeDomain} does not reject (a lane that
 * declares no domain is asked through its real admission) -- independent of whether any existing catalog row
 * happens to reach the primitive. This is the generalization {@link KernelPrimitiveConformanceTest}
 * (a curated, named set of 7 probe classes) and {@link KernelPrimitiveAllLaneConformanceTest}'s own
 * witness tier (one isolating row per primitive, but only when an existing REGISTERED catalog row
 * happens to be that isolating row) do not provide on their own.
 *
 * <p>Every {@code ExprOp} the Tier 4 witness census names is isolated ({@link
 * #transientProbeUniverseMatchesNativeFactory} fails by name on one that is not), including {@code
 * REDUCE_POSITION} (a FIRST_MATCH REDUCTION row, {@code TransientElementwiseRow.cpp}'s {@code
 * buildReducePositionRow}), the output-extent leaf {@code OUTPUT_EXTENT} (its own named floor is
 * {@link #outputExtentLeafIsProbedOnEveryLane}) and the
 * full CONVERT/BITCAST cross-dtype matrix ({@code KernelPrimitiveLaneProbe.cpp}'s
 * {@code addConversionMatrixDeclaration}), not just the identity target. 22 of the 26 declared
 * {@code TensorOp}s are isolated through {@code TransientElementwiseRow.cpp}'s {@code
 * transientPrimitiveTensorRow}, each with a construction-time proof (this file's own doc comment
 * above, {@code KernelPrimitiveLaneProbe.cpp}'s {@code assertRowRequestsTensorToken}) that the
 * row's REAL admission path requests the exact token it claims to isolate -- never a row chosen
 * because it merely happens to also reach the token. The four U26 optional whole-space norm
 * tokens ({@code WINDOW}, {@code TREE_FOLD}, {@code GATHER_ROW}, {@code CLASS_POSITION}) have no
 * transient row: until a whole-space lane states one, its coverage cell for the norm families'
 * rows is the typed decline (KernelLaneTables.h's TensorOp seal note) -- see {@link
 * #transientProbeTensorUniverseMatchesNativeFactory}'s own doc comment for how the census floor
 * keeps the covered set honest.
 */
public class KernelPrimitiveTransientLaneProbeTest {

  // ROWGRAPH: one line per RowGraph composition probe (KernelPrimitiveLaneProbe.cpp), whose cells run
  // the probe's graph on the lane at F16/BF16/F32/F64 and compare every real output.
  private static final Pattern TRANSIENT_PROBE_LINE =
      Pattern.compile("^PRIMITIVE_TRANSIENT_PROBE (EXPR|TENSOR|ROWGRAPH) (\\S+) (\\S+) (\\S+)$");
  // Copied from KernelPrimitiveAllLaneConformanceTest's own copy (private there, not reachable
  // from this sibling class).
  private static final Pattern WITNESS_LINE = Pattern.compile("^PRIMITIVE_WITNESS (EXPR|TENSOR) (\\S+) (\\S+) (\\S+)$");

  // kernelDTypeBitNames()'s own short-code vocabulary (libnd4j KernelDTypeBits.cpp), mirrored
  // here the same way KernelCatalogConstruction#dtypeFromCode's switch does, the two FP8 storages
  // (KDT_F8, KDT_F8_E5M2) included.
  private static final String[] DTYPE_LABELS = {
      "F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL",
      "F8", "F8_E5M2"
  };

  // The CONVERT/BITCAST cross-dtype matrix's own compound labels ("<from>to<to>",
  // KernelPrimitiveLaneProbe.cpp's addConversionMatrixDeclaration), built once as the full
  // DTYPE_LABELS cross product so transientProbeCases() can probe them exactly like a plain
  // DTYPE_LABELS code -- kernelSpecPrimitiveLaneProbe answers NOT_RUN:no-such-cell for any
  // combination the native harness did not actually build (e.g. a width-changing BITCAST pair,
  // or from == to), so trying every combination for every primitive is always safe.
  private static final List<String> PROBE_DTYPE_LABELS = buildProbeDtypeLabels();

  private static List<String> buildProbeDtypeLabels() {
    final List<String> labels = new ArrayList<>(Arrays.asList(DTYPE_LABELS));
    for (String from : DTYPE_LABELS) {
      for (String to : DTYPE_LABELS) {
        if (!from.equals(to)) labels.add(from + "to" + to);
      }
    }
    return labels;
  }

  private static List<String[]> declaredTransientPrimitives() {
    final String declarationReport = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(declarationReport != null && !declarationReport.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() returned nothing");
    // Deduplicated by (family, primitive): the CONVERT/BITCAST cross-dtype matrix
    // (KernelPrimitiveLaneProbe.cpp's addConversionMatrixDeclaration) emits one
    // PRIMITIVE_TRANSIENT_PROBE line per (from, to) pair for the SAME primitive name, which
    // would otherwise multiply transientProbeCases()'s outer loop by the matrix size for no
    // benefit (PROBE_DTYPE_LABELS already sweeps every compound label per primitive).
    final LinkedHashSet<String> seen = new LinkedHashSet<>();
    final List<String[]> declared = new ArrayList<>();  // {family, primitive}
    for (String line : declarationReport.split("\n")) {
      if (line.isEmpty() || !line.startsWith("PRIMITIVE_TRANSIENT_PROBE ")) continue;
      final Matcher m = TRANSIENT_PROBE_LINE.matcher(line);
      assertTrue(m.matches(), "unparseable PRIMITIVE_TRANSIENT_PROBE line: " + line);
      if (!seen.add(m.group(1) + "/" + m.group(2))) continue;
      declared.add(new String[] {m.group(1), m.group(2)});
    }
    return declared;
  }

  // Package-visible: KernelPrimitiveConformanceTest#witnessLaneProbeCases probes its transient
  // fallback primitives on this exact engine list.
  static List<String> probeEngines() {
    final String enginesText = Nd4j.getNativeOps().kernelSpecPrimitiveProbeEngines();
    final List<String> engines = new ArrayList<>();
    if (enginesText != null) {
      for (String engine : enginesText.split("\n")) {
        if (!engine.isEmpty()) engines.add(engine);
      }
    }
    return engines;
  }

  /**
   * The {@code -Dtest.cases.match} selection, applied before a cell is probed. {@link
   * CaseFilterExtension} disables an invocation only after its arguments exist, and here the
   * arguments are the probe's verdict, so without this a one-cell rerun still probes every cell.
   * Null (probe everything) when no match is set, and under {@code -Dtest.cases.fromLog}, whose
   * invocation indices need the unfiltered case list.
   */
  private static Pattern selectedCases() {
    if (!System.getProperty(CaseFilterExtension.FROM_LOG_PROPERTY, "").trim().isEmpty()) return null;
    final String match = System.getProperty(CaseFilterExtension.MATCH_PROPERTY, "").trim();
    return match.isEmpty() ? null : Pattern.compile(match);
  }

  /**
   * Probes one {engine, family, primitive, dtypeLabel} cell; null when the native harness built no
   * such cell. The cell is named on stderr before the native call: a lane that aborts the process
   * (an MLIR assertion is not an exception) otherwise ends the run with no test started and no
   * cell named.
   */
  private static Object[] probeCell(String[] cell) {
    final String label = String.join("/", cell);
    System.err.println("TRANSIENT_PROBE " + label);
    System.err.flush();
    final String verdict = Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe(cell[0], cell[1], cell[2], cell[3]);
    if (verdict == null || verdict.startsWith("NOT_RUN:no-such-cell")) return null;
    return new Object[] {label, verdict};
  }

  /**
   * One case per (engine, primitive, dtype) cell the native harness actually probed --
   * {@code kernelSpecPrimitiveLaneProbe} answering anything other than {@code
   * "NOT_RUN:no-such-cell"} is this suite's own proof that the cell was real, never guessed from
   * the dtype label list alone (a lane that never declared a dtype for a primitive, or an
   * unsupported primitive, contributes no case here at all).
   *
   * <p>The stream is lazy: a cell is probed when JUnit pulls its invocation, so verdicts report as
   * they are computed instead of after the whole sweep, and {@link #selectedCases()} keeps an
   * unselected cell from being probed at all. The candidate list is built eagerly (strings only)
   * so no {@code flatMap} sits between the probe and the consumer.
   */
  static Stream<Object[]> transientProbeCases() {
    final List<String[]> declared = declaredTransientPrimitives();
    assertFalse(declared.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() produced no PRIMITIVE_TRANSIENT_PROBE lines -- "
            + "native/Java drifted out of sync (see KernelPrimitiveLaneProbe.cpp)");

    final List<String> engines = probeEngines();
    assertFalse(engines.isEmpty(),
        "kernelSpecPrimitiveProbeEngines() named no lane -- no backend registered in this build?");

    final Pattern selected = selectedCases();
    final List<String[]> candidates = new ArrayList<>();
    for (String engine : engines) {
      for (String[] decl : declared) {
        for (String dtypeLabel : PROBE_DTYPE_LABELS) {
          final String[] cell = {engine, decl[0], decl[1], dtypeLabel};
          if (selected == null || selected.matcher(String.join("/", cell)).find()) candidates.add(cell);
        }
      }
    }
    return candidates.stream().map(KernelPrimitiveTransientLaneProbeTest::probeCell).filter(Objects::nonNull);
  }

  /**
   * MATCH passes; a lane's own named DECLINED reason is a named, explained {@code
   * assumeTrue(false, ...)} skip, never a silent pass; MISMATCH/THREW/NOT_REGISTERED/NOT_RUN fail.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("transientProbeCases")
  @Tag("fast")
  public void transientPrimitiveProbe(String label, String verdict) {
    if (verdict.startsWith("MATCH")) {
      return;
    }
    if (verdict.startsWith("DECLINED:")) {
      assumeTrue(false, label + ": " + verdict);
      return;
    }
    fail(label + ": " + verdict);
  }

  /**
   * Honest completeness floor for the EXPR side: every {@code EXPR} primitive {@code
   * kernelSpecPrimitiveDeclarationReport()}'s Tier 4 {@code PRIMITIVE_WITNESS} lines name must
   * appear in a {@code PRIMITIVE_TRANSIENT_PROBE} line too -- no exceptions. {@code
   * REDUCE_POSITION} is no longer a documented gap: {@code TransientElementwiseRow.cpp}'s {@code
   * buildReducePositionRow} isolates it through a FIRST_MATCH REDUCTION row (the one real
   * production path that ever builds an {@code ExprOp::REDUCE_POSITION} node,
   * {@code ReduceContract.cpp}'s {@code matchPositionProgram}). A primitive missing from both
   * reports fails this test by name -- never a silently shrinking universe.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void transientProbeUniverseMatchesNativeFactory() {
    assertUniverseCovered("EXPR", Collections.emptyList());
  }

  /**
   * The {@code TensorOp} half of the same floor. {@code WHEN}, {@code IOTA}, {@code PERMUTE} and
   * {@code PREFIX} are no longer documented gaps: {@code KernelPrimitiveLaneProbe.cpp}'s closure
   * probe now admits every transient row against BOTH reference lane presentations
   * ({@code RefWholeLane} AND {@code RefStreamedLane}, unioning each one's own ablation closure)
   * and sweeps a third, structural EXPAND of {@code READ}/{@code OFFSET}/{@code BELOW} (derived
   * from {@code TensorLaneTable::structuralPrimitives()}, never a hand-written list) alongside the
   * existing REDUCE/CONTRACT EXPAND sweep. {@code WHEN} is isolated by a {@code SCAN_WHEN} row
   * (the same minimal shape the real {@code cumsum} op declares) whose admission against {@code
   * RefStreamedLane} reaches {@code ScanStageHooks.h}'s {@code requireTokens(tables.tensors, {...,
   * WHEN, ...})} directly. {@code RefWholeLane} no longer declines this family outright: it
   * declares a {@code TensorizedCarriedRegionProvider} ({@code ReferenceKernelLane.h}), so its scan
   * admission takes the tensorized route, a serial scan over the provider's own primitives that
   * names no {@code WHEN}; the union with {@code RefStreamedLane}, whose per-position scan route
   * does name {@code WHEN}, is what still witnesses it. {@code PERMUTE}/{@code
   * PREFIX} are isolated by composition through the SAME {@code PLAIN_MAP} row {@code READ} already
   * uses: under the new structural-EXPAND sweep, that row's own {@code
   * requireTokens(tables.tensors, {READ, WIDEN, BROADCAST})} call recurses {@code
   * TensorLaneTable::legality()} into them, and ablating either one cascades to rejecting READ's
   * own EXPAND (a lane missing the primitive cannot {@code seal()} that EXPAND either), flipping
   * the row's admission from PASS to FAIL. {@code IOTA} is isolated the same way through the
   * EXISTING {@code GATHER} row's {@code admitIndexRead} call, which names {@code OFFSET}
   * directly -- {@code structuralPrimitives(OFFSET)} includes {@code IOTA}, so the identical
   * cascade applies. {@code DENSE_RECURRENCE}/SRU's own, separate mention of {@code IOTA} is now
   * reachable on {@code RefWholeLane}, which declares the provider, so that admission path no
   * longer declines before naming a token on it; it is unreachable on {@code RefStreamedLane},
   * which declares none, and it is still not the mechanism that closes this gap -- the {@code
   * GATHER} cascade above closes it on both presentations. A primitive missing from the report
   * fails this test by name -- never a silently shrinking universe.
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void transientProbeTensorUniverseMatchesNativeFactory() {
    assertUniverseCovered("TENSOR", Collections.emptyList());
  }

  private static final String LANE_NOT_AVAILABLE = "DECLINED:lane-not-available-on-this-host";

  /**
   * Vacuity floor. A {@code DECLINED} cell is a skip, so a harness defect that declines every cell
   * of a lane before the lane is asked anything reads as a green run (measured: 5784 of 5784 cells
   * skipped -- every {@code openvino} cell on "no DeviceProfile registered", every {@code
   * cpu_mlir} cell on "input 0 (source -1) has no recorded shape"). Every lane that runs on this
   * host must therefore bit-match the reference on at least one cell; the failure names the lane's
   * most frequent other verdict.
   */
  @Test
  @Tag("fast")
  public void everyRunnableLaneMatchesSomeTransientCell() {
    assumeTrue(selectedCases() == null,
        "a -D" + CaseFilterExtension.MATCH_PROPERTY + " run probes only the selected cells; the floor is over all of them");
    final Map<String, Integer> matches = new TreeMap<>();
    final Map<String, Map<String, Integer>> otherVerdicts = new TreeMap<>();
    transientProbeCases().forEach(probeCase -> {
      final String label = (String) probeCase[0];
      final String verdict = (String) probeCase[1];
      final String engine = label.substring(0, label.indexOf('/'));
      final boolean match = verdict.startsWith("MATCH");
      matches.merge(engine, match ? 1 : 0, Integer::sum);
      if (!match) otherVerdicts.computeIfAbsent(engine, e -> new TreeMap<>()).merge(verdict, 1, Integer::sum);
    });
    final List<String> vacuous = new ArrayList<>();
    for (Map.Entry<String, Integer> lane : matches.entrySet()) {
      if (lane.getValue() > 0) continue;
      final Map<String, Integer> verdicts = otherVerdicts.get(lane.getKey());
      if (verdicts.size() == 1 && verdicts.containsKey(LANE_NOT_AVAILABLE)) continue;
      final Map.Entry<String, Integer> top = Collections.max(verdicts.entrySet(), Map.Entry.comparingByValue());
      vacuous.add(lane.getKey() + ": 0 MATCH, " + top.getValue() + " cells answer \"" + top.getKey() + "\"");
    }
    assertTrue(vacuous.isEmpty(), "lanes whose transient probe verified nothing: " + vacuous);
  }

  /**
   * The output-extent leaf's own floor. {@code ExprOp::OUTPUT_EXTENT} (the extent of one output
   * axis, the leaf beside {@code OUTPUT_COORD}'s coordinate) is isolated by a transient row whose
   * body adds the extent named from the front (axis 0) to the one named from the end (axis -1), so
   * a lane that resolves either encoding wrongly, or both onto one axis, answers a different value
   * than the reference lane. {@link #transientPrimitiveProbe} already fails a cell that
   * mismatches; this floor adds what a per-cell sweep cannot say about one leaf. The leaf is
   * declared at all; every cell answers {@code MATCH} or {@code DECLINED}; a lane that matches no
   * cell of it declines the leaf by name (a {@code .reject()} reason that names {@code
   * OUTPUT_EXTENT}, as the oneDNN Graph lane's does) or is not present on this host, never one
   * whose harness declined the row for an unrelated reason before the lane was asked; and at
   * least one lane bit-matches the reference.
   */
  @Test
  @Tag("fast")
  public void outputExtentLeafIsProbedOnEveryLane() {
    boolean declared = false;
    for (String[] decl : declaredTransientPrimitives()) {
      if (decl[0].equals("EXPR") && decl[1].equals("output_extent")) declared = true;
    }
    assertTrue(declared,
        "kernelSpecPrimitiveDeclarationReport() declares no EXPR output_extent transient probe -- "
            + "TransientElementwiseRow.cpp's transientPrimitiveRowSupported lost its OUTPUT_EXTENT row");

    final List<String> engines = probeEngines();
    assertFalse(engines.isEmpty(),
        "kernelSpecPrimitiveProbeEngines() named no lane -- no backend registered in this build?");

    final List<String> failures = new ArrayList<>();
    int matched = 0;
    for (String engine : engines) {
      int laneMatches = 0;
      final Map<String, Integer> declines = new TreeMap<>();
      for (String dtypeLabel : DTYPE_LABELS) {
        final Object[] cell = probeCell(new String[] {engine, "EXPR", "output_extent", dtypeLabel});
        if (cell == null) continue;
        final String verdict = (String) cell[1];
        if (verdict.startsWith("MATCH")) {
          laneMatches++;
        } else if (verdict.startsWith("DECLINED:")) {
          declines.merge(verdict, 1, Integer::sum);
        } else {
          failures.add(cell[0] + ": " + verdict);
        }
      }
      matched += laneMatches;
      if (laneMatches > 0) continue;
      boolean namedLeaf = false;
      boolean onlyUnavailable = !declines.isEmpty();
      for (String verdict : declines.keySet()) {
        if (!verdict.equals(LANE_NOT_AVAILABLE)) onlyUnavailable = false;
        if (verdict.toLowerCase(Locale.ROOT).contains("output_extent")) namedLeaf = true;
      }
      if (onlyUnavailable) continue;
      if (!namedLeaf) {
        failures.add(engine + "/EXPR/output_extent: no cell matched and no decline names the leaf: " + declines.keySet());
        continue;
      }
      for (String verdict : declines.keySet()) {
        if (verdict.equals(LANE_NOT_AVAILABLE)
            || verdict.toLowerCase(Locale.ROOT).contains("output_extent")
            || verdict.contains("LANE_COMPUTE_TYPE:")
            || verdict.contains("DEVICE_LIMIT:")) continue;
        failures.add(engine + "/EXPR/output_extent: no cell matched and a decline does not name the leaf: " + verdict);
      }
    }
    assertTrue(failures.isEmpty(), "output_extent probe cells that neither matched nor declined by name: " + failures);
    assertTrue(matched > 0, "no lane bit-matched the reference on any output_extent cell");
  }

  private static void assertUniverseCovered(String family, List<String> knownGaps) {
    final String declarationReport = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
    assertTrue(declarationReport != null && !declarationReport.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() returned nothing");

    final TreeSet<String> universe = new TreeSet<>();
    for (String line : declarationReport.split("\n")) {
      final Matcher witness = WITNESS_LINE.matcher(line);
      if (!witness.matches()) continue;
      if (!family.equals(witness.group(1))) continue;
      universe.add(witness.group(2));
    }
    assertFalse(universe.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() produced no PRIMITIVE_WITNESS " + family + " lines -- "
            + "native/Java drifted out of sync");

    final TreeSet<String> transientCovered = new TreeSet<>();
    for (String[] decl : declaredTransientPrimitives()) {
      if (family.equals(decl[0])) transientCovered.add(decl[1]);
    }

    final List<String> unexpected = new ArrayList<>();
    for (String primitive : universe) {
      if (transientCovered.contains(primitive)) continue;
      if (knownGaps.contains(primitive)) continue;
      unexpected.add(primitive);
    }
    assertTrue(unexpected.isEmpty(), family
        + " primitives with neither transient-probe coverage nor a named, documented exception: "
        + unexpected);
  }
}
