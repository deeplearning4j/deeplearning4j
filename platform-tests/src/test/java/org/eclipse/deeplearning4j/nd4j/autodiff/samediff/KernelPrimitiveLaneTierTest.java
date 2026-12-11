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
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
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
 * Fast per-primitive lane tier (ADR-0141): one small case per (lane, declared KernelSpec
 * primitive, dtype), derived centrally from {@code KernelPrimitiveConformance.cpp}'s {@code
 * PRIMITIVE_ROW} lines (additive to {@code kernelSpecPrimitiveDeclarationReport()}) and run
 * through the exact same production DSP path / native-op oracle {@link
 * KernelSpecLaneRowParityTest#primitiveConformanceCases} and {@link
 * KernelPrimitiveAllLaneConformanceTest} already use -- never a second runner.
 *
 * <p>{@code PRIMITIVE_ROW <EXPR|TENSOR> <primitive> <row>} names, for every declared ExprOp/
 * TensorOp primitive, the smallest registered KernelSpec row whose own program isolates it
 * (besides the target itself, only a leaf or the STORAGE_ROUND conversion boundary -- see that
 * native file's own Tier 3 doc comment); or {@code NONE:<reason>} when no such row exists. This
 * class crosses every real {@code PRIMITIVE_ROW} entry with every {@link LaneUnderTest} value and
 * every dtype any lane declares {@code SUPPLIED} ({@code PRIMITIVE_DECL <engine> DTYPE <code>
 * SUPPLIED}): the real per-(lane, row, dtype) admission is decided, as always, by {@code
 * kernelSpecCatalogReport()}'s own {@code COVERAGE} cells inside {@link
 * KernelSpecLaneRowParityTest#primitiveConformanceCases} -- this class only picks which rows and
 * which candidate dtypes are worth asking about. Every {@code NONE} entry becomes its own named,
 * skipped {@code GAP:} case, exactly like {@link
 * KernelPrimitiveAllLaneConformanceTest#declaredPrimitiveGapsAreExplicit} -- never silently
 * dropped.
 */
public class KernelPrimitiveLaneTierTest {

  private static final Pattern ROW_LINE = Pattern.compile("^PRIMITIVE_ROW (EXPR|TENSOR) (\\S+) (\\S+.*)$");
  private static final Pattern DECL_DTYPE_LINE = Pattern.compile("^PRIMITIVE_DECL (\\S+) DTYPE (\\S+) (\\S+)$");
  private static final Pattern UNIVERSE_LINE =
      Pattern.compile("^PRIMITIVE_DECL_UNIVERSE (\\S+) (EXPR|TENSOR) (\\d+)$");

  private static final String ROWS_PROPERTY = "kernelspec.laneTier.rows";
  private static final String PRIMITIVES_PROPERTY = "kernelspec.laneTier.primitives";
  private static final String LANES_PROPERTY = "kernelspec.laneTier.lanes";
  private static final String DTYPES_PROPERTY = "kernelspec.laneTier.dtypes";

  /**
   * Declaration report narrowed to a single trivial closure row ("add"): this class only parses
   * {@code PRIMITIVE_DECL}, {@code PRIMITIVE_DECL_UNIVERSE}, and {@code PRIMITIVE_ROW} (all of which
   * are always emitted for the full primitive universe regardless of the closure row filter), so
   * scoping {@code PRIMITIVE_CLOSURE} avoids deriving all ~600 rows serially (~10 min).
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

  /**
   * The native report's {@code DTYPE} short code decoded to the Java {@link DataType} it names: the
   * one reader of {@code kernelDTypeBitNames()}'s vocabulary (FP8 included), which feeds both
   * {@code PRIMITIVE_DECL ... DTYPE} and {@code COVERAGE} lines.
   */
  private static DataType shortDtypeCodeToJavaDataType(String code) {
    return KernelCatalogConstruction.dtypeFromCode(code);
  }

  /** One {@code PRIMITIVE_ROW} line: either a real isolating row, or a named gap. */
  private static final class RowPick {
    final String kind;       // "EXPR" | "TENSOR"
    final String primitive;  // exprOpName()/tensorOpName() spelling
    final String rowOrNone;  // row name, or "NONE:<reason>"

    RowPick(String kind, String primitive, String rowOrNone) {
      this.kind = kind;
      this.primitive = primitive;
      this.rowOrNone = rowOrNone;
    }

    boolean isGap() {
      return rowOrNone.startsWith("NONE:");
    }

    String row() {
      return rowOrNone;
    }

    String gapReason() {
      return rowOrNone.substring("NONE:".length());
    }
  }

  private static List<RowPick> parsePrimitiveRows(String declarationReport) {
    List<RowPick> picks = new ArrayList<>();
    for (String line : declarationReport.split("\n")) {
      Matcher m = ROW_LINE.matcher(line);
      if (!m.matches()) continue;
      picks.add(new RowPick(m.group(1), m.group(2), m.group(3)));
    }
    return picks;
  }

  /** {@code engine -> EXPR|TENSOR -> declared universe size}, from {@code PRIMITIVE_DECL_UNIVERSE}. */
  private static Map<String, Integer> primitiveUniverseSizes(String declarationReport) {
    Map<String, Integer> sizes = new TreeMap<>();
    for (String line : declarationReport.split("\n")) {
      Matcher m = UNIVERSE_LINE.matcher(line);
      if (!m.matches()) continue;
      sizes.putIfAbsent(m.group(2), Integer.parseInt(m.group(3)));
    }
    return sizes;
  }

  /**
   * Every dtype ANY engine handles itself (does not lane-wide exclude via {@code supplyType}) in
   * {@code PRIMITIVE_DECL <engine> DTYPE <code> <SUPPLIED|DECLINED>}. Note that in
   * {@code KernelPrimitiveConformance.cpp}, {@code SUPPLIED} means {@code lane.suppliesType(dtype)}
   * is true (lane-wide delegated to native), while {@code DECLINED} means the lane does not
   * lane-wide exclude that dtype and therefore evaluates it through its per-op tables.
   */
  private static Set<DataType> everyHandledDtype(String declarationReport) {
    Set<DataType> dtypes = new TreeSet<>();
    for (String line : declarationReport.split("\n")) {
      Matcher m = DECL_DTYPE_LINE.matcher(line);
      if (!m.matches()) continue;
      if (!"DECLINED".equals(m.group(3))) continue;
      DataType dtype = shortDtypeCodeToJavaDataType(m.group(2));
      if (dtype != null) dtypes.add(dtype);
    }
    return dtypes;
  }

  /**
   * {@code "{LANE}/{row}/{dtype}/{verdict}"} ({@link KernelSpecLaneRowParityTest}'s own {@code
   * CoverageCell#label()} format) rewritten to {@code "{LANE}/{row}/{dtype}/PRIMITIVE:{tag}"}.
   * Anchored from both ends (first "/" for the lane boundary, last two for dtype/verdict) because
   * a row name can itself contain a "/" (e.g. {@code "indexreduce/FirstIndex"}), so the row
   * segment in between must not be split on every slash.
   */
  private static String decorateLabel(String coverageLabel, String primitiveTag) {
    final int firstSlash = coverageLabel.indexOf('/');
    final int lastSlash = coverageLabel.lastIndexOf('/');
    final int secondLastSlash = lastSlash < 0 ? -1 : coverageLabel.lastIndexOf('/', lastSlash - 1);
    if (firstSlash < 0 || secondLastSlash <= firstSlash) {
      return coverageLabel + "/PRIMITIVE:" + primitiveTag;
    }
    final String lane = coverageLabel.substring(0, firstSlash);
    final String row = coverageLabel.substring(firstSlash + 1, secondLastSlash);
    final String dtype = coverageLabel.substring(secondLastSlash + 1, lastSlash);
    return lane + "/" + row + "/" + dtype + "/PRIMITIVE:" + primitiveTag;
  }

  private static Set<String> csvProperty(String key) {
    final String raw = System.getProperty(key, "").trim();
    if (raw.isEmpty()) return Collections.emptySet();
    final Set<String> out = new TreeSet<>();
    for (String part : raw.split(",")) {
      final String trimmed = part.trim();
      if (!trimmed.isEmpty()) out.add(trimmed);
    }
    return out;
  }

  private static String baseRowFromCoverageLabel(String coverageLabel) {
    final int firstSlash = coverageLabel.indexOf('/');
    final int lastSlash = coverageLabel.lastIndexOf('/');
    final int secondLastSlash = lastSlash < 0 ? -1 : coverageLabel.lastIndexOf('/', lastSlash - 1);
    if (firstSlash < 0 || secondLastSlash <= firstSlash) return null;
    final String rowToken = coverageLabel.substring(firstSlash + 1, secondLastSlash);
    return KernelCatalogConstruction.baseRowOf(rowToken);
  }

  private static boolean pickCanMatchRegex(Pattern pattern, RowPick pick, Set<LaneUnderTest> lanes,
                                           Set<DataType> dtypes) {
    final String tag = pick.kind + ":" + pick.primitive;
    if (pick.isGap()) return pattern.matcher("GAP:" + tag).find();
    final String row = pick.row();
    final boolean checkAlt = pattern.pattern().indexOf('@') >= 0;
    final boolean checkPair = pattern.pattern().indexOf('>') >= 0;
    final List<String> rowTokens = new ArrayList<>();
    rowTokens.add(row);
    if (checkAlt) {
      for (int i = 0; i < 8; i++) rowTokens.add(row + "@alt" + i);
    }
    final List<String> dtypeTokens = new ArrayList<>(dtypes.size());
    for (DataType dt : dtypes) dtypeTokens.add(dt.name());
    if (checkPair) {
      for (DataType base : dtypes) {
        for (String targetCode : KernelCatalogConstruction.COVERAGE_DTYPE_CODES) {
          final DataType target = KernelCatalogConstruction.dtypeFromCode(targetCode);
          if (target != null) dtypeTokens.add(base.name() + ">" + target.name());
        }
      }
    }
    for (LaneUnderTest lane : lanes) {
      for (String rowToken : rowTokens) {
        for (String dtypeToken : dtypeTokens) {
          if (pattern.matcher(lane.name() + "/" + rowToken + "/" + dtypeToken + "/PRIMITIVE:" + tag).find()) {
            return true;
          }
        }
      }
    }
    return pattern.matcher("conformance[" + row + "]/lanes-absent/PRIMITIVE:" + tag).find();
  }

  private static boolean laneCanMatchRegex(Pattern pattern, LaneUnderTest lane, List<RowPick> picks,
                                           Set<DataType> dtypes) {
    final Set<LaneUnderTest> single = EnumSet.of(lane);
    for (RowPick pick : picks) {
      if (!pick.isGap() && pickCanMatchRegex(pattern, pick, single, dtypes)) return true;
    }
    return false;
  }

  static Stream<Object[]> laneTierCases() {
    // Under -Dtest.cases.fromLog, skip building the catalog entirely if the log has no failure for this class.
    if (CaseFilterExtension.fromLogProperty() != null
        && !CaseFilterExtension.fromLogNamesClass(KernelPrimitiveLaneTierTest.class)) {
      return Stream.empty();
    }

    final String declarationReport = declarationReport();
    assertTrue(declarationReport != null && !declarationReport.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() returned nothing");
    final List<RowPick> allPicks = parsePrimitiveRows(declarationReport);
    assertFalse(allPicks.isEmpty(), "kernelSpecPrimitiveDeclarationReport() produced no PRIMITIVE_ROW lines -- "
        + "native/Java drifted out of sync (see KernelPrimitiveConformance.cpp's Tier 3 section)");
    final Set<DataType> allHandledDtypes = everyHandledDtype(declarationReport);
    assertFalse(allHandledDtypes.isEmpty(),
        "kernelSpecPrimitiveDeclarationReport() declared no lane-handled DTYPE for any engine");

    final Set<String> rowFilter = csvProperty(ROWS_PROPERTY);
    final Set<String> primitiveFilterRaw = csvProperty(PRIMITIVES_PROPERTY);
    final Set<String> primitiveFilter = new TreeSet<>();
    for (String p : primitiveFilterRaw) primitiveFilter.add(p.toUpperCase(Locale.ROOT));
    final Set<String> laneFilter = csvProperty(LANES_PROPERTY);
    final Set<String> dtypeFilter = csvProperty(DTYPES_PROPERTY);

    Set<LaneUnderTest> selectedLanes = EnumSet.allOf(LaneUnderTest.class);
    if (!laneFilter.isEmpty()) {
      selectedLanes = EnumSet.noneOf(LaneUnderTest.class);
      for (String name : laneFilter) selectedLanes.add(LaneUnderTest.valueOf(name));
    }

    Set<DataType> wantedDtypes = new TreeSet<>(allHandledDtypes);
    if (!dtypeFilter.isEmpty()) {
      wantedDtypes = new TreeSet<>();
      for (String name : dtypeFilter) wantedDtypes.add(DataType.valueOf(name));
    }

    final boolean explicitFiltered = !rowFilter.isEmpty() || !primitiveFilter.isEmpty()
        || !laneFilter.isEmpty() || !dtypeFilter.isEmpty();

    List<RowPick> picks = new ArrayList<>();
    for (RowPick pick : allPicks) {
      if (!rowFilter.isEmpty() && (pick.isGap() || !rowFilter.contains(pick.row()))) continue;
      if (!primitiveFilter.isEmpty()) {
        final String fullTag = (pick.kind + ":" + pick.primitive).toUpperCase(Locale.ROOT);
        final String bare = pick.primitive.toUpperCase(Locale.ROOT);
        if (!primitiveFilter.contains(fullTag) && !primitiveFilter.contains(bare)) continue;
      }
      picks.add(pick);
    }

    // Pre-filter rows and lanes against -Dtest.cases.match BEFORE sweeping native, so a regex-scoped run only
    // probes the matching rows (skipped under -Dtest.cases.fromLog, which matches by unfiltered invocation index).
    final String matchProp = CaseFilterExtension.fromLogProperty() == null
        ? CaseFilterExtension.matchProperty() : null;
    if (matchProp != null) {
      final Pattern matchPattern = Pattern.compile(matchProp);
      final List<RowPick> matchedPicks = new ArrayList<>();
      for (RowPick pick : picks) {
        if (pickCanMatchRegex(matchPattern, pick, selectedLanes, wantedDtypes)) matchedPicks.add(pick);
      }
      picks = matchedPicks;
      final Set<LaneUnderTest> matchedLanes = EnumSet.noneOf(LaneUnderTest.class);
      for (LaneUnderTest lane : selectedLanes) {
        if (laneCanMatchRegex(matchPattern, lane, picks, wantedDtypes)) matchedLanes.add(lane);
      }
      if (!matchedLanes.isEmpty()) selectedLanes = matchedLanes;
    }

    if (picks.isEmpty()) {
      if (explicitFiltered || matchProp != null) return Stream.empty();
      assertFalse(picks.isEmpty(), "no PRIMITIVE_ROW picks remained");
    }

    // Batch ALL distinct selected non-gap rows into ONE single primitiveConformanceCases sweep instead of looping
    // per-pick serially (eliminates ~120 repeated native row-sweep + inventory parses and duplicate row sweeps).
    final Map<String, Set<DataType>> batchedRowDtypes = new TreeMap<>();
    for (RowPick pick : picks) {
      if (!pick.isGap()) batchedRowDtypes.put(pick.row(), wantedDtypes);
    }

    final Map<String, List<Object[]>> casesByBaseRow = new HashMap<>();
    if (!batchedRowDtypes.isEmpty()) {
      KernelSpecLaneRowParityTest.primitiveConformanceCases(batchedRowDtypes, selectedLanes).forEach(args -> {
        final String coverageLabel = (String) args[0];
        final String baseRow = baseRowFromCoverageLabel(coverageLabel);
        if (baseRow != null) {
          casesByBaseRow.computeIfAbsent(baseRow, k -> new ArrayList<>()).add(args);
        }
      });
    }

    final Set<LaneUnderTest> lanesSnapshot = EnumSet.copyOf(selectedLanes);
    final List<Object[]> result = new ArrayList<>();
    for (RowPick pick : picks) {
      final String tag = pick.kind + ":" + pick.primitive;
      if (pick.isGap()) {
        final String label = "GAP:" + tag;
        result.add(new Object[] {label, (Runnable) () -> assumeTrue(false,
            label + ": no catalog row isolates this declared primitive (" + pick.gapReason() + ")")});
        continue;
      }
      final List<Object[]> rowCases = casesByBaseRow.get(pick.row());
      if (rowCases == null || rowCases.isEmpty()) {
        final String label = "conformance[" + pick.row() + "]/lanes-absent/PRIMITIVE:" + tag;
        result.add(new Object[] {label, (Runnable) () -> assumeTrue(false,
            "conformance[" + pick.row() + "]: this artifact's census has no non-native cell of the "
                + "requested rows on lanes " + lanesSnapshot)});
        continue;
      }
      for (Object[] args : rowCases) {
        final String decorated = decorateLabel((String) args[0], tag);
        result.add(new Object[] {decorated, args[1]});
      }
    }
    if (!explicitFiltered && matchProp == null) {
      assertFalse(result.isEmpty(), "no (lane, row, dtype) or GAP cases were produced at all -- "
          + "native/Java drifted out of sync");
    }
    return result.stream();
  }

  /**
   * Every (lane, row, dtype) case the real production catalog admits for a {@code PRIMITIVE_ROW}
   * isolating row, run through the exact same forced-lane admission audit / native-op oracle
   * comparison {@link KernelSpecLaneRowParityTest#laneRowParity} uses everywhere else. A lane that
   * is not loaded, or declines this specific row, skips with a named reason -- never a silent
   * pass. A {@code GAP:} case is a declared primitive with no isolating row at all, and always
   * skips, explaining why.
   */
  @ParameterizedTest(name = "{0}")
  @MethodSource("laneTierCases")
  @Tag("fast")
  public void primitiveLaneTier(String label, Runnable caseRunnable) {
    caseRunnable.run();
  }

  /**
   * Sanity floor (task requirement #3): every declared ExprOp/TensorOp primitive appears in
   * exactly one {@code PRIMITIVE_ROW} line -- neither missing (silently dropped) nor duplicated
   * (two conflicting verdicts for the same primitive).
   */
  @Test
  @Tag("fast")
  @Timeout(30)
  public void everyDeclaredPrimitiveHasExactlyOneRowLine() {
    final String declarationReport = declarationReport();
    final List<RowPick> picks = parsePrimitiveRows(declarationReport);
    assertFalse(picks.isEmpty(), "no PRIMITIVE_ROW lines found");

    final Map<String, Integer> universe = primitiveUniverseSizes(declarationReport);
    assertTrue(universe.containsKey("EXPR") && universe.containsKey("TENSOR"),
        "kernelSpecPrimitiveDeclarationReport() carries no PRIMITIVE_DECL_UNIVERSE EXPR/TENSOR line");

    final Map<String, Integer> seen = new TreeMap<>();
    final Set<String> duplicates = new TreeSet<>();
    for (RowPick pick : picks) {
      final String key = pick.kind + ":" + pick.primitive;
      final Integer prior = seen.put(key, seen.getOrDefault(key, 0) + 1);
      if (prior != null) duplicates.add(key);
    }
    assertTrue(duplicates.isEmpty(), "primitive(s) with more than one PRIMITIVE_ROW line: " + duplicates);

    long exprCount = seen.keySet().stream().filter(k -> k.startsWith("EXPR:")).count();
    long tensorCount = seen.keySet().stream().filter(k -> k.startsWith("TENSOR:")).count();
    assertEquals(universe.get("EXPR").longValue(), exprCount,
        "distinct EXPR primitives with a PRIMITIVE_ROW line != kExprOpCount");
    assertEquals(universe.get("TENSOR").longValue(), tensorCount,
        "distinct TENSOR primitives with a PRIMITIVE_ROW line != kTensorOpCount");

    final long gaps = picks.stream().filter(RowPick::isGap).count();
    System.out.println("KernelPrimitiveLaneTierTest: " + (picks.size() - gaps) + " primitives have an "
        + "isolating row; " + gaps + " are explicit NONE gaps (see primitiveLaneTier's GAP: cases).");
  }
}
