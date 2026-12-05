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
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.Stream;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

/**
 * ADR-0202 witness: every scoped coverage entry answers exactly what the whole report answers for its scope, so a
 * caller migrated off {@code kernelSpecCatalogReport()} / {@code allCoverageCells()} reads the same facts.
 *
 * <ul>
 *   <li>{@code laneCoverageCells} / {@code laneRowCoverageCells}: the whole census's cells of that lane (and rows),
 *       verdict, cause and detail;
 *   <li>{@code runtimeAgreementReport}: the whole report's {@code COVERAGE_LANE_TOTALS} /
 *       {@code COVERAGE_RUNTIME_AGREEMENT} / {@code COVERAGE_RUNTIME_DISAGREEMENT} lines of that lane, in order;
 *   <li>{@code catalogSectionReport}: each section alone is the whole report's slice for it, and the sections
 *       concatenated are the whole report, which is itself byte-identical across calls
 *       (KernelSpecCatalogConsistencyTest#registryIndexes) and ends with the device-type legalization section
 *       (DeviceTypeLegalizationTest);
 *   <li>{@code observedCoverageReport}: the whole report's {@code COVERAGE_OBSERVED} lines;
 *   <li>{@code kernelSpecRowSweepReport}: the whole report's {@code COVERAGE_EXPECTED},
 *       {@code COVERAGE_BASE_NOT_A_CELL}, {@code COVERAGE_PROFILE}, {@code COVERAGE_CELL_MAPPING},
 *       {@code COVERAGE_NATIVE} and {@code COVERAGE_NATIVE_LANE} lines of the swept rows on the registered lanes.
 * </ul>
 *
 * The whole side (the whole report, the whole census, the export document) comes from {@link SharedCatalogReport}:
 * the batch-shared file when run_test_batch.sh writes one (rendered in the writer stage's JVM), rendered in this JVM
 * otherwise. The scoped side is always rendered fresh in this JVM, before the whole side in each test, so with the
 * shared file every equality is scoped (this JVM) against whole (the writer's JVM), and a scoped entry never reads
 * cells a whole sweep left in this JVM's cache. The two witnesses that need the whole report rendered in their own
 * process (the sections as its slices, and the observed evidence as its observed lines) run in
 * SharedCatalogReportWriterTest's JVM, once per batch, whenever it writes the whole report; here otherwise.
 */
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class ScopedCoverageReportWitnessTest {

  /** A plain elementwise row, a row keyed by its output-type argument, and a reduction. */
  private static final String[] SWEPT_ROWS = {"add", "cast", "reduce_sum"};

  /** kernelSpecCatalogReport's sections, in report order. */
  private static final String[] CATALOG_SECTIONS = {
    "consistency",
    "coverage",
    "reference",
    "library_semantics",
    "checkable_expr",
    "delegation_projection",
    "selector_overlap",
    "dtype_sweep_gap",
    "delegation_vocab",
    "route_verdict_fallback",
    "publish_order",
    "program_conditions",
    "device_type_legalization"
  };

  private static final Set<String> AGREEMENT_RECORDS =
      new LinkedHashSet<>(
          Arrays.asList(
              "COVERAGE_LANE_TOTALS", "COVERAGE_RUNTIME_AGREEMENT", "COVERAGE_RUNTIME_DISAGREEMENT"));

  /** Why a same-process whole-report witness does not run in a consumer JVM of the batch-shared report. */
  private static final String WITNESSED_BY_THE_WRITER =
      "the JVM that writes the batch-shared report (SharedCatalogReportWriterTest, or the gate's "
          + "KernelSpecCatalogConsistencyTest) runs this witness once, on the whole report it wrote "
          + "(SharedCatalogReport.writeWitnessed)";

  private static String wholeReport;

  private static Collection<KernelSpecContract.CoverageCell> allCells;

  static Stream<LaneUnderTest> lanes() {
    return Stream.of(LaneUnderTest.OPENVINO, LaneUnderTest.MLX);
  }

  /** The whole census is the batch's shared one when run_test_batch.sh wrote it, installed before any whole read. */
  @BeforeAll
  static void installSharedCensus() {
    SharedCatalogReport.useSharedCoverageCensus();
  }

  /** The whole catalog report, read once per JVM on first ask: batch-shared, or rendered here (SharedCatalogReport). */
  private static synchronized String wholeReport() {
    if (wholeReport == null) {
      wholeReport = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL);
      assertNotNull(wholeReport, "kernelSpecCatalogReport returned no report");
    }
    return wholeReport;
  }

  /** The whole census's cells, read once per JVM on first ask: the installed shared census, or computed natively. */
  private static synchronized Collection<KernelSpecContract.CoverageCell> allCoverageCells() {
    if (allCells == null) {
      allCells = KernelSpecContract.allCoverageCells();
      assertNotNull(allCells, "allCoverageCells returned no cells");
    }
    return allCells;
  }

  /** {@code "<row> <key>" -> "<verdict> | <cause> | <detail>"} of {@code engine}'s own cells (no alternative). */
  private static Map<String, String> cellFacts(
      Collection<KernelSpecContract.CoverageCell> cells, String engine, Set<String> rows) {
    Map<String, String> facts = new TreeMap<>();
    for (KernelSpecContract.CoverageCell cell : cells) {
      if (!engine.equals(cell.getEngine()) || cell.getRow().indexOf('@') >= 0) continue;
      if (rows != null && !rows.contains(cell.getRow())) continue;
      facts.put(
          cell.getRow() + ' ' + cell.getKey(),
          cell.getVerdict() + " | " + cell.getCause() + " | " + cell.getDetail());
    }
    return facts;
  }

  /** The lines of {@code report} whose first field is one of {@code records} and whose second is {@code engine}. */
  private static List<String> engineRecordLines(String report, String engine, Set<String> records) {
    List<String> lines = new ArrayList<>();
    for (String line : report.split("\n")) {
      String[] fields = line.split(" ", 3);
      if (fields.length >= 2 && records.contains(fields[0]) && engine.equals(fields[1])) lines.add(line);
    }
    return lines;
  }

  /** The lines of {@code report} starting with {@code prefix}, in order. */
  private static List<String> prefixLines(String report, String prefix) {
    List<String> lines = new ArrayList<>();
    for (String line : report.split("\n")) if (line.startsWith(prefix)) lines.add(line);
    return lines;
  }

  /** The registered lanes the whole report names ({@code COVERAGE_LANES a,b,...}). */
  private static Set<String> registeredLanes(String report) {
    List<String> lanes = prefixLines(report, "COVERAGE_LANES ");
    assertEquals(1, lanes.size(), "the whole report must name its lanes once");
    return new LinkedHashSet<>(Arrays.asList(lanes.get(0).substring("COVERAGE_LANES ".length()).split(",")));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("lanes")
  @Order(1)
  public void laneCellsEqualTheWholeCensusSubset(LaneUnderTest lane) {
    lane.requireRunnable();
    String engine = lane.coverageEngineName;
    Set<String> rows = new LinkedHashSet<>(Arrays.asList(SWEPT_ROWS));
    // Always the lane's own native census (a fresh lane sweep): laneCoverageCells answers from the whole census once one
    // is loaded, on the strength of exactly this equality.
    Map<String, String> scoped = cellFacts(KernelSpecContract.scopedLaneCoverageCells(engine), engine, null);
    Map<String, String> scopedRows =
        cellFacts(KernelSpecContract.laneRowCoverageCells(engine, SWEPT_ROWS), engine, null);
    Map<String, String> whole = cellFacts(allCoverageCells(), engine, null);
    Map<String, String> wholeRows = cellFacts(allCoverageCells(), engine, rows);
    assertFalse(whole.isEmpty(), "the whole census has no " + engine + " cell");
    assertFalse(wholeRows.isEmpty(), "the whole census has no " + engine + " cell of " + rows);
    assertEquals(whole, scoped, engine + ": laneCoverageCells differs from the whole census's cells of the lane");
    assertEquals(
        wholeRows, scopedRows, engine + ": laneRowCoverageCells differs from the whole census's cells of " + rows);
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("lanes")
  @Order(2)
  public void runtimeAgreementEqualsTheWholeReportsLines(LaneUnderTest lane) {
    lane.requireRunnable();
    String engine = lane.coverageEngineName;
    String scopedReport = KernelSpecContract.runtimeAgreementReport(engine);
    List<String> scoped = engineRecordLines(scopedReport, engine, AGREEMENT_RECORDS);
    List<String> whole = engineRecordLines(wholeReport(), engine, AGREEMENT_RECORDS);
    assertFalse(whole.isEmpty(), "the whole report has no agreement line for " + engine);
    assertEquals(
        prefixLines(scopedReport, "").size(),
        scoped.size(),
        engine + ": the scoped agreement report carries a line of another kind or lane:\n" + scopedReport);
    assertEquals(whole, scoped, engine + ": runtimeAgreementReport differs from the whole report's lines");
  }

  @Test
  @Order(3)
  public void unknownNamesThrow() {
    assertThrows(IllegalStateException.class, () -> KernelSpecContract.laneCoverageCells("no_such_lane"));
    assertThrows(IllegalStateException.class, () -> KernelSpecContract.runtimeAgreementReport("no_such_lane"));
    assertThrows(IllegalStateException.class, () -> KernelSpecContract.catalogSectionReport("no_such_section"));
    LaneUnderTest lane = LaneUnderTest.OPENVINO;
    lane.requireRunnable();
    assertThrows(
        IllegalStateException.class,
        () -> KernelSpecContract.laneRowCoverageCells(lane.coverageEngineName, "no_such_row"));
  }

  @Test
  @Order(4)
  public void catalogSectionsAreTheWholeReportsSlices() {
    // Every section alone first performs what the whole report performed before it, so this costs a whole report in
    // the process that runs it: never a consumer JVM of the shared report.
    assumeTrue(SharedCatalogReport.sharedReportFile().isEmpty(), WITNESSED_BY_THE_WRITER);
    List<String> sections = renderCatalogSections();
    assertSectionsAreTheWholeReportsSlices(sections, SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL));
  }

  /** Every catalog section rendered alone, in report order; asked before the whole report, each computes its cells. */
  static List<String> renderCatalogSections() {
    List<String> sections = new ArrayList<>();
    for (String section : CATALOG_SECTIONS) sections.add(KernelSpecContract.catalogSectionReport(section));
    return sections;
  }

  /**
   * The sections ({@link #renderCatalogSections}, rendered in this process) concatenated are {@code whole}, which a
   * second render in this process reproduces byte for byte, and which ends with the device-type legalization section.
   * Package-private: the writer stage runs it on the whole report it wrote, once per batch.
   */
  static void assertSectionsAreTheWholeReportsSlices(List<String> sections, String whole) {
    assertNotNull(whole, "kernelSpecCatalogReport returned no report");
    assertEquals(
        whole,
        Nd4j.getNativeOps().kernelSpecCatalogReport(),
        "the whole report must be byte-identical across calls");
    int at = 0;
    for (int i = 0; i < CATALOG_SECTIONS.length; i++) {
      String section = sections.get(i);
      assertTrue(
          whole.startsWith(section, at),
          "section '"
              + CATALOG_SECTIONS[i]
              + "' alone is not the whole report's slice at offset "
              + at
              + "; it begins: "
              + section.substring(0, Math.min(section.length(), 400)));
      at += section.length();
    }
    assertEquals(whole.length(), at, "the sections concatenated are not the whole report");
    assertTrue(
        whole.endsWith(Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport()),
        "the whole report no longer ends with the device-type legalization section");
  }

  @Test
  @Order(5)
  public void observedCoverageEqualsTheWholeReportsObservedLines() {
    // This process's evidence against this process's own coverage render, never a shared file's (the writer's).
    assumeTrue(SharedCatalogReport.sharedReportFile().isEmpty(), WITNESSED_BY_THE_WRITER);
    assertObservedCoverageIsTheReportsObservedLines(wholeReport());
  }

  /**
   * observedCoverageReport is the COVERAGE_OBSERVED lines of the coverage section and of {@code whole}, all three
   * rendered in this process. Package-private: the writer stage runs it on the whole report it rendered.
   */
  static void assertObservedCoverageIsTheReportsObservedLines(String whole) {
    String observed = KernelSpecContract.observedCoverageReport();
    List<String> scoped = prefixLines(observed, "");
    for (String line : scoped)
      assertTrue(line.isEmpty() || line.startsWith("COVERAGE_OBSERVED "), "not a COVERAGE_OBSERVED line: " + line);
    // The coverage section rendered now (order 4: the whole report's slice), bracketed by two observed reports: the
    // evidence store is unchanged across it, so the comparison is between the same evidence.
    String coverageSection = KernelSpecContract.catalogSectionReport("coverage");
    assertEquals(
        observed,
        KernelSpecContract.observedCoverageReport(),
        "the evidence changed while the coverage section was rendered: a report entry recorded its own probing");
    assertFalse(
        coverageSection.startsWith("COVERAGE_ERROR "),
        "the coverage section failed, so it carries no COVERAGE_OBSERVED line: " + coverageSection);
    assertEquals(
        prefixLines(coverageSection, "COVERAGE_OBSERVED "),
        prefixLines(observed, "COVERAGE_OBSERVED "),
        "observedCoverageReport differs from the coverage section's COVERAGE_OBSERVED lines");
    assertEquals(
        prefixLines(whole, "COVERAGE_OBSERVED "),
        prefixLines(observed, "COVERAGE_OBSERVED "),
        "observedCoverageReport differs from the whole report's COVERAGE_OBSERVED lines");
  }

  @Test
  @Order(9)
  public void rowCoverageCensusCarriesExportIdentityAndRoutePolicy() throws IOException {
    // ADR-0202 / ADR-0167: kernelSpecRowCoverageCensusReport emits each cell's primary census identity and
    // routePolicy through the same resolveCoverageCellRoutePolicy helper as kernelSpecCatalogReport(exportPath).
    //
    // A row token names a KernelSpec ROW, never an op display name: a legacy row is registered as
    // "<family>/<op>" (KernelSpecOpTable.cpp legacyRow), so the Abs row is "transform_same/Abs" and a
    // bare "Abs" is refused as not a registered row (the refusal that keeps an alias or a misspelling
    // from silently selecting nothing, collectCoverageCells). That is why this test names a LEGACY row:
    // its cell carries the legacy census identity "legacy/TRANSFORM_SAME/0", the case where the row
    // name and the identity differ. Row spellings: CensusProbeRingIsolationTest uses the same ones.
    String rows = "add,transform_same/Abs,cast,reduce_sum";
    String censusJson = Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(rows);
    assertTrue(censusJson != null && !censusJson.isEmpty(), "kernelSpecRowCoverageCensusReport returned empty output");
    ObjectMapper mapper = new ObjectMapper();
    JsonNode censusDoc = mapper.readTree(censusJson);
    assertFalse(censusDoc.has("error"), "kernelSpecRowCoverageCensusReport returned error: " + censusJson);
    JsonNode coverage = censusDoc.path("coverage");
    assertTrue(coverage.isArray() && coverage.size() > 0, "kernelSpecRowCoverageCensusReport returned no cells");

    // The whole report's export document: batch-shared (SharedCatalogReport EXPORT), or rendered here; the row census
    // above is this JVM's own.
    Map<String, String> exportRoutePolicy = new HashMap<>();
    JsonNode exportDoc = mapper.readTree(SharedCatalogReport.catalogSectionReport(SharedCatalogReport.EXPORT));
    JsonNode exportedCells = exportDoc.path("cells");
    assertTrue(exportedCells.isArray() && exportedCells.size() > 0, "export JSON carries no cells");
    for (JsonNode cell : exportedCells) {
      String key =
          cell.path("lane").asText()
              + "\0"
              + cell.path("identity").asText()
              + "\0"
              + cell.path("dtype").asText();
      exportRoutePolicy.put(key, cell.path("routePolicy").asText());
    }

    // Keyed by the cell's ROW name (what the census reports); the value is the identity that row must carry.
    Map<String, String> expectedIdentities = new HashMap<>();
    expectedIdentities.put("add", "declarable/add");
    expectedIdentities.put("transform_same/Abs", "legacy/TRANSFORM_SAME/0");
    expectedIdentities.put("cast", "declarable/cast");
    expectedIdentities.put("reduce_sum", "declarable/reduce_sum");
    Set<String> observedRows = new LinkedHashSet<>();
    for (JsonNode cell : coverage) {
      String row = cell.path("row").asText();
      String engine = cell.path("engine").asText();
      String key = cell.path("key").asText();
      assertTrue(cell.has("identity"), "census cell missing identity: " + cell);
      assertTrue(cell.has("routePolicy"), "census cell missing routePolicy: " + cell);
      String identity = cell.path("identity").asText();
      String routePolicy = cell.path("routePolicy").asText();
      assertEquals(expectedIdentities.get(row), identity, "unexpected identity for row " + row);
      observedRows.add(row);
      String exportKey = engine + "\0" + identity + "\0" + key;
      assertTrue(
          exportRoutePolicy.containsKey(exportKey),
          "export JSON missing cell for (" + engine + ", " + identity + ", " + key + ")");
      assertEquals(
          exportRoutePolicy.get(exportKey),
          routePolicy,
          "routePolicy mismatch between row census and export JSON for (" + engine + ", " + identity + ", " + key + ")");
    }
    assertEquals(expectedIdentities.keySet(), observedRows, "row census omitted one or more requested rows");
  }

  @Test
  @Order(6)
  public void rowSweepCarriesTheWholeReportsLinesOfItsRows() {
    String sweep = Nd4j.getNativeOps().kernelSpecRowSweepReport(String.join(",", SWEPT_ROWS));
    assertNotNull(sweep, "kernelSpecRowSweepReport returned no report");
    assertFalse(sweep.startsWith("ROW_SWEEP_ERROR"), sweep);
    String whole = wholeReport();
    Set<String> lanes = registeredLanes(whole);
    Set<String> rows = new LinkedHashSet<>(Arrays.asList(SWEPT_ROWS));
    // Record, the field index of its row, the field index of its engine (-1: the record names none). A
    // COVERAGE_NATIVE_LANE line names its identity, not its row: its identities are the swept rows' COVERAGE_NATIVE
    // identities.
    Object[][] records = {
      {"COVERAGE_EXPECTED", 1, -1},
      {"COVERAGE_BASE_NOT_A_CELL", 1, -1},
      {"COVERAGE_PROFILE", 3, 1},
      {"COVERAGE_CELL_MAPPING", 2, 1},
      {"COVERAGE_NATIVE", 7, -1}
    };
    Set<String> identities = new LinkedHashSet<>();
    for (Object[] record : records) {
      String kind = (String) record[0];
      int rowField = (Integer) record[1];
      int engineField = (Integer) record[2];
      List<String> wholeLines = new ArrayList<>();
      for (String line : prefixLines(whole, kind + " ")) {
        String[] fields = line.split(" ");
        if (fields.length <= rowField || !rows.contains(fields[rowField])) continue;
        if (engineField >= 0 && !lanes.contains(fields[engineField])) continue;
        wholeLines.add(line);
        if ("COVERAGE_NATIVE".equals(kind)) identities.add(fields[1]);
      }
      List<String> sweepLines = prefixLines(sweep, kind + " ");
      Collections.sort(wholeLines);
      Collections.sort(sweepLines);
      if (!"COVERAGE_BASE_NOT_A_CELL".equals(kind))
        assertFalse(wholeLines.isEmpty(), "the whole report has no " + kind + " line of " + rows);
      assertEquals(wholeLines, sweepLines, kind + ": the row sweep differs from the whole report's lines of " + rows);
    }
    List<String> wholeLaneLines = new ArrayList<>();
    for (String line : prefixLines(whole, "COVERAGE_NATIVE_LANE ")) {
      String[] fields = line.split(" ");
      if (fields.length > 2 && identities.contains(fields[2])) wholeLaneLines.add(line);
    }
    List<String> sweepLaneLines = prefixLines(sweep, "COVERAGE_NATIVE_LANE ");
    Collections.sort(wholeLaneLines);
    Collections.sort(sweepLaneLines);
    assertFalse(wholeLaneLines.isEmpty(), "the whole report has no COVERAGE_NATIVE_LANE line of " + identities);
    assertEquals(
        wholeLaneLines,
        sweepLaneLines,
        "COVERAGE_NATIVE_LANE: the row sweep differs from the whole report's lines of " + identities);
    String[] buildPrefixes = {
      "COVERAGE_BUILD ",
      "COVERAGE_BUILD_SCALAR ",
      "COVERAGE_BUILD_SCALAR_BOUND ",
      "COVERAGE_BUILD_IARG ",
      "COVERAGE_BUILD_LITERAL_INT ",
      "COVERAGE_BUILD_INDEXMOVEMENT ",
      "COVERAGE_BUILD_ALIGNMENT ",
      "COVERAGE_BUILD_MATMUL ",
      "COVERAGE_BUILD_SAMPLE_"
    };
    for (String prefix : buildPrefixes) {
      List<String> wholeBuildLines = prefixLines(whole, prefix);
      List<String> sweepBuildLines = prefixLines(sweep, prefix);
      if ("COVERAGE_BUILD ".equals(prefix))
        assertFalse(wholeBuildLines.isEmpty(), "the whole report has no COVERAGE_BUILD lines");
      assertEquals(
          wholeBuildLines,
          sweepBuildLines,
          prefix.trim() + ": the row sweep's build-coverage lines differ from the whole report's");
    }
  }

  @Test
  @Order(7)
  public void inventoryNativeMaskLinesAreTheCoverageSectionsLines() {
    // The inventory renders the native denominator and the identity masks with the coverage section's own renderers,
    // so the lines and their order must match the section's byte for byte. The inventory is this JVM's; the section is
    // the batch-shared one, or rendered here (SharedCatalogReport COVERAGE).
    String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    assertNotNull(inventory, "kernelSpecCatalogInventoryReport returned no report");
    assertFalse(inventory.startsWith("CATALOG_INVENTORY_ERROR"), inventory);
    String section = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE);
    List<String> scopedDenominator = prefixLines(inventory, "COVERAGE_DENOMINATOR ");
    assertEquals(1, scopedDenominator.size(), "the inventory must carry exactly one COVERAGE_DENOMINATOR line");
    assertEquals(
        prefixLines(section, "COVERAGE_DENOMINATOR "),
        scopedDenominator,
        "the inventory's COVERAGE_DENOMINATOR line differs from the coverage section's");
    List<String> scoped = prefixLines(inventory, "COVERAGE_NATIVE ");
    assertFalse(scoped.isEmpty(), "the inventory carries no COVERAGE_NATIVE line");
    assertEquals(
        prefixLines(section, "COVERAGE_NATIVE "),
        scoped,
        "the inventory's COVERAGE_NATIVE lines differ from the coverage section's");
  }

  @Test
  @Order(8)
  public void inventoryCarriesTheWholeReportsLaneTableAndRowMetadataLines() {
    String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
    assertNotNull(inventory, "kernelSpecCatalogInventoryReport returned no report");
    assertFalse(inventory.startsWith("CATALOG_INVENTORY_ERROR"), inventory);
    String whole = wholeReport();
    for (String prefix :
        new String[] {
          "COVERAGE_TABLE_LANES ", "COVERAGE_LANE_KIND ", "COVERAGE_LANE_KIND_AUDIT ", "opRow ", "spec "
        }) {
      List<String> wholeLines = prefixLines(whole, prefix);
      List<String> invLines = prefixLines(inventory, prefix);
      if (!"COVERAGE_LANE_KIND_AUDIT ".equals(prefix))
        assertFalse(wholeLines.isEmpty(), "the whole report has no " + prefix.trim() + " line");
      assertEquals(wholeLines, invLines, prefix.trim() + ": inventory differs from the whole report");
    }
  }
}
