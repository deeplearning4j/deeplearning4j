/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.HashSet;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.common.tests.tags.TagNames;
import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.ops.transforms.Transforms;
import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0141 op-coverage gate. Every lane in the authoritative central
 * registeredLaneTables registry reports, for every registered
 * KernelSpec row x declared dtype bit, whether it admits the row from
 * its own KernelExpr/Tensor statements, SUPPLYs it from a native slot region,
 * or DECLINEs it -- through the central RowDispatch and registered tables,
 * never a separate per-backend op probe. CENTRAL_TYPED_ADMISSION records exact typed central
 * admission, not observed compilation or execution, and is the only admission: a SUPPLY is the lane
 * running the row's own native op as a native region, a verdict reported beside admission and never
 * counted in an admitted flag or total (ADR-0184). This test parses the
 * COVERAGE_EXPECTED / COVERAGE / COVERAGE_LANES / COVERAGE_BACKEND_ONLY section
 * formatKernelLaneCoverageReport() appends to the end of the existing native
 * kernelSpecCatalogReport() text.
 *
 * The COVERAGE section is deliberately excluded from
 * kernelSpecCatalogIssueCount() (NativeOps_dsp_shared.cpp): it is a
 * per-lane worklist, not a catalog consistency issue, so
 * KernelSpecCatalogConsistencyTest's 5 existing tests are unaffected by it.
 *
 * Every non-CENTRAL_TYPED_ADMISSION COVERAGE row (SUPPLY or DECLINE) carries a short, deterministic
 * cause code (classifyLaneCoverageCause / combineLaneDtypeVerdict in
 * KernelLaneCoverage.cpp), e.g. TOKEN_MISSING:<ExprOp>, TOKEN_DTYPE:<ExprOp>,
 * TEMPLATE:<category>:<feature>, ROW_DTYPE_MASK, PROVEN_INEXACT:<dtype>,
 * NATIVE_SLOT:<op>, NO_ROW -- derived from the lane's own admission text/
 * verdict, never a second independently-maintained classification.
 *
 * Three integration checks (plus synthetic report-parser regressions):
 *   1. everyRegisteredLaneReportsTheCompleteRegistryMatrix -- every registered
 *      lane must report every row x dtype declared by the central registry,
 *      exactly once. The expected manifest is independent of the lane callback,
 *      so silently omitting a family, dtype, or entire lane cannot pass.
 *   2. everyRegisteredLaneReportsOnlyVerifiedAdmission -- no unverified successes. On failure the
 *      assertion message prints two views built from the DECLINE rows' cause
 *      codes so the next round can target one fix per cause:
 *        (a) lane -> cause -> rows/dtypes
 *        (b) cause -> lanes, ranked by the number of distinct rows that cause
 *            affects (fixing the top-ranked cause closes the most rows at
 *            once, across every lane that shares it).
 *      This also implicitly catches cross-GPU-family parity: a row admitted
 *      by one of {triton, nvrtc, ptx} but DECLINEd on vulkan (or vice versa)
 *      shows up as a DECLINE in that lane's own coverage rows -- there is no
 *      need for a separate cross-family comparison, and a prior version of
 *      this test that compared GPU-family coverage against Vulkan coverage
 *      was vacuous in practice: no single test run loads both families'
 *      native artifacts at once (a plain nd4j-cuda-12.9 run registers
 *      triton/nvrtc/ptx with no vulkan lane at all; a plain nd4j-vulkan run
 *      registers vulkan with none of triton/nvrtc/ptx), so the comparison
 *      never had a second side to compare against and always no-opped.
 *   3. noCatalogEntryIsBackendOnly -- ADR-0141 requires every op identity a
 *      backend registers in its OWN emitter catalog outside KernelSpecOpTable
 *      (Vulkan's canonical descriptor-hash catalog and typed-legacy family/
 *      opNum catalog; OneDnnGraph's canonical descriptor-hash catalog) to
 *      resolve to a central KernelSpec row via resolveKernelSpec(). This is
 *      a real, per-artifact walk of each loaded backend's own catalog (see
 *      vulkanBackendOnlyCatalogEntries in VulkanOpLowerings.cpp and
 *      oneDnnGraphBackendOnlyCatalogEntries in OneDnnGraphEmitterCatalog.cpp),
 *      not an assertion about something no loaded artifact could ever
 *      violate: every other lane (Triton, NVRTC, PTX, OpenVino, ACL, NNAPI,
 *      MLX, StableHLO, CPU-MLIR) has no separate catalog and so never
 *      contributes a COVERAGE_BACKEND_ONLY line at all.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelLaneCoverageTest {

    /**
     * ADR-0202 Decision 6: the lane reads (laneCoverageCells) answer from the batch's shared census when the batch
     * shares one. The Triton compile scope assertActualLaneEmission applies is a state of its own, answered natively.
     */
    @BeforeAll
    static void installSharedCensus() {
        SharedCatalogReport.useSharedCoverageCensus();
        SharedCatalogReport.requireCensusInstalledExactlyWhenShared();
        SharedCatalogReport.requireFlipReadsNative("TRITON applyEnvironment", LaneUnderTest.TRITON::applyEnvironment,
                false);
    }

    // Run a production graph: nonempty admission tables cannot satisfy the
    // actual-emission regression checks below. Never force an execution mode.
    private static void assertActualLaneEmission(LaneUnderTest lane) {
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create();
             INDArray input = Nd4j.createFromArray(-1.0f, -0.5f, 0.0f, 0.5f, 1.0f)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 5);
            sd.math().exp(x).add("out", x);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> feeds = Collections.singletonMap("x", input);
            sd.output(feeds, "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, lane.name());
            if (lane != LaneUnderTest.VULKAN) {
                // The Triton lane's backend is "Triton CPU" on a CPU artifact
                // (TritonCpuGraphBackend.h) and "Triton GPU" on CUDA (TritonGraphBackend.h).
                String backend = lane == LaneUnderTest.CPU_MLIR ? "MLIR CPU JIT"
                        : Nd4j.getEnvironment().isCPU() ? "Triton CPU" : "Triton GPU";
                // MLIR CPU JIT is explicit-only: it resolves once a priority request names it
                // (selectForPlan's order), so the request precedes the availability check.
                handle.setBackendPriority(backend);
                assertTrue(handle.availableBackends().contains(backend), handle.availableBackends().toString());
                for (int i = 0; i < handle.numSegments(); ++i) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, backend);
                    handle.invalidateSegmentCache(i);
                }
            }
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, "out").get("out"), lane.name());
            // The expected is the native kernel (simdOps::Exp = sd_exp = libm expf, the leaf every compiled lane
            // maps EXP to), computed with platform helpers off: with helpers on, the eager legacy Exp is oneDNN's
            // eltwise_exp polynomial, 1 ulp from expf at x = -1, -0.5, 0.5 and 1.
            try (INDArray expected = NativeKernelReference.compute(() -> {
                     try (INDArray exponential = Transforms.exp(input, true)) {
                         return exponential.add(input);
                     }
                 })) {
                KernelCatalogComparison.assertBitExact(lane + " production output mismatch", expected, actual);
            }
            if (lane != LaneUnderTest.VULKAN)
                for (int i = 0; i < handle.numSegments(); ++i)
                    assertTrue(handle.segmentCompiledBackend(i).contains(lane.tag), handle.segmentCompilationAudit(i));
            String report = KernelSpecContract.observedCoverageReport();
            boolean generated = false;
            for (String line : report.split("\n")) {
                if (!line.startsWith("COVERAGE_OBSERVED " + lane.coverageEngineName + " ")) continue;
                String[] fields = line.split(" ");
                if (fields.length >= 9 && "F32".equals(fields[3])
                        && ("1".equals(fields[5]) || "1".equals(fields[6]))) generated = true;
            }
            assertTrue(generated, "actual F32 emission must be witnessed separately from admission: " + report);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }

    private static final Pattern COVERAGE_ROW = Pattern.compile(
            "^COVERAGE (\\S+) (\\S+) (\\S+) (CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(?: (\\S+)(?: (.*))?)?$",
            Pattern.MULTILINE);
    private static final Pattern COVERAGE_LANES = Pattern.compile("^COVERAGE_LANES (\\S*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_TABLE_LANES =
            Pattern.compile("^COVERAGE_TABLE_LANES (\\S*)$", Pattern.MULTILINE);

    private static String inventoryReport() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertNotNull(report, "kernelSpecCatalogInventoryReport() returned null");
        assertFalse(report.isEmpty(), "kernelSpecCatalogInventoryReport() returned empty text");
        assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"), report);
        return report;
    }

    private static List<String> tableLanes(String inventory) {
        Matcher m = COVERAGE_TABLE_LANES.matcher(inventory);
        assertTrue(m.find(), "no COVERAGE_TABLE_LANES line in kernelSpecCatalogInventoryReport():\n" + inventory);
        String list = m.group(1).trim();
        assertFalse(list.isEmpty(), "COVERAGE_TABLE_LANES named no registered lane:\n" + inventory);
        return Arrays.asList(list.split(","));
    }

    private static boolean requireLaneOrAssertAbsent(String inventory, String lane) {
        List<String> lanes = tableLanes(inventory);
        Map<String, String> kinds = laneKinds(inventory);
        assertFalse(kinds.isEmpty(), "kernelSpecCatalogInventoryReport() emitted no COVERAGE_LANE_KIND lines");
        if (!lanes.contains(lane)) {
            assertFalse(kinds.containsKey(lane),
                    lane + " is absent from COVERAGE_TABLE_LANES " + lanes + " yet listed in COVERAGE_LANE_KIND " + kinds);
            return false;
        }
        assertTrue(kinds.containsKey(lane),
                lane + " is in COVERAGE_TABLE_LANES " + lanes + " yet missing from COVERAGE_LANE_KIND " + kinds);
        return true;
    }

    // The catalog's coverage section: batch-shared when run_test_batch.sh writes the shared report (SharedCatalogReport,
    // ADR-0202 Decision 6), rendered in this JVM otherwise. Never this JVM's runtime evidence: that is
    // observedCoverageReport, read locally.
    private static String coverageSectionReport() {
        String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE);
        assertFalse(report.contains("COVERAGE_ERROR"), report);
        return report;
    }

    private static String rowSweepReport(Collection<String> rows) {
        assertFalse(rows.isEmpty(), "rowSweepReport requires at least one row");
        String joined = String.join(",", rows);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(joined);
        assertNotNull(report, "kernelSpecRowSweepReport(" + joined + ") returned null");
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "rows " + joined + ": " + report);
        return report;
    }

    private static String deviceTypeLegalizationReport() {
        String report = Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
        assertNotNull(report, "kernelSpecDeviceTypeLegalizationReport() returned null");
        assertFalse(report.startsWith("DEVICE_TYPE_LEGALIZATION_ERROR"), report);
        return report;
    }

    /** Every FUSED_ATTENTION-category row from the catalog inventory. Proven in RowDispatchSelect.cpp:3798,:3104
     *  and AttentionStageHooks.cpp:1075,:1108 to be the sole category that can plan the device-block attention fold. */
    private static List<String> fusedAttentionRows(String inventory) {
        Map<String, String> categories = parseRowCategories(inventory);
        List<String> rows = new ArrayList<>();
        for (Map.Entry<String, String> entry : categories.entrySet()) {
            if ("FUSED_ATTENTION".equals(entry.getValue())) rows.add(entry.getKey());
        }
        assertFalse(rows.isEmpty(), "catalog inventory lists no FUSED_ATTENTION rows");
        return rows;
    }
    private static final Pattern COVERAGE_EXPECTED = Pattern.compile(
            "^COVERAGE_EXPECTED (\\S+) (\\S+)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_LINE = Pattern.compile("^COVERAGE(?:[ \\t].*)?$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_EXPECTED_LINE = Pattern.compile(
            "^COVERAGE_EXPECTED(?:[ \\t].*)?$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_LANES_LINE = Pattern.compile(
            "^COVERAGE_LANES(?:[ \\t].*)?$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BACKEND_ONLY = Pattern.compile(
            "^COVERAGE_BACKEND_ONLY (\\S+) (.*)$", Pattern.MULTILINE);
    private static final Pattern CHECKABLE_LANE = Pattern.compile(
            "^COVERAGE_CHECKABLE_LANE (\\S+) (\\S+) profiles=(\\d+)$", Pattern.MULTILINE);
    private static final Pattern CHECKABLE_CELL = Pattern.compile(
            "^COVERAGE_CHECKABLE_CELL (\\S+) (\\S+) (\\S+) (CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(?: (\\S+)(?: (.*))?)?$",
            Pattern.MULTILINE);
    private static final Pattern CHECKABLE_CELL_LINE = Pattern.compile(
            "^COVERAGE_CHECKABLE_CELL(?:[ \\t].*)?$", Pattern.MULTILINE);
    private static final Pattern ROW_LINE = Pattern.compile(
            "^COVERAGE_ROW (\\S+) (\\S+) (\\S+) compiled=(\\d+) nativeRegion=(\\d+) dtypes=(\\d+) mapped=(\\d+) unknown=(\\d+)$",
            Pattern.MULTILINE);

    private static final class CoverageRow {
        final String lane;
        final String row;
        final String dtype;
        final String verdict;
        final String cause;
        final String reason;

        CoverageRow(String lane, String row, String dtype, String verdict, String cause, String reason) {
            this.lane = lane;
            this.row = row;
            this.dtype = dtype;
            this.verdict = verdict;
            this.cause = cause;
            this.reason = reason;
        }
    }

    private static List<CoverageRow> parseRows(String report) {
        List<CoverageRow> rows = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            rows.add(new CoverageRow(m.group(1), m.group(2), m.group(3), m.group(4),
                    m.group(5) == null ? "" : m.group(5),
                    m.group(6) == null ? "" : m.group(6)));
        }
        return rows;
    }

    private static List<String> parseLanes(String report) {
        Matcher m = COVERAGE_LANES.matcher(report);
        assertTrue(m.find(), "no COVERAGE_LANES line found in kernelSpecCatalogReport():\n" + report);
        String list = m.group(1);
        if (list.isEmpty()) return new ArrayList<>();
        return Arrays.asList(list.split(","));
    }

    private static List<String> parseBackendOnly(String report) {
        List<String> entries = new ArrayList<>();
        Matcher m = COVERAGE_BACKEND_ONLY.matcher(report);
        while (m.find()) {
            entries.add(m.group(1) + " " + m.group(2));
        }
        return entries;
    }

    /** "SCOPE_EXCLUDED:<KernelCategory>": the lane admits the cell but its default compile scope does not run it. */
    private static boolean isScopeExcludedCause(String cause) {
        return cause.length() > "SCOPE_EXCLUDED:".length() && cause.startsWith("SCOPE_EXCLUDED:");
    }

    /** A cell the lane serves: through its own typed translation (CENTRAL_TYPED_ADMISSION, the only
     *  admission) or as the slot's native op running as a native region (SUPPLY, reported and never admitted). */
    private static boolean servesCell(String verdict) {
        return "CENTRAL_TYPED_ADMISSION".equals(verdict) || "SUPPLY".equals(verdict);
    }

    /**
     * The cause/reason a cell of each verdict must carry, the same for a registered lane's COVERAGE cell and a
     * checkable lane's COVERAGE_CHECKABLE_CELL (both are written by one producer, appendCoverageCellRecord).
     * The one annotation an admitted cell may carry is the lane's compile-scope marker (Triton's default
     * scope, TritonCompileScope.h): "SCOPE_EXCLUDED:<KernelCategory>". It is not rejection metadata -- the
     * cell is admitted and executable -- but it must name a category and never carry a reason.
     */
    private static void cellMetadataProblems(CoverageRow row, String qualified, List<String> problems) {
        if ("CENTRAL_TYPED_ADMISSION".equals(row.verdict)
                && ((!row.cause.isEmpty() && !isScopeExcludedCause(row.cause)) || !row.reason.isEmpty()))
            problems.add("CENTRAL_TYPED_ADMISSION carries rejection metadata: " + qualified);
        // A SUPPLY is reported by the native op it runs (NATIVE_SLOT:<op>), not as an admission.
        if ("SUPPLY".equals(row.verdict)
                && (!row.cause.startsWith("NATIVE_SLOT:") || row.cause.length() == "NATIVE_SLOT:".length()))
            problems.add("SUPPLY has no realized native supplier cause: " + qualified);
        if ("DECLINE".equals(row.verdict)
                && (row.cause.isEmpty() || "UNSPECIFIED".equals(row.cause) || row.reason.trim().isEmpty()))
            problems.add("DECLINE has no deterministic cause/reason: " + qualified);
        if ("NATIVE_DEFERRED".equals(row.verdict)
                && (!row.cause.equals("NATIVE_DEFERRED:" + row.row) || row.reason.trim().isEmpty()))
            problems.add("NATIVE_DEFERRED does not name its native callback and reason: " + qualified);
        if ("DEVICE_BUILD_UNVERIFIED".equals(row.verdict)
                && (!row.cause.equals("DEVICE_BUILD_UNVERIFIED:" + row.row) || row.reason.trim().isEmpty()))
            problems.add("DEVICE_BUILD_UNVERIFIED has no row-specific cause/reason: " + qualified);
    }

    private static List<String> coverageMatrixProblems(String report) {
        List<String> problems = new ArrayList<>();
        Set<String> expected = new TreeSet<>();
        Matcher manifest = COVERAGE_EXPECTED.matcher(report);
        while (manifest.find()) {
            String cell = manifest.group(1) + " " + manifest.group(2);
            if (!expected.add(cell)) problems.add("duplicate expected cell: " + cell);
        }
        if (expected.isEmpty()) problems.add("no COVERAGE_EXPECTED registry manifest");
        Matcher manifestLines = COVERAGE_EXPECTED_LINE.matcher(report);
        while (manifestLines.find()) {
            if (!COVERAGE_EXPECTED.matcher(manifestLines.group()).matches())
                problems.add("malformed expected cell: " + manifestLines.group());
        }

        Map<String, Set<String>> actual = new TreeMap<>();
        int laneManifestCount = 0;
        Matcher laneManifests = COVERAGE_LANES_LINE.matcher(report);
        while (laneManifests.find()) {
            laneManifestCount++;
            if (!COVERAGE_LANES.matcher(laneManifests.group()).matches())
                problems.add("malformed lane manifest: " + laneManifests.group());
        }
        if (laneManifestCount != 1) problems.add("expected one COVERAGE_LANES line, found " + laneManifestCount);
        Matcher validLanes = COVERAGE_LANES.matcher(report);
        if (validLanes.find() && !validLanes.group(1).isEmpty()) {
            for (String lane : validLanes.group(1).split(",", -1)) {
                if (lane.isEmpty()) {
                    problems.add("empty lane name");
                } else if (actual.put(lane, new TreeSet<>()) != null) {
                    problems.add("duplicate lane: " + lane);
                }
            }
        }
        if (actual.isEmpty()) problems.add("no registered coverage lane");

        Matcher lines = COVERAGE_LINE.matcher(report);
        while (lines.find()) {
            if (!COVERAGE_ROW.matcher(lines.group()).matches()) {
                problems.add("malformed coverage cell: " + lines.group());
            }
        }
        for (CoverageRow row : parseRows(report)) {
            String cell = row.row + " " + row.dtype;
            cellMetadataProblems(row, row.lane + " " + cell, problems);
            Set<String> laneCells = actual.get(row.lane);
            if (laneCells == null) {
                problems.add("unregistered lane: " + row.lane);
                continue;
            }
            if (!expected.contains(cell)) problems.add("unexpected cell: " + row.lane + " " + cell);
            if (!laneCells.add(cell)) problems.add("duplicate cell: " + row.lane + " " + cell);
        }
        for (Map.Entry<String, Set<String>> lane : actual.entrySet()) {
            Set<String> missing = new TreeSet<>(expected);
            missing.removeAll(lane.getValue());
            if (!missing.isEmpty()) problems.add("missing cells for " + lane.getKey() + ": " + missing);
        }
        return problems;
    }

    @Test
    public void everyRegisteredLaneReportsTheCompleteRegistryMatrix() {
        String report = coverageSectionReport();
        List<String> problems = coverageMatrixProblems(report);
        assertTrue(problems.isEmpty(),
                "ADR-0141 coverage omitted or misreported registry cells:\n" + String.join("\n", problems));
    }

    /**
     * The SDK-free lane projections (ACL, NNAPI; KernelLaneCoverage.cpp's appendCheckableLaneRowCoverage)
     * write one COVERAGE_CHECKABLE_CELL line per swept dtype cell, spelled and gated as a registered lane's
     * COVERAGE cell, and the lane's COVERAGE_ROW lines are exactly the tallies of those cells: dtypes= the
     * cell lines, compiled= the CENTRAL_TYPED_ADMISSION cells alone, nativeRegion= the SUPPLY cells (the native
     * op running as a native region is never admission, so no cell is in both). A cell of a
     * lane with no COVERAGE_CHECKABLE_LANE line, a duplicate cell, cells with no row line and an announced
     * lane with no cell line are problems too.
     */
    private static List<String> checkableLaneProblems(String report) {
        List<String> problems = new ArrayList<>();
        Set<String> lanes = new TreeSet<>();
        Matcher announced = CHECKABLE_LANE.matcher(report);
        while (announced.find()) lanes.add(announced.group(1));
        Matcher lines = CHECKABLE_CELL_LINE.matcher(report);
        while (lines.find()) {
            if (!CHECKABLE_CELL.matcher(lines.group()).matches()) problems.add("malformed checkable cell: " + lines.group());
        }
        Map<String, int[]> tallies = new TreeMap<>();
        Set<String> cells = new HashSet<>();
        Set<String> lanesWithCells = new TreeSet<>();
        Matcher m = CHECKABLE_CELL.matcher(report);
        while (m.find()) {
            CoverageRow row = new CoverageRow(m.group(1), m.group(2), m.group(3), m.group(4),
                    m.group(5) == null ? "" : m.group(5), m.group(6) == null ? "" : m.group(6));
            String qualified = row.lane + " " + row.row + " " + row.dtype;
            if (!lanes.contains(row.lane)) problems.add("checkable cell of an unannounced lane: " + qualified);
            if (!cells.add(qualified)) problems.add("duplicate checkable cell: " + qualified);
            cellMetadataProblems(row, qualified, problems);
            lanesWithCells.add(row.lane);
            int[] tally = tallies.computeIfAbsent(row.lane + " " + row.row, key -> new int[3]);
            tally[0]++;
            if ("CENTRAL_TYPED_ADMISSION".equals(row.verdict)) tally[1]++;
            if ("SUPPLY".equals(row.verdict)) tally[2]++;
        }
        Set<String> rowLines = new TreeSet<>();
        Matcher rows = ROW_LINE.matcher(report);
        while (rows.find()) {
            if (!lanes.contains(rows.group(1))) continue;
            String key = rows.group(1) + " " + rows.group(2);
            rowLines.add(key);
            int[] tally = tallies.getOrDefault(key, new int[3]);
            int compiled = Integer.parseInt(rows.group(4));
            int nativeRegion = Integer.parseInt(rows.group(5));
            int dtypes = Integer.parseInt(rows.group(6));
            if (tally[0] != dtypes || tally[1] != compiled || tally[2] != nativeRegion)
                problems.add("COVERAGE_ROW " + key + " compiled=" + compiled + " nativeRegion=" + nativeRegion
                        + " dtypes=" + dtypes + " is not the tally of its checkable cells (cells=" + tally[0]
                        + " admitted=" + tally[1] + " supplied=" + tally[2] + ")");
            // mapped= / unknown= count dtype cells too: an admitted cell is always mapped, a supplied one never.
            int mapped = Integer.parseInt(rows.group(7));
            int unknown = Integer.parseInt(rows.group(8));
            if (mapped + unknown > dtypes || mapped < compiled || mapped + nativeRegion > dtypes)
                problems.add("COVERAGE_ROW " + key + " mapped=" + mapped + " unknown=" + unknown
                        + " is inconsistent with compiled=" + compiled + " nativeRegion=" + nativeRegion
                        + " dtypes=" + dtypes);
        }
        for (String key : tallies.keySet()) {
            if (!rowLines.contains(key)) problems.add("checkable cells with no COVERAGE_ROW line: " + key);
        }
        for (String lane : lanes) {
            if (!lanesWithCells.contains(lane)) problems.add("checkable lane with no cell line: " + lane);
        }
        return problems;
    }

    @Test
    public void checkableLaneProblemsNamesEveryInconsistency() {
        String head = "COVERAGE_CHECKABLE_LANE acl DELEGATION profiles=2\n";
        String consistent = head
                + "COVERAGE_CHECKABLE_CELL acl matmul F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_CHECKABLE_CELL acl matmul F16 SUPPLY NATIVE_SLOT:matmul\n"
                + "COVERAGE_CHECKABLE_CELL acl matmul F64 DECLINE TYPE:DOUBLE no f64 contraction\n"
                + "COVERAGE_ROW acl matmul IMPLEMENTED compiled=1 nativeRegion=1 dtypes=3 mapped=2 unknown=0\n";
        assertEquals(Collections.emptyList(), checkableLaneProblems(consistent));
        assertTrue(checkableLaneProblems(consistent.replace("mapped=2", "mapped=0")).contains(
                "COVERAGE_ROW acl matmul mapped=0 unknown=0 is inconsistent with compiled=1 nativeRegion=1 dtypes=3"));
        assertTrue(checkableLaneProblems(consistent.replace("dtypes=3", "dtypes=4")).contains(
                "COVERAGE_ROW acl matmul compiled=1 nativeRegion=1 dtypes=4 is not the tally of its checkable cells "
                        + "(cells=3 admitted=1 supplied=1)"));
        // A SUPPLY cell is the native op running as a native region, never admission: a row line that counts
        // it in compiled= is not the tally of its cells.
        assertTrue(checkableLaneProblems(consistent.replace("compiled=1 nativeRegion=1", "compiled=2 nativeRegion=0"))
                .contains("COVERAGE_ROW acl matmul compiled=2 nativeRegion=0 dtypes=3 is not the tally of its "
                        + "checkable cells (cells=3 admitted=1 supplied=1)"));
        assertTrue(checkableLaneProblems(consistent.replace("TYPE:DOUBLE", "UNSPECIFIED"))
                .contains("DECLINE has no deterministic cause/reason: acl matmul F64"));
        assertTrue(checkableLaneProblems(consistent + "COVERAGE_CHECKABLE_CELL acl matmul F32 CENTRAL_TYPED_ADMISSION\n")
                .contains("duplicate checkable cell: acl matmul F32"));
        assertTrue(checkableLaneProblems(consistent + "COVERAGE_CHECKABLE_CELL nnapi add F32 CENTRAL_TYPED_ADMISSION\n")
                .contains("checkable cell of an unannounced lane: nnapi add F32"));
        assertTrue(checkableLaneProblems(consistent + "COVERAGE_CHECKABLE_CELL acl add F32 CENTRAL_TYPED_ADMISSION\n")
                .contains("checkable cells with no COVERAGE_ROW line: acl add"));
        assertTrue(checkableLaneProblems(head).contains("checkable lane with no cell line: acl"));
        assertTrue(checkableLaneProblems(consistent + "COVERAGE_CHECKABLE_CELL acl matmul\n")
                .contains("malformed checkable cell: COVERAGE_CHECKABLE_CELL acl matmul"));
    }

    @Test
    public void checkableLaneCellsCarryTheirCausesAndAreTheirRowLinesTallies() {
        String report = coverageSectionReport();
        List<String> problems = checkableLaneProblems(report);
        Matcher errors = Pattern.compile("^COVERAGE_CHECKABLE_LANE_ERROR .*$", Pattern.MULTILINE).matcher(report);
        while (errors.find()) problems.add(errors.group());
        assertTrue(problems.isEmpty(), problems.size() + " checkable-lane coverage problem(s):\n"
                + String.join("\n", problems.subList(0, Math.min(problems.size(), 200))));
    }

    private static List<String> coverageAuthorityProblems(String report) {
        List<String> problems = new ArrayList<>();
        Pattern tables = Pattern.compile("^COVERAGE_TABLE_LANES (\\S*)$", Pattern.MULTILINE);
        Matcher declarations = Pattern.compile("^COVERAGE_TABLE_LANES(?:[ \\t].*)?$", Pattern.MULTILINE)
                .matcher(report);
        int count = 0;
        while (declarations.find()) {
            count++;
            if (!tables.matcher(declarations.group()).matches()) problems.add("malformed central table manifest");
        }
        if (count != 1) problems.add("expected one central table manifest, found " + count);
        Matcher central = tables.matcher(report);
        Matcher reported = COVERAGE_LANES.matcher(report);
        if (central.find()) {
            List<String> lanes = Arrays.asList(central.group(1).split(",", -1));
            if (lanes.contains("") || new HashSet<>(lanes).size() != lanes.size())
                problems.add("empty or duplicate central table lane");
            if (!reported.find() || !central.group(1).equals(reported.group(1)))
                problems.add("coverage lanes do not match authoritative central tables");
        }
        return problems;
    }

    @Test
    public void everyRegisteredLaneReportsAuthoritativeCentralTables() {
        String report = coverageSectionReport();
        assertTrue(coverageAuthorityProblems(report).isEmpty(), report);
        assertTrue(report.contains("COVERAGE_EVIDENCE CENTRAL_TYPED_ADMISSION NOT_BUILT NOT_EXECUTED\n"), report);
    }

    @Test
    public void centralTableRegistrationCannotDisappearWithAnEmptyLegacyRegistry() {
        String report = "COVERAGE_TABLE_LANES first,second\nCOVERAGE_LANES \n";
        assertTrue(coverageAuthorityProblems(report)
                .contains("coverage lanes do not match authoritative central tables"));
        assertTrue(coverageAuthorityProblems("COVERAGE_TABLE_LANES first,second\n"
                + "COVERAGE_LANES first,second\n").isEmpty());
        assertTrue(coverageAuthorityProblems("COVERAGE_TABLE_LANES first,second\nCOVERAGE_LANES first\n")
                .contains("coverage lanes do not match authoritative central tables"));
        assertTrue(coverageAuthorityProblems("COVERAGE_TABLE_LANES first,first\nCOVERAGE_LANES first,first\n")
                .contains("empty or duplicate central table lane"));
        assertTrue(coverageAuthorityProblems("COVERAGE_LANES first\n")
                .contains("expected one central table manifest, found 0"));
    }

    private static List<String> coverageSummaryProblems(String report) {
        List<String> problems = new ArrayList<>();
        Matcher denominator = Pattern.compile("^COVERAGE_DENOMINATOR ([0-9]+) ([0-9]+) ([0-9]+)$",
                Pattern.MULTILINE).matcher(report);
        if (!denominator.find()) {
            problems.add("missing native denominator");
            return problems;
        }
        long total = Long.parseLong(denominator.group(3));
        if (Long.parseLong(denominator.group(1)) + Long.parseLong(denominator.group(2)) != total)
            problems.add("native denominator does not sum");
        Map<String, Set<String>> emitted = new TreeMap<>();
        for (String lane : parseLanes(report)) emitted.put(lane, new TreeSet<>());
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_NATIVE_OBSERVED ")) continue;
            String[] fields = line.split(" ");
            if (fields.length != 8 || !emitted.containsKey(fields[1])) {
                problems.add("malformed or unregistered observed native cell: " + line);
                continue;
            }
            if ("1".equals(fields[4])) emitted.get(fields[1]).add(fields[2]);
        }
        Set<String> seen = new TreeSet<>();
        Pattern summary = Pattern.compile("^COVERAGE_SUMMARY (\\S+) ([0-9]+) ([0-9]+)$");
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_SUMMARY")) continue;
            Matcher m = summary.matcher(line);
            if (!m.matches()) {
                problems.add("malformed summary: " + line);
                continue;
            }
            String lane = m.group(1);
            if (!seen.add(lane)) problems.add("duplicate summary: " + lane);
            if (!emitted.containsKey(lane)) {
                problems.add("unregistered summary: " + lane);
                continue;
            }
            if (Long.parseLong(m.group(2)) != total) problems.add("summary lost native identities: " + lane);
            if (Long.parseLong(m.group(3)) != emitted.get(lane).size())
                problems.add("summary does not count distinct observed emitted identities: " + lane);
        }
        for (String lane : emitted.keySet()) if (!seen.contains(lane)) problems.add("missing summary: " + lane);
        return problems;
    }

    @Test
    public void nativeSummaryCountsCentralProgramsNotDtypesOrNativeSupply() {
        String report = "COVERAGE_LANES first\nCOVERAGE_DENOMINATOR 1 1 2\n"
                + "COVERAGE_NATIVE_OBSERVED first declarable/add F32 1 0 0 0\n"
                + "COVERAGE_NATIVE_OBSERVED first declarable/add F64 1 0 0 0\n"
                + "COVERAGE_NATIVE_OBSERVED first legacy/SCALAR/0 F32 0 0 0 0\n"
                + "COVERAGE_SUMMARY first 2 1\n";
        assertTrue(coverageSummaryProblems(report).isEmpty());
        assertTrue(coverageSummaryProblems(report.replace("SUMMARY first 2 1", "SUMMARY first 2 2"))
                .contains("summary does not count distinct observed emitted identities: first"));
        assertTrue(coverageSummaryProblems(report.replace("SUMMARY first 2 1", "SUMMARY first 1 1"))
                .contains("summary lost native identities: first"));
        assertTrue(coverageSummaryProblems(report
                .replace("legacy/SCALAR/0 F32 0 0 0 0", "legacy/SCALAR/0 F32 1 0 0 0")
                .replace("SUMMARY first 2 1", "SUMMARY first 2 2")).isEmpty(),
                "a distinct legacy native entry point must not coalesce into the declarable identity");
        assertTrue(coverageSummaryProblems(report + "COVERAGE_SUMMARY first 2 1\n")
                .contains("duplicate summary: first"));
        assertTrue(coverageSummaryProblems(report.replace("COVERAGE_SUMMARY first 2 1\n", ""))
                .contains("missing summary: first"));
    }

    @Test
    public void nativeSummaryMatchesEveryAuthoritativeLane() {
        String report = coverageSectionReport();
        assertTrue(coverageAuthorityProblems(report).isEmpty(), report);
        assertTrue(coverageSummaryProblems(report).isEmpty(), report);
        System.out.println("backend | total native ops | observed generated KernelSpec native identities (not compiler/execution success)");
        for (String line : report.split("\n")) {
            if (line.startsWith("COVERAGE_SUMMARY "))
                System.out.println(line.substring("COVERAGE_SUMMARY ".length()).replace(" ", " | "));
        }
    }

    @Test
    public void matrixValidationKeepsUnverifiedSamplesDistinctFromImplementationDeclines() {
        String report = "COVERAGE_EXPECTED sample F32\nCOVERAGE_LANES first\n"
                + "COVERAGE first sample F32 DEVICE_BUILD_UNVERIFIED DEVICE_BUILD_UNVERIFIED:sample"
                + " PROBE_INVALID:SAMPLE native shape rejects the fixture\n";
        assertTrue(coverageMatrixProblems(report).isEmpty());
        assertEquals("DEVICE_BUILD_UNVERIFIED", parseRows(report).get(0).verdict);
        assertTrue(coverageMatrixProblems(report.replace("DEVICE_BUILD_UNVERIFIED:sample", "UNSPECIFIED"))
                .contains("DEVICE_BUILD_UNVERIFIED has no row-specific cause/reason: first sample F32"));
    }

    @Test
    public void matrixValidationAcceptsCompleteEmitSupplyAndDeclineCells() {
        String report = "COVERAGE_EXPECTED add F32\nCOVERAGE_EXPECTED add F64\n"
                + "COVERAGE_EXPECTED random F32\nCOVERAGE_LANES first,second\n"
                + "COVERAGE first add F32 CENTRAL_TYPED_ADMISSION\nCOVERAGE first add F64 SUPPLY NATIVE_SLOT:add\n"
                + "COVERAGE first random F32 DECLINE TEMPLATE:RNG missing template\n"
                + "COVERAGE second add F32 CENTRAL_TYPED_ADMISSION\nCOVERAGE second add F64 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE second random F32 CENTRAL_TYPED_ADMISSION\n";
        assertTrue(coverageMatrixProblems(report).isEmpty());
    }

    @Test
    public void matrixValidationAcceptsAScopeExcludedAdmissionButNotOtherAdmissionMetadata() {
        String manifest = "COVERAGE_EXPECTED sum F32\nCOVERAGE_LANES first\n";
        // Admitted + executable, annotated with the lane's compile-scope marker: not a problem, and the
        // verdict stays CENTRAL_TYPED_ADMISSION (never a DECLINE).
        String scoped = manifest + "COVERAGE first sum F32 CENTRAL_TYPED_ADMISSION SCOPE_EXCLUDED:REDUCTION\n";
        assertTrue(coverageMatrixProblems(scoped).isEmpty(), coverageMatrixProblems(scoped).toString());
        CoverageRow row = parseRows(scoped).get(0);
        assertEquals("CENTRAL_TYPED_ADMISSION", row.verdict);
        assertEquals("SCOPE_EXCLUDED:REDUCTION", row.cause);
        // Any other cause, a bare marker without a category, or a reason is still rejection metadata.
        assertTrue(coverageMatrixProblems(manifest + "COVERAGE first sum F32 CENTRAL_TYPED_ADMISSION TEMPLATE:RNG\n")
                .contains("CENTRAL_TYPED_ADMISSION carries rejection metadata: first sum F32"));
        assertTrue(coverageMatrixProblems(manifest + "COVERAGE first sum F32 CENTRAL_TYPED_ADMISSION SCOPE_EXCLUDED:\n")
                .contains("CENTRAL_TYPED_ADMISSION carries rejection metadata: first sum F32"));
        assertTrue(coverageMatrixProblems(
                manifest + "COVERAGE first sum F32 CENTRAL_TYPED_ADMISSION SCOPE_EXCLUDED:REDUCTION why\n")
                .contains("CENTRAL_TYPED_ADMISSION carries rejection metadata: first sum F32"));
    }

    @Test
    public void matrixValidationRejectsAnOmittedFamilyOrEntireLane() {
        String report = "COVERAGE_EXPECTED add F32\nCOVERAGE_EXPECTED random F32\n"
                + "COVERAGE_LANES first,second\nCOVERAGE first add F32 CENTRAL_TYPED_ADMISSION\n";
        List<String> problems = coverageMatrixProblems(report);
        assertTrue(problems.contains("missing cells for first: [random F32]"));
        assertTrue(problems.contains("missing cells for second: [add F32, random F32]"));
    }

    @Test
    public void matrixValidationRejectsDuplicateUnknownAndMalformedCells() {
        String report = "COVERAGE_EXPECTED add F32\nCOVERAGE_LANES first\n"
                + "COVERAGE first add F32 CENTRAL_TYPED_ADMISSION\nCOVERAGE first add F32 SUPPLY NATIVE_SLOT:add\n"
                + "COVERAGE first add F64 CENTRAL_TYPED_ADMISSION\nCOVERAGE other add F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE first add F32 UNKNOWN\n";
        List<String> problems = coverageMatrixProblems(report);
        assertTrue(problems.contains("duplicate cell: first add F32"));
        assertTrue(problems.contains("unexpected cell: first add F64"));
        assertTrue(problems.contains("unregistered lane: other"));
        assertTrue(problems.contains("malformed coverage cell: COVERAGE first add F32 UNKNOWN"));
    }

    @Test
    public void matrixValidationRejectsAMissingRegistryManifest() {
        String report = "COVERAGE_LANES first\nCOVERAGE first add F32 CENTRAL_TYPED_ADMISSION\n";
        assertTrue(coverageMatrixProblems(report).contains("no COVERAGE_EXPECTED registry manifest"));
    }

    @Test
    public void matrixValidationRequiresEveryDeclaredDtypeBit() {
        // Include every current KernelDTypeMask bit and an as-yet-unmapped
        // bit: neither the native callbacks nor this parser may hide it.
        List<String> dtypes = Arrays.asList("F32", "F16", "BF16", "F64", "I32", "I64", "I8", "BOOL",
                "I16", "U8", "U16", "U32", "U64", "F8", "F8_E5M2", "BIT_31");
        StringBuilder report = new StringBuilder("COVERAGE_LANES first\n");
        for (String dtype : dtypes) report.append("COVERAGE_EXPECTED row ").append(dtype).append('\n');
        for (String dtype : dtypes) report.append("COVERAGE first row ").append(dtype)
                .append(" DECLINE PROBE_MISSING:DTYPE_BINDING no typed binding\n");
        assertTrue(coverageMatrixProblems(report.toString()).isEmpty());
        assertTrue(parseRows(report.toString()).size() == dtypes.size());
        String omitted = report.toString().replace(
                "COVERAGE first row BIT_31 DECLINE PROBE_MISSING:DTYPE_BINDING no typed binding\n", "");
        assertTrue(coverageMatrixProblems(omitted).contains("missing cells for first: [row BIT_31]"));
    }

    @Test
    public void matrixValidationRequiresExplicitUnsupportedFamilyCells() {
        List<String> families = Arrays.asList("layout", "movement", "scan", "order", "fill", "iota", "rng",
                "attention", "rope", "convolution", "fused");
        StringBuilder manifest = new StringBuilder("COVERAGE_LANES first\nCOVERAGE_EXPECTED add F32\n");
        StringBuilder cells = new StringBuilder("COVERAGE first add F32 CENTRAL_TYPED_ADMISSION\n");
        for (String family : families) {
            manifest.append("COVERAGE_EXPECTED ").append(family).append(" F32\n");
            cells.append("COVERAGE first ").append(family)
                    .append(" F32 DECLINE PROBE_MISSING:CATEGORY no bound category probe\n");
        }
        assertTrue(coverageMatrixProblems(manifest.toString() + cells).isEmpty());
        List<String> omitted = coverageMatrixProblems(manifest + "COVERAGE first add F32 CENTRAL_TYPED_ADMISSION\n");
        assertTrue(omitted.size() == 1);
        for (String family : families) assertTrue(omitted.get(0).contains(family + " F32"));
    }

    @Test
    public void matrixValidationRejectsDuplicateManifestAndLaneDeclarations() {
        String report = "COVERAGE_EXPECTED add F32\nCOVERAGE_EXPECTED add F32\n"
                + "COVERAGE_LANES first,first,\nCOVERAGE_LANES second\nCOVERAGE first add F32 CENTRAL_TYPED_ADMISSION\n";
        List<String> problems = coverageMatrixProblems(report);
        assertTrue(problems.contains("duplicate expected cell: add F32"));
        assertTrue(problems.contains("duplicate lane: first"));
        assertTrue(problems.contains("empty lane name"));
        assertTrue(problems.contains("expected one COVERAGE_LANES line, found 2"));
    }

    @Test
    public void matrixValidationRejectsMalformedManifestAndMissingLaneDeclarations() {
        String report = "COVERAGE_EXPECTED add F32 extra\nCOVERAGE_LANES first second\n";
        List<String> problems = coverageMatrixProblems(report);
        assertTrue(problems.contains("malformed expected cell: COVERAGE_EXPECTED add F32 extra"));
        assertTrue(problems.contains("malformed lane manifest: COVERAGE_LANES first second"));
        assertTrue(problems.contains("no registered coverage lane"));
        assertTrue(coverageMatrixProblems("COVERAGE_EXPECTED add F32\n")
                .contains("expected one COVERAGE_LANES line, found 0"));
    }

    @Test
    public void matrixValidationRejectsUnprovenSupplyAndSilentDeclines() {
        String manifest = "COVERAGE_EXPECTED supplied F32\nCOVERAGE_EXPECTED declined F32\n"
                + "COVERAGE_EXPECTED emitted F32\nCOVERAGE_LANES first\n";
        String report = manifest
                + "COVERAGE first supplied F32 SUPPLY PROBE_MISSING:NATIVE_SUPPLIER\n"
                + "COVERAGE first declined F32 DECLINE TEMPLATE:RNG\n"
                + "COVERAGE first emitted F32 CENTRAL_TYPED_ADMISSION PROBE_MISSING:TYPED_BINDING\n";
        List<String> problems = coverageMatrixProblems(report);
        assertTrue(problems.contains("SUPPLY has no realized native supplier cause: first supplied F32"));
        assertTrue(problems.contains("DECLINE has no deterministic cause/reason: first declined F32"));
        assertTrue(problems.contains("CENTRAL_TYPED_ADMISSION carries rejection metadata: first emitted F32"));
        assertTrue(coverageMatrixProblems("COVERAGE_EXPECTED supplied F32\nCOVERAGE_LANES first\n"
                + "COVERAGE first supplied F32 SUPPLY\n")
                .contains("SUPPLY has no realized native supplier cause: first supplied F32"));
        assertTrue(coverageMatrixProblems("COVERAGE_EXPECTED declined F32\nCOVERAGE_LANES first\n"
                + "COVERAGE first declined F32 DECLINE UNSPECIFIED missing implementation\n")
                .contains("DECLINE has no deterministic cause/reason: first declined F32"));
    }

    @Test
    public void matrixValidationKeepsMissingSupplierAsAnExplicitDecline() {
        String report = "COVERAGE_EXPECTED supplied F64\nCOVERAGE_LANES first\n"
                + "COVERAGE first supplied F64 DECLINE PROBE_MISSING:NATIVE_SUPPLIER"
                + " no realized NativeSlotRegion for this typed contract\n";
        // A complete honest matrix is not zero-DECLINE coverage. The worklist
        // gate must still see this row, not reinterpret it as native supply.
        assertTrue(coverageMatrixProblems(report).isEmpty());
        List<CoverageRow> rows = parseRows(report);
        assertTrue(rows.size() == 1);
        assertTrue("DECLINE".equals(rows.get(0).verdict));
        assertTrue("PROBE_MISSING:NATIVE_SUPPLIER".equals(rows.get(0).cause));
        assertTrue(!rows.get(0).reason.isEmpty());
    }

    @Test
    public void matrixValidationRequiresNativeDeferredToNameItsCallback() {
        String manifest = "COVERAGE_EXPECTED rope F32\nCOVERAGE_LANES first\n";
        assertTrue(coverageMatrixProblems(manifest
                + "COVERAGE first rope F32 NATIVE_DEFERRED NATIVE_DEFERRED:rope runs as a native callback\n")
                .isEmpty());
        assertTrue(coverageMatrixProblems(manifest + "COVERAGE first rope F32 NATIVE_DEFERRED NATIVE_DEFERRED:rope\n")
                .contains("NATIVE_DEFERRED does not name its native callback and reason: first rope F32"));
        assertTrue(coverageMatrixProblems(manifest
                + "COVERAGE first rope F32 NATIVE_DEFERRED NATIVE_DEFERRED:other runs as a native callback\n")
                .contains("NATIVE_DEFERRED does not name its native callback and reason: first rope F32"));
    }

    @Test
    public void everyRegisteredLaneReportsOnlyVerifiedAdmission() {
        String report = coverageSectionReport();
        Map<String, Boolean> production = new LinkedHashMap<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_PRODUCTION ")) continue;
            String[] fields = line.split(" ", 6);
            assertTrue(fields.length >= 5, line);
            production.put(fields[1] + " " + fields[2] + " " + fields[3], "1".equals(fields[4]));
        }
        assertFalse(production.isEmpty(), "missing independently evaluated production admission: " + report);
        for (CoverageRow row : parseRows(report)) {
            // A cell the lane serves is verified by the production boundary whichever way it is served: its own
            // typed translation (CENTRAL_TYPED_ADMISSION, the only admission) or the native op running as a
            // native region (SUPPLY, reported and never admitted).
            if (servesCell(row.verdict)) {
                assertEquals(Boolean.TRUE, production.get(row.lane + " " + row.row + " " + row.dtype),
                        "unverified " + ("SUPPLY".equals(row.verdict) ? "native supply" : "admission") + " for "
                                + row.lane + "/" + row.row + "/" + row.dtype);
            }
        }
    }

    /**
     * ADR-0141 vkCoverageBoundary: coverageProductionBackend() only resolves
     * graph::GraphBackend lanes; Vulkan is not a GraphBackend, so its
     * production-boundary predicate is registered separately through
     * registerLaneProductionBoundary() (KernelLaneCoverage.h/.cpp) and calls
     * VulkanSegmentRecorder::opIsRecordable()/hasVulkanHandler() -- the same
     * predicate DSP's own Vulkan segment admission calls at runtime. Before
     * that registration existed, productionCoverageAdmits() found no
     * resolver for the vulkan lane and every Vulkan coverage cell reported
     * PROBE_MISSING:PRODUCTION_BOUNDARY, forcing PRODUCTION_DECLINE
     * regardless of the lane's real structural coverage. This test fails
     * closed on either symptom returning, scoped to the vulkan lane only.
     * On a non-Vulkan artifact the vulkan lane never registers, so both
     * checks are vacuously satisfied.
     */
    @Test
    public void vulkanProductionBoundaryIsWiredForEveryEmittedCell() {
        String inventory = inventoryReport();
        if (!requireLaneOrAssertAbsent(inventory, "vulkan")) return;
        String report = coverageSectionReport();
        List<CoverageRow> vulkanRows = new ArrayList<>();
        for (CoverageRow row : parseRows(report)) {
            if ("vulkan".equals(row.lane)) vulkanRows.add(row);
        }
        assertFalse(vulkanRows.isEmpty(), "registered vulkan lane emitted no COVERAGE rows");

        int probeMissingProductionBoundary = 0;
        for (CoverageRow row : vulkanRows) {
            if (row.cause != null && row.cause.startsWith("PROBE_MISSING:PRODUCTION_BOUNDARY")) {
                probeMissingProductionBoundary++;
            }
        }
        assertEquals(0, probeMissingProductionBoundary,
                "vulkan must resolve its own production-boundary predicate "
                        + "(registerLaneProductionBoundary + VulkanSegmentRecorder::opIsRecordable) "
                        + "for every coverage cell it inspects; PROBE_MISSING:PRODUCTION_BOUNDARY means "
                        + "productionCoverageAdmits() found no resolver for the vulkan lane: " + report);

        Map<String, Boolean> vulkanProduction = new LinkedHashMap<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_PRODUCTION ")) continue;
            String[] fields = line.split(" ", 6);
            if (fields.length < 5 || !"vulkan".equals(fields[1])) continue;
            vulkanProduction.put(fields[1] + " " + fields[2] + " " + fields[3], "1".equals(fields[4]));
        }

        for (CoverageRow row : vulkanRows) {
            if (!servesCell(row.verdict)) continue;
            assertEquals(Boolean.TRUE, vulkanProduction.get(row.lane + " " + row.row + " " + row.dtype),
                    "vulkan COVERAGE_PRODUCTION must report 1 for every cell vulkan serves (admits through its "
                            + "own typed translation, or runs as a native region): "
                            + row.lane + "/" + row.row + "/" + row.dtype);
        }
    }

    @Test
    public void noCatalogEntryIsBackendOnly() {
        String report = coverageSectionReport();
        List<String> backendOnly = parseBackendOnly(report);

        assertTrue(backendOnly.isEmpty(),
                "ADR-0141 forbids an op identity registered in a backend's own emitter catalog "
                        + "(outside the central KernelSpecOpTable -- currently Vulkan's canonical and "
                        + "typed-legacy catalogs, OneDnnGraph's canonical catalog) from having no central "
                        + "KernelSpec row: " + backendOnly);
    }

    /**
     * Every COVERAGE_LANE_KIND_AUDIT line (KernelLaneCoverage.cpp ~line 777) is a
     * hard failure: it means a registered lane's traits().kind (LaneKind.h) does
     * not match expectedEngineLaneKind()/laneKindAuditFailure() (LaneKind.cpp) for
     * that engine identity -- either UNDECLARED, an unknown engine, or a mismatch
     * against the kind the engine is actually known to be (LOWERING compiles
     * central programs into its own device IR; DELEGATION hands whole regions to
     * a vendor ABI). "metal" and "levelzero" previously had no entry in
     * expectedEngineLaneKind's table at all, so they fell through as UNDECLARED
     * while silently reusing CPU-MLIR's registered traits (including its
     * DEVICE_BLOCK-inapplicable HOST_CHUNKS fold order) -- fixed by adding explicit
     * table entries plus per-engine traits() overrides (metalLaneTraits /
     * levelZeroLaneTraits) that correct foldOrder to DEVICE_BLOCK.
     */
    private static List<String> laneKindAuditProblems(String report) {
        List<String> problems = new ArrayList<>();
        Matcher audit = Pattern.compile("^COVERAGE_LANE_KIND_AUDIT (\\S+) (.+)$", Pattern.MULTILINE).matcher(report);
        while (audit.find()) {
            problems.add(audit.group(1) + ": " + audit.group(2));
        }
        return problems;
    }

    private static Map<String, String> laneKinds(String report) {
        Map<String, String> kinds = new LinkedHashMap<>();
        Matcher m = Pattern.compile("^COVERAGE_LANE_KIND (\\S+) (\\S+)$", Pattern.MULTILINE).matcher(report);
        while (m.find()) kinds.put(m.group(1), m.group(2));
        return kinds;
    }

    @Test
    public void everyRegisteredLaneDeclaresItsExpectedLaneKind() {
        String report = inventoryReport();
        List<String> problems = laneKindAuditProblems(report);
        assertTrue(problems.isEmpty(),
                "ADR-0141 requires every lane in registeredLaneTables to declare the LaneKind "
                        + "(LOWERING vs DELEGATION) its own engine identity is known to be -- "
                        + "LaneKind.cpp's expectedEngineLaneKind/laneKindAuditFailure -- never left "
                        + "UNDECLARED or silently inherited from another lane's registered traits():\n"
                        + String.join("\n", problems));

        Map<String, String> kinds = laneKinds(report);
        assertFalse(kinds.isEmpty(), "kernelSpecCatalogInventoryReport() emitted no COVERAGE_LANE_KIND lines");
        for (String deviceLoweringEngine : Arrays.asList("metal", "levelzero")) {
            if (kinds.containsKey(deviceLoweringEngine)) {
                assertEquals("LOWERING", kinds.get(deviceLoweringEngine),
                        deviceLoweringEngine + " compiles central programs into its own device IR "
                                + "(no vendor ABI hand-off) and must declare LaneKind.LOWERING");
            }
        }
    }

    /**
     * ADR-0160: "levelzero" is registered only by a build with the Level Zero
     * chip (-Dlibnd4j.chip=levelzero / -DSD_LEVEL_ZERO=ON), and then only by its
     * own KERNEL-flavor tables (graph/levelzero/LevelZeroOpLowerings.cpp's
     * ensureLevelZeroKernelLaneMetadata, the SD_VULKAN_*_TRANSLATIONS expansion
     * Vulkan's SHADER flavor shares), so a registered "levelzero" lane admits rows.
     */
    @Test
    public void levelZeroAdmitsFromItsOwnKernelFlavorTables() {
        String inventory = inventoryReport();
        if (!requireLaneOrAssertAbsent(inventory, LEVEL_ZERO)) return;

        Collection<KernelSpecContract.CoverageCell> levelZeroRows = KernelSpecContract.laneCoverageCells(LEVEL_ZERO);
        assertFalse(levelZeroRows.isEmpty(), "registered levelzero lane returned no census cells");

        // The lane admits a row through its own tables: CENTRAL_TYPED_ADMISSION alone. A SUPPLY is the native op
        // running as a native region, which no table of the lane translated.
        List<String> admitted = new ArrayList<>();
        for (KernelSpecContract.CoverageCell r : levelZeroRows) {
            if ("CENTRAL_TYPED_ADMISSION".equals(r.getVerdict())) {
                admitted.add(r.getRow() + " " + r.getKey());
            }
        }
        assertTrue(!admitted.isEmpty(), "the registered 'levelzero' lane admits no row from its own tables "
                + "(CENTRAL_TYPED_ADMISSION; a native supply is not admission)");
    }

    // ---------------------------------------------------------------------------------------------
    // ADR-0160 Level Zero capability tiers (DeviceClassFacts.h's LevelZeroGpuClass). The census reports the lane
    // against canonical profiles the way it reports every engine (coverageDeviceProfiles), so none of the tests
    // below needs a Level Zero driver or device. Each needs the Level Zero chip build, the only one that registers
    // the lane, and says so when it skips; the last parser test runs on every chip.
    // ---------------------------------------------------------------------------------------------

    private static final String LEVEL_ZERO = "levelzero";
    /** The canonical tiers' device ids (levelZeroClassDeviceId), ascending capability. */
    private static final String XE_LP = "levelzero:xe-lp";
    private static final String XE_HPG = "levelzero:xe-hpg";
    private static final String XE_HPC = "levelzero:xe-hpc";
    private static final List<String> LEVEL_ZERO_TIERS = Arrays.asList(XE_LP, XE_HPG, XE_HPC);
    /** The flushing tier of each class (LevelZeroFloatTier::FLUSHES_SUBNORMALS): its device id with "-ftz". */
    private static final String XE_LP_FTZ = XE_LP + "-ftz";
    private static final String XE_HPG_FTZ = XE_HPG + "-ftz";
    private static final String XE_HPC_FTZ = XE_HPC + "-ftz";
    private static final List<String> LEVEL_ZERO_FLUSHING_TIERS = Arrays.asList(XE_LP_FTZ, XE_HPG_FTZ, XE_HPC_FTZ);
    /** Every canonical tier, canonicalProfiles' order: per class its flushing tier, then its native one. */
    private static final List<String> LEVEL_ZERO_ALL_TIERS =
            Arrays.asList(XE_LP_FTZ, XE_LP, XE_HPG_FTZ, XE_HPG, XE_HPC_FTZ, XE_HPC);
    /** floatConversionRejection's subnormal-leg decline (DeviceProfile.cpp). */
    private static final String CONVERSION_LEG_FLUSH = "<-> FLOAT32 conversions, so its";
    /** AttentionDeviceFold::kMinSpirvSubgroupWidth: the narrowest subgroup a SPIR-V device-block attention fold admits. */
    private static final int ATTENTION_FLOOR_SUBGROUP = 8;
    /** attentionDeviceRowRejection's own guard: a lane whose fold order is the host's never plans the device fold. */
    private static final String HOST_CHUNKS_ROUTING_GUARD = "a host-chunks lane runs the host row kernel";
    /** The lanes that fold in native CPU's association (LaneFoldOrder::HOST_CHUNKS): they plan the host row kernel. */
    private static final List<String> HOST_CHUNKS_LANES = Arrays.asList("cpu_mlir", "openvino", "mlx");

    /** "COVERAGE_PROFILE <engine> <deviceId> <row> <dtype> <VERDICT> [<cause> <reason>]" (engineLaneCoverage). */
    private static final Pattern COVERAGE_PROFILE_ROW = Pattern.compile(
            "^COVERAGE_PROFILE (\\S+) (\\S+) (\\S+) (\\S+) "
                    + "(CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)"
                    + "(?: (\\S+)(?: (.*))?)?$",
            Pattern.MULTILINE);
    /** "DEVICE_TYPE_LEGALIZATION engine=<e> device=<id> legalizes=[<names>] admits=[<types>]". */
    private static final Pattern DEVICE_TYPE_LEGALIZATION_ROW = Pattern.compile(
            "^DEVICE_TYPE_LEGALIZATION engine=(\\S+) device=(\\S+) legalizes=\\[([^\\]]*)\\] admits=\\[([^\\]]*)\\]$",
            Pattern.MULTILINE);
    /** The device-block attention floor decline (AttentionStageHooks.cpp's attentionDeviceRowRejection). */
    private static final Pattern ATTENTION_FLOOR_DECLINE = Pattern.compile(
            "does not clear the device-block attention floor "
                    + "\\(GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor: "
                    + "(\\d+) B of fold state against (-?\\d+) B of workgroup memory, (-?\\d+)-wide subgroup\\)");

    /** The fold state, workgroup memory and subgroup width one floor decline states. */
    private static final class FloorDecline {
        final String cell;
        final long required;
        final long shared;
        final int subgroup;

        FloorDecline(String cell, long required, long shared, int subgroup) {
            this.cell = cell;
            this.required = required;
            this.shared = shared;
            this.subgroup = subgroup;
        }

        /** The negation of GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor: a subgroup narrower than the
         *  fold's warp width, no workgroup memory, or fold state that does not fit it. A decline that states a fold
         *  clearing all three is not a floor decline. */
        boolean isBelowTheFloor() {
            return subgroup < ATTENTION_FLOOR_SUBGROUP || shared <= 0 || required <= 0 || required > shared;
        }

        String describe() {
            return cell + ": " + required + " B of fold state against " + shared + " B of workgroup memory, "
                    + subgroup + "-wide subgroup";
        }
    }

    /** One engine's cells per device: device id -> "row dtype" -> that device's cell (the COVERAGE_PROFILE lines). */
    private static Map<String, Map<String, CoverageRow>> parseProfileCells(String report, String engine) {
        Map<String, Map<String, CoverageRow>> byDevice = new LinkedHashMap<>();
        Matcher m = COVERAGE_PROFILE_ROW.matcher(report);
        while (m.find()) {
            if (!engine.equals(m.group(1))) continue;
            CoverageRow cell = new CoverageRow(m.group(1), m.group(3), m.group(4), m.group(5),
                    m.group(6) == null ? "" : m.group(6), m.group(7) == null ? "" : m.group(7));
            byDevice.computeIfAbsent(m.group(2), k -> new LinkedHashMap<>()).put(cell.row + " " + cell.dtype, cell);
        }
        return byDevice;
    }

    /** One engine's device id -> {legalizes, admits}, each a comma list, from its DEVICE_TYPE_LEGALIZATION rows. */
    private static Map<String, String[]> parseDeviceTypeLegalizations(String report, String engine) {
        Map<String, String[]> byDevice = new LinkedHashMap<>();
        Matcher m = DEVICE_TYPE_LEGALIZATION_ROW.matcher(report);
        while (m.find()) {
            if (engine.equals(m.group(1))) byDevice.put(m.group(2), new String[] {m.group(3), m.group(4)});
        }
        return byDevice;
    }

    private static List<FloorDecline> parseFloorDeclines(String report) {
        List<FloorDecline> declines = new ArrayList<>();
        Matcher m = COVERAGE_PROFILE_ROW.matcher(report);
        while (m.find()) {
            if (m.group(7) == null) continue;
            Matcher floor = ATTENTION_FLOOR_DECLINE.matcher(m.group(7));
            if (!floor.find()) continue;
            declines.add(new FloorDecline(m.group(1) + " " + m.group(2) + " " + m.group(3) + " " + m.group(4),
                    Long.parseLong(floor.group(1)), Long.parseLong(floor.group(2)),
                    Integer.parseInt(floor.group(3))));
        }
        return declines;
    }

    private static boolean csvContains(String csv, String item) {
        return Arrays.asList(csv.split(",")).contains(item);
    }

    private static String reportLines(String report, String prefix) {
        StringBuilder lines = new StringBuilder();
        for (String line : report.split("\n")) {
            if (line.startsWith(prefix)) lines.append(line).append('\n');
        }
        return lines.toString();
    }

    private static void assumeLevelZeroLane(String inventory) {
        List<String> lanes = tableLanes(inventory);
        assumeTrue(lanes.contains(LEVEL_ZERO), "the 'levelzero' lane is registered only by a Level Zero chip build "
                + "(-Dlibnd4j.chip=levelzero, ADR-0160); this artifact registers " + lanes);
    }

    /**
     * The lane has canonical profiles, one per Intel GPU capability tier, and the census evaluates every
     * (row, dtype) cell on each of them. Without a profile every cell would read
     * PROBE_MISSING:DEVICE_PROFILE (engineLaneCoverage), the state before the tiers existed.
     */
    @Test
    public void levelZeroCanonicalTiersAreEvaluatedOverEveryCell() {
        String inventory = inventoryReport();
        assumeLevelZeroLane(inventory);
        String report = coverageSectionReport();

        Matcher listed = Pattern.compile("^COVERAGE_LANE_PROFILES levelzero(?: (.*))?$", Pattern.MULTILINE)
                .matcher(report);
        assertTrue(listed.find(), "the registered levelzero lane lists no COVERAGE_LANE_PROFILES line:\n"
                + reportLines(report, "COVERAGE_LANE_PROFILES"));
        List<String> devices = listed.group(1) == null ? new ArrayList<String>()
                : Arrays.asList(listed.group(1).trim().split(" "));
        for (String tier : LEVEL_ZERO_ALL_TIERS) {
            assertTrue(devices.contains(tier), "canonicalProfiles(\"levelzero\") must list the " + tier
                    + " capability tier (DeviceClassFacts.h LevelZeroGpuClass x LevelZeroFloatTier); the lane's "
                    + "profiles are " + devices);
        }

        Map<String, Map<String, CoverageRow>> cells = parseProfileCells(report, LEVEL_ZERO);
        Set<String> expected = null;
        for (String tier : LEVEL_ZERO_ALL_TIERS) {
            Map<String, CoverageRow> tierCells = cells.get(tier);
            assertNotNull(tierCells, "no COVERAGE_PROFILE line evaluates a levelzero cell on " + tier);
            assertFalse(tierCells.isEmpty(), tier + " is listed but evaluates no cell");
            if (expected == null) expected = tierCells.keySet();
            assertEquals(expected, tierCells.keySet(), "every levelzero capability tier must be evaluated over the "
                    + "same (row, dtype) cells; " + tier + " differs from " + LEVEL_ZERO_ALL_TIERS.get(0));
        }

        for (CoverageRow row : parseRows(report)) {
            if (!LEVEL_ZERO.equals(row.lane)) continue;
            assertNotEquals("PROBE_MISSING:DEVICE_PROFILE", row.cause, row.row + " " + row.dtype
                    + ": the lane has canonical profiles, so no cell may report that none is defined");
        }
    }

    /**
     * Ruling (ADR-0184): a type a device cannot hold natively is converted by the engine's lowering, never an
     * admission decline and never to a narrower type. FP64 is the HARDWARE fact of each tier (the Xe-LP and Xe-HPG
     * classes have none, Xe-HPC does); the engine declares TypeLegalization::FP64_SOFT_EXACT, so exactly the tiers
     * without FP64 compute DOUBLE EXACTLY from integer operations on its IEEE bit pattern (the shared soft binary64,
     * kernelspec/SoftFloat64.h, which VulkanSoftFloat64.cpp applies to each f64 value of the module) and ADMIT it. No
     * tier declines a cell for missing FP64 (DEVICE_LIMIT:FP64), and a DOUBLE cell the FP64 hardware admits natively
     * is admitted by the exact soft path on the tier without it. A comparison against native double is bit-exact:
     * nothing is narrowed, so no error bound is declared.
     */
    @Test
    public void levelZeroDoubleIsExactOnTiersWithoutFp64AndNeverDeclined() {
        String inventory = inventoryReport();
        assumeLevelZeroLane(inventory);
        String report = coverageSectionReport() + "\n" + deviceTypeLegalizationReport();

        Map<String, String[]> legalizations = parseDeviceTypeLegalizations(report, LEVEL_ZERO);
        for (String tier : Arrays.asList(XE_LP_FTZ, XE_LP, XE_HPG_FTZ, XE_HPG)) {
            String[] row = legalizations.get(tier);
            assertNotNull(row, tier + " has no FP64 hardware: the engine's FP64_SOFT_EXACT legalization must apply "
                    + "to it and print a DEVICE_TYPE_LEGALIZATION row:\n" + reportLines(report, "DEVICE_TYPE_LEGALIZATION"));
            assertTrue(csvContains(row[0], "FP64_SOFT_EXACT"), tier + " legalizes [" + row[0] + "]");
            assertTrue(csvContains(row[1], "DOUBLE"), tier + " admits [" + row[1] + "]: DOUBLE is admitted by the exact soft binary64");
        }
        for (String tier : Arrays.asList(XE_HPC_FTZ, XE_HPC)) {
            String[] hardwareFp64 = legalizations.get(tier);
            if (hardwareFp64 == null) continue;
            assertFalse(csvContains(hardwareFp64[0], "FP64_SOFT_EXACT"), tier
                    + " computes DOUBLE natively, so it converts nothing: " + Arrays.toString(hardwareFp64));
            assertFalse(csvContains(hardwareFp64[1], "DOUBLE"), tier
                    + " admits DOUBLE natively, not by a legalization: " + Arrays.toString(hardwareFp64));
        }

        Map<String, Map<String, CoverageRow>> cells = parseProfileCells(report, LEVEL_ZERO);
        List<String> declined = new ArrayList<>();
        for (String tier : LEVEL_ZERO_ALL_TIERS) {
            Map<String, CoverageRow> tierCells = cells.get(tier);
            assertNotNull(tierCells, "no COVERAGE_PROFILE cells for " + tier);
            for (CoverageRow cell : tierCells.values()) {
                if (cell.cause.startsWith("DEVICE_LIMIT:FP64"))
                    declined.add(tier + " " + cell.row + " " + cell.dtype + ": " + cell.reason);
            }
        }
        assertTrue(declined.isEmpty(), "a tier without FP64 must compute DOUBLE exactly in the lowering, never decline "
                + "the cell for the missing capability: " + declined);

        for (String tier : Arrays.asList(XE_LP_FTZ, XE_LP, XE_HPG_FTZ, XE_HPG)) {
            int admitted = 0;
            for (CoverageRow cell : cells.get(tier).values()) {
                if ("F64".equals(cell.dtype) && "CENTRAL_TYPED_ADMISSION".equals(cell.verdict)) admitted++;
            }
            assertTrue(admitted > 0, tier + " admits no DOUBLE cell: the exact soft binary64 must make the FP64-less tier admit it");
        }

        // Xe-HPG and Xe-HPC differ in FP64 (and in workgroup memory, which no sample's few hundred bytes of state
        // approach): every DOUBLE cell the FP64 hardware admits natively is admitted on the tier that converts it,
        // so the missing hardware changes how the cell is lowered and never whether it is admitted.
        List<String> lost = new ArrayList<>();
        Map<String, CoverageRow> converted = cells.get(XE_HPG);
        for (Map.Entry<String, CoverageRow> entry : cells.get(XE_HPC).entrySet()) {
            CoverageRow hardware = entry.getValue();
            if (!"F64".equals(hardware.dtype) || !"CENTRAL_TYPED_ADMISSION".equals(hardware.verdict)) continue;
            CoverageRow cast = converted.get(entry.getKey());
            if (cast == null || !"CENTRAL_TYPED_ADMISSION".equals(cast.verdict))
                lost.add(entry.getKey() + ": " + XE_HPG + "="
                        + (cast == null ? "absent" : cast.verdict + " " + cast.cause + " " + cast.reason) + ", "
                        + XE_HPC + "=" + hardware.verdict);
        }
        assertTrue(lost.isEmpty(), "a DOUBLE cell admitted on FP64 hardware must be admitted, by the cast, on the "
                + "tier without it: " + lost);
    }

    /**
     * The device-block attention rows (FUSED_ATTENTION) are admitted on every tier by the device's own profile:
     * 32-wide subgroups and 64 to 128 KiB of workgroup memory against the few hundred bytes of fold state a sample
     * stages clear AttentionStageHooks.cpp's attentionDeviceRowRejection floor
     * (GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor), so no tier declines for the floor, and no row is
     * routed through the host row kernel by the build kind (the lane's own fold-order trait decides).
     */
    @Test
    public void levelZeroAttentionRowsAreAdmittedUnderTheDeviceBlockFloor() {
        String inventory = inventoryReport();
        assumeLevelZeroLane(inventory);
        List<String> attentionRows = fusedAttentionRows(inventory);
        String report = rowSweepReport(attentionRows);

        Map<String, String> categories = parseRowCategories(report);
        Map<String, Map<String, CoverageRow>> cells = parseProfileCells(report, LEVEL_ZERO);
        for (String tier : LEVEL_ZERO_ALL_TIERS) {
            Map<String, CoverageRow> tierCells = cells.get(tier);
            assertNotNull(tierCells, "no COVERAGE_PROFILE cells for " + tier);
            int attention = 0;
            int admitted = 0;
            List<String> misplanned = new ArrayList<>();
            for (CoverageRow cell : tierCells.values()) {
                if (!"FUSED_ATTENTION".equals(categories.get(cell.row))) continue;
                attention++;
                if ("CENTRAL_TYPED_ADMISSION".equals(cell.verdict)) admitted++;
                if (cell.reason.contains(HOST_CHUNKS_ROUTING_GUARD) || ATTENTION_FLOOR_DECLINE.matcher(cell.reason).find())
                    misplanned.add(cell.row + " " + cell.dtype + ": " + cell.reason);
            }
            assertTrue(attention > 0, tier + " is evaluated over no FUSED_ATTENTION cell");
            assertTrue(misplanned.isEmpty(), tier + " must plan the device-block fold and clear its floor for every "
                    + "sample, but declines: " + misplanned);
            assertTrue(admitted > 0, tier + " admits none of its " + attention + " FUSED_ATTENTION cells");
        }
    }

    /**
     * Below the floor a device-block lane declines, and says why: every floor decline in the report (if any
     * profile is below the floor — the Level Zero tiers and all canonical Vulkan profiles including 16-wide
     * 'mali' now clear it) states a fold the floor really does not clear, never a device that clears it.
     */
    @Test
    public void everyDeviceBlockAttentionFloorDeclineStatesAFoldThatMissesTheFloor() {
        String inventory = inventoryReport();
        // Proven in RowDispatchSelect.cpp:3798,:3104 and AttentionStageHooks.cpp:1075,:1108: only FUSED_ATTENTION
        // rows can enter familyStages(ATTENTION) -> attentionDeviceRowRejection -> clearsAttentionVulkanSharedMemFloor.
        String report = rowSweepReport(fusedAttentionRows(inventory));
        List<FloorDecline> declines = parseFloorDeclines(report);
        assumeTrue(!declines.isEmpty(), "no lane of this artifact declines an attention row at the device-block "
                + "floor: the Level Zero tiers and canonical Vulkan profiles all clear it");
        List<String> inconsistent = new ArrayList<>();
        for (FloorDecline decline : declines) {
            if (!decline.isBelowTheFloor()) inconsistent.add(decline.describe());
        }
        assertTrue(inconsistent.isEmpty(), "these declines state a fold the floor clears (a subgroup of at least "
                + ATTENTION_FLOOR_SUBGROUP + ", workgroup memory the fold state fits): " + inconsistent);
    }

    /**
     * ARM Mali (16-wide subgroup, 32 KiB workgroup memory) clears the SPIR-V device-block attention floor
     * (AttentionDeviceFold::kMinSpirvSubgroupWidth = 8) so mobile Vulkan GPUs such as Pixel 8a Mali-G715 admit
     * dot_product_attention_v2 through SpirvSimtLane's shared-memory halving fold instead of declining at the floor.
     */
    @Test
    public void vulkanMaliAttentionRowsClearTheDeviceBlockFloor() {
        String inventory = inventoryReport();
        List<String> lanes = tableLanes(inventory);
        assumeTrue(lanes.contains("vulkan"), "the 'vulkan' lane is registered only by a Vulkan build; this artifact registers " + lanes);
        List<String> attentionRows = fusedAttentionRows(inventory);
        String report = rowSweepReport(attentionRows);

        Map<String, String> categories = parseRowCategories(report);
        Map<String, Map<String, CoverageRow>> cells = parseProfileCells(report, "vulkan");
        Map<String, CoverageRow> maliCells = cells.get("vulkan:mali");
        assertNotNull(maliCells, "no COVERAGE_PROFILE cells for vulkan:mali");
        int attention = 0;
        int admitted = 0;
        List<String> floorDeclines = new ArrayList<>();
        for (CoverageRow cell : maliCells.values()) {
            if (!"FUSED_ATTENTION".equals(categories.get(cell.row))) continue;
            attention++;
            if ("CENTRAL_TYPED_ADMISSION".equals(cell.verdict)) admitted++;
            if (ATTENTION_FLOOR_DECLINE.matcher(cell.reason).find())
                floorDeclines.add(cell.row + " " + cell.dtype + ": " + cell.reason);
        }
        assertTrue(attention > 0, "vulkan:mali is evaluated over no FUSED_ATTENTION cell");
        assertTrue(floorDeclines.isEmpty(), "vulkan:mali (16-wide subgroup, 32 KiB shared memory) must clear the "
                + "device-block attention floor, but declines: " + floorDeclines);
        assertTrue(admitted > 0, "vulkan:mali admits none of its " + attention + " FUSED_ATTENTION cells");
    }

    /**
     * No CPU regression from the fold-order split: a lane that folds in native CPU's association plans the host row
     * kernel by its own LaneFoldOrder trait, never the device-block fold or its floor, and no lane ever reports the
     * routing guard (the planner branches on the same trait before the guard is reached).
     */
    @Test
    public void hostChunksLanesNeverPlanTheDeviceBlockAttentionFold() {
        String inventory = inventoryReport();
        // Proven in RowDispatchSelect.cpp:3798,:3104 and AttentionStageHooks.cpp:1075,:1108: only FUSED_ATTENTION
        // rows can plan the device-block attention fold or emit HOST_CHUNKS_ROUTING_GUARD / ATTENTION_FLOOR_DECLINE.
        String report = rowSweepReport(fusedAttentionRows(inventory));
        List<String> hostLanes = new ArrayList<>(HOST_CHUNKS_LANES);
        // Triton folds in the artifact's own association (nativeArtifactFoldOrder): the host's on a CPU artifact.
        if (Nd4j.getEnvironment().isCPU()) hostLanes.add("triton");
        List<String> misplanned = new ArrayList<>();
        Matcher profiles = COVERAGE_PROFILE_ROW.matcher(report);
        while (profiles.find()) {
            String reason = profiles.group(7);
            if (reason == null) continue;
            boolean floor = ATTENTION_FLOOR_DECLINE.matcher(reason).find();
            if (reason.contains(HOST_CHUNKS_ROUTING_GUARD) || (floor && hostLanes.contains(profiles.group(1))))
                misplanned.add(profiles.group(1) + " " + profiles.group(2) + " " + profiles.group(3) + " "
                        + profiles.group(4) + ": " + reason);
        }
        for (CoverageRow row : parseRows(report)) {
            if (row.reason.contains(HOST_CHUNKS_ROUTING_GUARD)
                    || (ATTENTION_FLOOR_DECLINE.matcher(row.reason).find() && hostLanes.contains(row.lane)))
                misplanned.add(row.lane + " " + row.row + " " + row.dtype + ": " + row.reason);
        }
        assertTrue(misplanned.isEmpty(), "a host-chunks lane planned the device-block attention fold, or a lane "
                + "reported the lane-trait routing guard: " + misplanned);
    }

    /**
     * A live device is classified into a canonical tier by what its property queries report meeting
     * (DeviceProfile::unmetClaim), never by its PCI identity, and the tier's own fp64 claim is what the lane
     * computes with: only the Xe-HPC class claims hardware FP64. Needs a Level Zero GPU in this process; the census
     * tests above need none.
     */
    @Test
    public void aLiveLevelZeroDeviceIsClassifiedIntoACanonicalTierByItsClaims() {
        String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
        assumeTrue(report.startsWith("levelzero=compiled device=admitted"),
                "no Level Zero GPU was admitted in this process: " + report);
        Matcher tier = Pattern.compile("deviceId=(levelzero:xe-(?:lp|hpg|hpc)(?:-ftz)?) ").matcher(report);
        assertTrue(tier.find(), "an admitted device carries the canonical tier it was classified into "
                + "(levelZeroCanonicalProfile: the highest tier whose claims its queries report meeting): " + report);
        assertTrue(LEVEL_ZERO_ALL_TIERS.contains(tier.group(1)), tier.group(1) + " is not a canonical tier");
        assertEquals(XE_HPC.equals(tier.group(1)) || XE_HPC_FTZ.equals(tier.group(1)), report.contains(" fp64=1"),
                "fp64 is the classified tier's hardware claim: " + report);
    }

    /**
     * ADR-0191 phase 7: a device that flushes subnormals is classified into its class's flushing tier instead of
     * being refused. Its kernels run the shared SPIR-V legalizations (float-controls masks 0), so the FLOAT32 <->
     * DOUBLE and HALF <-> FLOAT32 conversions keep native's subnormal results, and no flushing-tier cell declines
     * for a conversion leg (floatConversionRejection). Each flushing tier is the native tier of its class minus
     * DENORM, so it is evaluated over the same cells and holds the same legalizations.
     */
    @Test
    public void levelZeroFlushingTiersConvertThroughTheSharedLegalizations() {
        String inventory = inventoryReport();
        assumeLevelZeroLane(inventory);
        String report = coverageSectionReport() + "\n" + deviceTypeLegalizationReport();

        Map<String, Map<String, CoverageRow>> cells = parseProfileCells(report, LEVEL_ZERO);
        Map<String, String[]> legalizations = parseDeviceTypeLegalizations(report, LEVEL_ZERO);
        List<String> declined = new ArrayList<>();
        for (int i = 0; i < LEVEL_ZERO_TIERS.size(); i++) {
            String flushing = LEVEL_ZERO_FLUSHING_TIERS.get(i);
            String nativeTier = LEVEL_ZERO_TIERS.get(i);
            Map<String, CoverageRow> flushingCells = cells.get(flushing);
            assertNotNull(flushingCells, "no COVERAGE_PROFILE cells for " + flushing);
            assertEquals(cells.get(nativeTier).keySet(), flushingCells.keySet(),
                    flushing + " must be evaluated over the cells of " + nativeTier);
            for (CoverageRow cell : flushingCells.values()) {
                if (cell.reason.contains(CONVERSION_LEG_FLUSH))
                    declined.add(flushing + " " + cell.row + " " + cell.dtype + ": " + cell.reason);
            }
            String[] flushingLegalizations = legalizations.get(flushing);
            String[] nativeLegalizations = legalizations.get(nativeTier);
            assertEquals(nativeLegalizations == null ? null : Arrays.asList(nativeLegalizations),
                    flushingLegalizations == null ? null : Arrays.asList(flushingLegalizations),
                    flushing + " differs from " + nativeTier + " only in DENORM, so its type legalizations match");
        }
        assertTrue(declined.isEmpty(), "a flushing tier's conversions are legalized by the shared SPIR-V passes, "
                + "never declined for a subnormal leg: " + declined);
    }

    /** The report grammars the tests above read, on a synthetic report, so a format drift fails on every chip. */
    @Test
    public void levelZeroProfileReportParsersReadTheNativeLineGrammar() {
        String floor = "(GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor: ";
        String report = "COVERAGE_LANES cpu_mlir,levelzero,vulkan\n"
                + "COVERAGE_PROFILE levelzero levelzero:xe-lp add F64 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_PROFILE levelzero levelzero:xe-hpc add F64 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_PROFILE levelzero levelzero:xe-hpg erf F64 DECLINE DEVICE_LIMIT:FP64 "
                + "levelzero cannot hold DOUBLE compute: device levelzero:xe-hpg lacks FP64\n"
                + "COVERAGE_PROFILE levelzero levelzero:xe-lp flash_attention F32 DECLINE TEMPLATE:FUSED_ATTENTION:FLOOR "
                + "flash_attention: this shape/dtype does not clear the device-block attention floor " + floor
                + "768 B of fold state against 512 B of workgroup memory, 32-wide subgroup)\n"
                + "COVERAGE_PROFILE vulkan vulkan:narrow flash_attention F32 DECLINE TEMPLATE:FUSED_ATTENTION:FLOOR "
                + "flash_attention: this shape/dtype does not clear the device-block attention floor " + floor
                + "768 B of fold state against 32768 B of workgroup memory, 4-wide subgroup)\n"
                + "COVERAGE_PROFILE vulkan vulkan:mali flash_attention F32 DECLINE TEMPLATE:FUSED_ATTENTION:FLOOR "
                + "flash_attention: this shape/dtype does not clear the device-block attention floor " + floor
                + "768 B of fold state against 32768 B of workgroup memory, 16-wide subgroup)\n"
                + "COVERAGE_PROFILE vulkan vulkan:desktop flash_attention F32 DECLINE TEMPLATE:FUSED_ATTENTION:FLOOR "
                + "flash_attention: this shape/dtype does not clear the device-block attention floor " + floor
                + "768 B of fold state against 49152 B of workgroup memory, 32-wide subgroup)\n"
                + "DEVICE_TYPE_LEGALIZATION engine=levelzero device=levelzero:xe-lp legalizes=[FP64_SOFT_EXACT] "
                + "admits=[DOUBLE]\n"
                + "DEVICE_TYPE_LEGALIZATION engines=3 profiles=9 legalizing=1\n";

        Map<String, Map<String, CoverageRow>> cells = parseProfileCells(report, LEVEL_ZERO);
        assertEquals(new TreeSet<>(LEVEL_ZERO_TIERS), new TreeSet<>(cells.keySet()));
        assertEquals("CENTRAL_TYPED_ADMISSION", cells.get(XE_LP).get("add F64").verdict);
        assertEquals("", cells.get(XE_LP).get("add F64").cause);
        assertEquals("DECLINE", cells.get(XE_HPG).get("erf F64").verdict);
        assertEquals("DEVICE_LIMIT:FP64", cells.get(XE_HPG).get("erf F64").cause);
        assertTrue(cells.get(XE_HPG).get("erf F64").reason.endsWith("lacks FP64"));

        Map<String, String[]> legalizations = parseDeviceTypeLegalizations(report, LEVEL_ZERO);
        assertEquals(Collections.singleton(XE_LP), legalizations.keySet());
        assertTrue(csvContains(legalizations.get(XE_LP)[0], "FP64_SOFT_EXACT"));
        assertTrue(csvContains(legalizations.get(XE_LP)[1], "DOUBLE"));
        assertFalse(csvContains(legalizations.get(XE_LP)[0], "INT64_WORD_PAIR"));

        List<FloorDecline> declines = parseFloorDeclines(report);
        assertEquals(4, declines.size());
        // 768 B against 512 B misses the floor; a 4-wide subgroup (< kMinSpirvSubgroupWidth = 8) misses it;
        // a 16-wide Mali subgroup against 32 KiB and a 32-wide desktop subgroup against 48 KiB both clear it,
        // so declines stating them are inconsistent with the floor.
        assertTrue(declines.get(0).isBelowTheFloor(), declines.get(0).describe());
        assertTrue(declines.get(1).isBelowTheFloor(), declines.get(1).describe());
        assertFalse(declines.get(2).isBelowTheFloor(), declines.get(2).describe());
        assertFalse(declines.get(3).isBelowTheFloor(), declines.get(3).describe());
        assertEquals(4, declines.get(1).subgroup);
        assertEquals(16, declines.get(2).subgroup);
        assertEquals(49152L, declines.get(3).shared);
    }

    /**
     * The seven attention rows a whole-tensor lane composes from its own primitives
     * ({@code KernelPrimitiveConformanceTest.WHOLE_COMPOSED_ATTENTION_ROWS}, AttentionWholeTemplates.h). That test
     * reads the census through MLX's default device ({@code mlx:cpu}); the Metal device is a different set of device
     * facts (its comparisons flush subnormals, so the row-max REDUCE of the softmax decides on the monotone integer
     * key of each value, ADR-0184), and nothing else reads its cells.
     */
    private static final List<String> WHOLE_COMPOSED_ATTENTION_ROWS = Arrays.asList("dot_product_attention",
            "dot_product_attention_v2", "flash_attention", "grouped_query_attention",
            "multi_head_dot_product_attention", "onnx_multi_head_attention", "sliding_window_attention");
    private static final String MLX = "mlx";
    private static final String MLX_APPLE_M = "mlx:apple-m";

    /**
     * MLX on an Apple-GPU (Metal) device admits every whole-composed attention row at FLOAT32: its fold is declared
     * (it compares on the order key, not on flushed float comparisons) and the lane holds every primitive of the
     * composition, so no cell is a decline. The cells are read from the coverage tables, not run: a decline here is a
     * declaration defect, named with the cell's own cause and reason.
     */
    @Test
    public void mlxMetalAdmitsTheWholeComposedAttentionRows() {
        String inventory = inventoryReport();
        assumeTrue(tableLanes(inventory).contains(MLX), "the 'mlx' lane is not registered by this artifact");
        String report = rowSweepReport(WHOLE_COMPOSED_ATTENTION_ROWS);
        Map<String, CoverageRow> metal = parseProfileCells(report, MLX).get(MLX_APPLE_M);
        assumeTrue(metal != null && !metal.isEmpty(), "this build lists no " + MLX_APPLE_M + " coverage profile");
        List<String> defects = new ArrayList<>();
        for (String row : WHOLE_COMPOSED_ATTENTION_ROWS) {
            CoverageRow cell = metal.get(row + " F32");
            if (cell == null) {
                defects.add(MLX_APPLE_M + " " + row + " F32: the census carries no cell");
            } else if ("DECLINE".equals(cell.verdict)) {
                defects.add(MLX_APPLE_M + " " + row + " F32 declines (" + cell.cause + "): " + cell.reason);
            }
        }
        assertTrue(defects.isEmpty(), "MLX on Metal does not admit the composed attention rows:\n"
                + String.join("\n", defects));
    }

    @Test
    public void laneKindAuditFailureLinesAreNeverSilentlyIgnored() {
        assertTrue(laneKindAuditProblems("COVERAGE_LANE_KIND metal LOWERING\n").isEmpty());

        List<String> undeclared = laneKindAuditProblems(
                "COVERAGE_LANE_KIND metal UNDECLARED\n"
                        + "COVERAGE_LANE_KIND_AUDIT metal lane metal registers no LaneKind "
                        + "(LaneTableTraits::kind); expected LOWERING\n");
        assertEquals(1, undeclared.size());
        assertTrue(undeclared.get(0).startsWith("metal: "));
    }

    /** Per-lane, per-category cell counts for the coverage summary. admitted counts CENTRAL_TYPED_ADMISSION
     *  alone; supply (the native op running as a native region) is its own column, never admission; routed is
     *  the two together, the cells the lane serves by either route. */
    private static final class CoverageTally {
        int admitted;
        int supply;
        int missing;
        int unmeasured;

        void add(CoverageRow r) {
            if ("CENTRAL_TYPED_ADMISSION".equals(r.verdict)) admitted++;
            else if ("SUPPLY".equals(r.verdict)) supply++;
            else if (r.cause.startsWith("PROBE_MISSING")) unmeasured++;
            else missing++;
        }

        int total() {
            return admitted + supply + missing + unmeasured;
        }

        String format(String label) {
            int total = total();
            int routed = admitted + supply;
            return String.format("  %-24s cells=%5d  admitted=%5d (%5.1f%%)  supply=%5d  routed=%5d (%5.1f%%)  missing=%5d  unmeasured=%5d",
                    label, total, admitted, total == 0 ? 0.0 : 100.0 * admitted / total, supply, routed,
                    total == 0 ? 0.0 : 100.0 * routed / total, missing, unmeasured);
        }
    }

    private static Map<String, String> parseRowCategories(String report) {
        Map<String, String> categories = new TreeMap<>();
        Matcher m = ROW_CATEGORY.matcher(report);
        while (m.find()) categories.putIfAbsent(m.group(1), m.group(2));
        return categories;
    }

    private static final Pattern ROW_CATEGORY = Pattern.compile(
            "^(?:spec|opRow) name=\"([^\"]+)\" hash=\\S+ category=([A-Z_]+)", Pattern.MULTILINE);

    /**
     * Reporting companion to the zero-DECLINE gate: prints, for every registered
     * lane, how many row x dtype cells it admits (CENTRAL_TYPED_ADMISSION), how many it runs as a
     * native region (SUPPLY, never admission, so counted apart), how many it
     * DECLINEs with a real cause (missing), and how many it cannot answer because
     * no typed probe exists for the row (unmeasured, PROBE_MISSING:*), broken down
     * by KernelSpec category, plus the rows every lane admits and the rows every lane / no lane
     * can route (admitted or native supply). The same
     * table is written to target/kernel-lane-coverage-summary.tsv so runs on the
     * CPU, CUDA and Vulkan artifacts can be compared directly.
     */
    @Test
    public void laneCoverageSummary() throws IOException {
        String inventory = inventoryReport();
        String report = coverageSectionReport();
        List<String> lanes = parseLanes(report);
        List<CoverageRow> rows = parseRows(report);
        assertTrue(!rows.isEmpty(), "no COVERAGE rows in coverage section");
        Map<String, String> categories = parseRowCategories(inventory);

        Map<String, CoverageTally> laneTotals = new TreeMap<>();
        Map<String, Map<String, CoverageTally>> laneCategories = new TreeMap<>();
        // row -> lanes that admit every reported dtype of the row (CENTRAL_TYPED_ADMISSION alone)
        Map<String, Set<String>> rowFullyAdmitted = new TreeMap<>();
        // row -> lanes that route every reported dtype of the row: admitted, or run as a native region (SUPPLY)
        Map<String, Set<String>> rowFullyCovered = new TreeMap<>();
        Map<String, Set<String>> rowUncoveredOn = new TreeMap<>();
        for (CoverageRow r : rows) {
            String category = categories.getOrDefault(r.row, "UNCATEGORIZED");
            laneTotals.computeIfAbsent(r.lane, k -> new CoverageTally()).add(r);
            laneCategories.computeIfAbsent(r.lane, k -> new TreeMap<>())
                    .computeIfAbsent(category, k -> new CoverageTally()).add(r);
            rowFullyAdmitted.computeIfAbsent(r.row, k -> new TreeSet<>(lanes));
            if (!"CENTRAL_TYPED_ADMISSION".equals(r.verdict)) rowFullyAdmitted.get(r.row).remove(r.lane);
            rowFullyCovered.computeIfAbsent(r.row, k -> new TreeSet<>(lanes));
            if (!servesCell(r.verdict)) {
                rowFullyCovered.get(r.row).remove(r.lane);
                rowUncoveredOn.computeIfAbsent(r.row, k -> new TreeSet<>()).add(r.lane);
            }
        }

        StringBuilder sb = new StringBuilder();
        StringBuilder tsv = new StringBuilder("lane\tcategory\tcells\tadmitted\tsupply\tmissing\tunmeasured\n");
        sb.append("ADR-0141 static lane routing summary (not observed emission; lanes=").append(lanes).append(", rows=")
                .append(rowFullyCovered.size()).append(")\n");
        for (Map.Entry<String, CoverageTally> lane : laneTotals.entrySet()) {
            sb.append(lane.getKey()).append(":\n").append(lane.getValue().format("ALL")).append('\n');
            for (Map.Entry<String, CoverageTally> category : laneCategories.get(lane.getKey()).entrySet()) {
                CoverageTally t = category.getValue();
                sb.append(t.format(category.getKey())).append('\n');
                tsv.append(lane.getKey()).append('\t').append(category.getKey()).append('\t').append(t.total())
                        .append('\t').append(t.admitted).append('\t').append(t.supply).append('\t').append(t.missing)
                        .append('\t').append(t.unmeasured).append('\n');
            }
        }
        long admittedOnEveryLane = rowFullyAdmitted.values().stream().filter(s -> s.size() == lanes.size()).count();
        long onEveryLane = rowFullyCovered.values().stream().filter(s -> s.size() == lanes.size()).count();
        long onNoLane = rowFullyCovered.values().stream().filter(Set::isEmpty).count();
        sb.append("rows admitted on every lane: ").append(admittedOnEveryLane).append('/').append(rowFullyAdmitted.size())
                .append("; rows statically routable (admitted or native supply) on every lane: ").append(onEveryLane)
                .append('/').append(rowFullyCovered.size())
                .append("; rows statically routable on no lane: ").append(onNoLane).append('/').append(rowFullyCovered.size())
                .append('\n');

        System.out.println(sb);
        Path out = Paths.get("target", "kernel-lane-coverage-summary.tsv");
        Files.createDirectories(out.getParent());
        Files.write(out, tsv.toString().getBytes(StandardCharsets.UTF_8));
        // The full report keeps every cell's reason, so a verdict can be traced without a rebuild.
        Files.write(Paths.get("target", "kernel-spec-catalog-report.txt"), report.getBytes(StandardCharsets.UTF_8));
    }

    /** Typed central admission plus a separate, real compilation/execution and
     * source-emission check. No backend-specific synthetic build probe exists. */
    @Test
    public void cpuMlirTypedProbeEmitsElementwiseRowsAndDeclinesWithRealCause() {
        String inventory = inventoryReport();
        if (!requireLaneOrAssertAbsent(inventory, "cpu_mlir")) return;
        assertActualLaneEmission(LaneUnderTest.CPU_MLIR);

        Collection<KernelSpecContract.CoverageCell> rows = KernelSpecContract.laneCoverageCells("cpu_mlir");
        assertFalse(rows.isEmpty(), "registered cpu_mlir lane returned no census cells");
        boolean sawVerifiedEmit = false;
        boolean sawRealDecline = false;
        for (KernelSpecContract.CoverageCell r : rows) {
            if ("F32".equals(r.getKey()) && "CENTRAL_TYPED_ADMISSION".equals(r.getVerdict())
                    && r.getCause().isEmpty() && r.getDetail().isEmpty()) {
                sawVerifiedEmit = true;
            }
            if ("DECLINE".equals(r.getVerdict()) && !r.getCause().isEmpty()
                    && !r.getCause().startsWith("PROBE_MISSING")) {
                sawRealDecline = true;
            }
        }
        assertTrue(sawVerifiedEmit,
                "expected a complete central typed F32 admission walk for cpu_mlir");
        assertTrue(sawRealDecline,
                "expected at least one cpu_mlir DECLINE with a real (non-PROBE_MISSING) cause -- a "
                        + "genuine coverage gap (e.g. a category cpu_mlir has no typed admission entry for, "
                        + "or a dtype its storage predicate rejects) must stay distinguishable from a "
                        + "missing probe");
    }

    /** The same actual-emission contract on an artifact registering Triton. */
    @Test
    public void tritonTypedProbeEmitsElementwiseRowsAndDeclinesWithRealCause() {
        String inventory = inventoryReport();
        if (!requireLaneOrAssertAbsent(inventory, "triton")) return;
        assertActualLaneEmission(LaneUnderTest.TRITON);

        Collection<KernelSpecContract.CoverageCell> rows = KernelSpecContract.laneCoverageCells("triton");
        assertFalse(rows.isEmpty(), "registered triton lane returned no census cells");
        boolean sawVerifiedEmit = false;
        boolean sawRealDecline = false;
        for (KernelSpecContract.CoverageCell r : rows) {
            // A SCOPE_EXCLUDED annotation (default compile scope) is still a verified emission: the cell is admitted.
            if ("F32".equals(r.getKey()) && "CENTRAL_TYPED_ADMISSION".equals(r.getVerdict())
                    && (r.getCause().isEmpty() || isScopeExcludedCause(r.getCause())) && r.getDetail().isEmpty()) {
                sawVerifiedEmit = true;
            }
            if ("DECLINE".equals(r.getVerdict()) && !r.getCause().isEmpty()
                    && !r.getCause().startsWith("PROBE_MISSING")) {
                sawRealDecline = true;
            }
        }
        assertTrue(sawVerifiedEmit,
                "expected a complete central typed F32 admission walk for triton");
        assertTrue(sawRealDecline,
                "expected at least one triton DECLINE with a real (non-PROBE_MISSING) cause -- a "
                        + "genuine coverage gap (e.g. a category triton has no typed admission entry for, "
                        + "or a dtype its storage predicate rejects) must stay distinguishable from a "
                        + "missing probe");
    }

    /** Vulkan must produce and execute a real typed program independently of
     * the static central admission walk. Legacy method name retains selectors. */
    @Test
    public void vulkanTypedProbeEmitsElementwiseRowsAndDeclinesWithRealCause() {
        String inventory = inventoryReport();
        if (!requireLaneOrAssertAbsent(inventory, "vulkan")) return;
        assertActualLaneEmission(LaneUnderTest.VULKAN);

        Collection<KernelSpecContract.CoverageCell> rows = KernelSpecContract.laneCoverageCells("vulkan");
        assertFalse(rows.isEmpty(), "registered vulkan lane returned no census cells");
        boolean sawVerifiedEmit = false;
        boolean sawRealDecline = false;
        for (KernelSpecContract.CoverageCell r : rows) {
            if ("F32".equals(r.getKey()) && "CENTRAL_TYPED_ADMISSION".equals(r.getVerdict())
                    && r.getCause().isEmpty() && r.getDetail().isEmpty()) {
                sawVerifiedEmit = true;
            }
            if ("DECLINE".equals(r.getVerdict()) && !r.getCause().isEmpty()
                    && !r.getCause().startsWith("PROBE_MISSING")) {
                sawRealDecline = true;
            }
        }
        assertTrue(sawVerifiedEmit,
                "expected a complete central typed F32 admission walk for vulkan");
        assertTrue(sawRealDecline,
                "expected at least one vulkan DECLINE with a real (non-PROBE_MISSING) cause -- a "
                        + "genuine coverage gap (e.g. a category vulkan has no typed admission entry for, "
                        + "or a dtype its storage/integral-compute-type resolution rejects) must stay "
                        + "distinguishable from a missing probe");
    }

    /**
     * Narrower regression for the integral-matmul admission path specifically:
     * vulkanTypedProbe's MATMUL branch calls the real production gate
     * vulkanKernelExprMatmulRejection(program, program.numParams, dt, dt) with the probed dtype
     * as both accumulator and storage type. A gate that only accepted float compute
     * types would DECLINE every integer-dtype MATMUL row on vulkan; this asserts at least
     * one integer dtype reaches a non-PROBE_MISSING verdict for a MATMUL row, i.e. the
     * typed probe is actually exercising the generalized integral accumulator path rather than
     * short-circuiting on the dtype before it reaches vulkanKernelExprMatmulRejection at all.
     */
    @Test
    public void vulkanTypedProbeReachesIntegralMatmulAdmission() {
        String inventory = inventoryReport();
        if (!requireLaneOrAssertAbsent(inventory, "vulkan")) return;

        Collection<KernelSpecContract.CoverageCell> rows = KernelSpecContract.laneRowCoverageCells("vulkan", "matmul");
        assertFalse(rows.isEmpty(), "registered vulkan lane returned no matmul census cells");
        List<String> integerDtypes = Arrays.asList("I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64");
        boolean sawIntegralMatmulCell = false;
        for (KernelSpecContract.CoverageCell r : rows) {
            if (!"matmul".equals(r.getRow())) continue;
            if (!integerDtypes.contains(r.getKey())) continue;
            sawIntegralMatmulCell = true;
            if ("DECLINE".equals(r.getVerdict())) {
                assertTrue(!r.getCause().startsWith("PROBE_MISSING"),
                        "integral matmul row vulkan matmul " + r.getKey() + " declined without a real "
                                + "admission cause -- the typed probe must reach "
                                + "vulkanKernelExprMatmulRejection, not short-circuit before it:\n"
                                + r.getCause() + " " + r.getDetail());
            }
        }
        assertTrue(sawIntegralMatmulCell,
                "expected the vulkan lane to report at least one integer-dtype cell for the "
                        + "'matmul' row -- none found; either the row name changed or the registry's "
                        + "dtype mask for matmul does not declare an integral bit");
    }

    // coverageDenom: full native denominator and admission honesty
    private static List<String> nativeCoverageHonestyProblems(JsonNode document) {
        List<String> problems = new ArrayList<>();
        Set<String> cells = new HashSet<>();
        for (JsonNode cell : document.path("cells")) {
            String key = cell.path("lane").asText() + " " + cell.path("identity").asText()
                    + " " + cell.path("dtype").asText();
            if (!cells.add(key)) problems.add("duplicate cell " + key);
            if (cell.path("admitted").asBoolean()) {
                if (!cell.path("declared").asBoolean()) problems.add("ADMITTED without DECLARED " + key);
                if (!cell.path("productionAdmitted").asBoolean()) problems.add("ADMITTED despite production decline " + key);
                // Admission is CENTRAL_TYPED_ADMISSION alone. A SUPPLY cell is the lane running the slot's own
                // native op as a native region: it keeps its verdict and route and is never counted as admitted.
                String verdict = cell.path("verdict").asText();
                if ("SUPPLY".equals(verdict)) problems.add("SUPPLY counted as admitted " + key);
                else if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) problems.add("ADMITTED without a typed central admission " + key);
            }
            if (cell.path("executed").asBoolean()
                    && "NOT_OBSERVED".equals(cell.path("executionEvidence").asText())) {
                problems.add("EXECUTED without a receipt " + key);
            }
            if (!cell.path("declared").asBoolean() && !"NO_ROW".equals(cell.path("cause").asText())) {
                problems.add("missing row was not reported as NO_ROW " + key);
            }
            declineClaimingNativeRegion(cell, key, problems);
        }
        for (JsonNode cell : document.path("rowCells")) {
            String key = cell.path("lane").asText() + " " + cell.path("row").asText() + " " + cell.path("dtype").asText();
            declineClaimingNativeRegion(cell, key, problems);
        }
        return problems;
    }

    // A slot the lane's own predicate leaves to the native kernel is that lane's declared SUPPLY
    // (supplyOnAdmissionDecline on a lane that hosts native regions), so a DECLINE whose reason says the
    // slot "stays a native slot region" contradicts itself: a path skipped that conversion.
    private static void declineClaimingNativeRegion(JsonNode cell, String key, List<String> problems) {
        String reason = cell.path("reason").asText();
        if ("DECLINE".equals(cell.path("verdict").asText()) && reason.contains("native slot region"))
            problems.add("DECLINE claims a native slot region " + key + ": " + reason);
    }

    @Test
    public void nativeDenominatorIsRegistrarPrimariesPlusEveryLegacyIdentity() throws IOException {
        // Bucket B (depends on 245a6e6f inventory-native-mask-s r2 6ea2ffdc7d): inventory carries
        // COVERAGE_DENOMINATOR and every COVERAGE_NATIVE line through the coverage section's own emitter.
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertTrue(report != null, "kernelSpecCatalogInventoryReport() returned null");
        assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"), report);
        Matcher counts = Pattern.compile("^COVERAGE_DENOMINATOR ([0-9]+) ([0-9]+) ([0-9]+)$", Pattern.MULTILINE).matcher(report);
        assertTrue(counts.find(), "missing native denominator");
        int primaryCount = Integer.parseInt(counts.group(1));
        int legacyCount = Integer.parseInt(counts.group(2));
        int denominator = Integer.parseInt(counts.group(3));
        Set<String> hashes = new HashSet<>();
        // Native registrar returns the PRIMARY descriptor hash for aliases.
        // This is independent of KernelSpec, so hundreds of absent rows count.
        // Every registered descriptor, logic ops included, carries its primary's hash.
        for (String op : Nd4j.getNativeOps().getAllCustomOps().split(";")) {
            if (op.isEmpty()) continue;
            String[] descriptor = op.split(":");
            assertTrue(descriptor.length >= 2, op);
            assertNotEquals("-1", descriptor[1], op + " has no descriptor hash");
            hashes.add(descriptor[1]);
        }
        assertEquals(hashes.size(), primaryCount, "aliases must fold into their native primary");
        String nativeSource = Files.readString(Paths.get("..", "libnd4j", "include", "loops", "legacy_ops.h"),
                StandardCharsets.UTF_8).replace("\\\r\n", " ").replace("\\\n", " ");
        Map<String, String> families = new LinkedHashMap<>();
        // SCALAR_STRING_OPS is listed in legacy_ops.h but no kernel, executioner or caller
        // implements it, so it is not a native identity.
        String[] macros = {"BROADCAST_INT", "BROADCAST_BOOL", "BROADCAST", "TRANSFORM_SAME", "TRANSFORM_ANY",
                "TRANSFORM_BOOL", "TRANSFORM_STRICT", "TRANSFORM_FLOAT", "SUMMARY_STATS", "SCALAR_INT",
                "SCALAR_BOOL", "SCALAR", "REDUCE3", "REDUCE_LONG", "REDUCE_BOOL",
                "REDUCE_SAME", "REDUCE_FLOAT", "RANDOM", "PAIRWISE_INT", "PAIRWISE_BOOL", "PAIRWISE_TRANSFORM", "INDEX_REDUCE"};
        for (String macro : macros) families.put(macro + "_OPS", "SUMMARY_STATS".equals(macro) ? "STATS"
                : "PAIRWISE_TRANSFORM".equals(macro) ? "PAIRWISE" : macro);
        Set<String> expectedLegacy = new HashSet<>();
        Matcher definitions = Pattern.compile("^#define[ \\t]+([A-Z0-9_]+)[ \\t]+([^\\r\\n]*)$", Pattern.MULTILINE).matcher(nativeSource);
        while (definitions.find()) {
            String family = families.get(definitions.group(1));
            if (family == null) continue; // never double-count *_PARTn macro expansions
            Matcher identities = Pattern.compile("\\(([0-9]+),\\s*[A-Za-z0-9_]+\\)").matcher(definitions.group(2));
            while (identities.find()) expectedLegacy.add("legacy/" + family + "/" + identities.group(1));
        }
        Set<String> actualLegacy = new HashSet<>();
        Set<String> all = new HashSet<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_NATIVE ")) continue;
            String[] fields = line.split(" ", 4);
            String key = fields[1];
            assertTrue(all.add(key), "duplicate native identity " + key);
            assertTrue("DECLARABLE".equals(fields[2]) || "LEGACY".equals(fields[2]) || "LOGIC".equals(fields[2]),
                    "unknown native identity kind: " + line);
            if (key.startsWith("legacy/")) actualLegacy.add(key);
            // A LogicOp subclass is still a registrar primary (logic ops count in primaryCount, above).
            if ("LOGIC".equals(fields[2]))
                assertTrue(key.startsWith("declarable/"), "LOGIC identity outside the registrar primaries: " + line);
        }
        assertFalse(expectedLegacy.isEmpty(), "native legacy macro parse must not pass vacuously");
        assertEquals(expectedLegacy, actualLegacy);
        assertEquals(expectedLegacy.size(), legacyCount);
        assertEquals(primaryCount + legacyCount, denominator);
        assertEquals(denominator, all.size());
        assertTrue(all.contains("legacy/REDUCE3/0"), "REDUCE3 is a distinct native identity family");
    }

    // Hard ratchet ceiling on non-exempt native identities without a KernelSpec row.
    // Lower this ceiling with every NO_ROW burn-down batch until it reaches 0 (100% non-exempt spec coverage).
    static final int MAX_NON_EXEMPT_NO_ROW = 0;

    @Test
    public void nativeSpecCoverageRatchetAndRatio() throws IOException {
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertTrue(report != null, "kernelSpecCatalogInventoryReport() returned null");
        assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"), report);
        Matcher counts = Pattern.compile("^COVERAGE_DENOMINATOR ([0-9]+) ([0-9]+) ([0-9]+)$", Pattern.MULTILINE).matcher(report);
        assertTrue(counts.find(), "missing native denominator");
        int denominator = Integer.parseInt(counts.group(3));

        String exemptionSource = Files.readString(
                Paths.get("..", "libnd4j", "include", "graph", "dispatch", "impl", "CoverageExemptions.cpp"),
                StandardCharsets.UTF_8);
        Set<String> exemptKeys = new TreeSet<>();
        Matcher exemptionMatcher = Pattern.compile("\\{\"([^\"]+)\",\\s*CoverageExemptionKind::").matcher(exemptionSource);
        while (exemptionMatcher.find()) {
            exemptKeys.add("declarable/" + exemptionMatcher.group(1));
        }
        assertFalse(exemptKeys.isEmpty(), "CoverageExemptions.cpp parse must not pass vacuously");

        int totalSeen = 0;
        int withRow = 0;
        int exemptSeen = 0;
        int noRowDeclarable = 0;
        int noRowLegacy = 0;
        int noRowLogic = 0;
        List<String> nonExemptNoRowKeys = new ArrayList<>();
        Set<String> seenKeys = new HashSet<>();

        for (String line : report.split("\n")) {
            if (!line.startsWith("COVERAGE_NATIVE ")) continue;
            // Format: COVERAGE_NATIVE <key> <kind> <primary> <cpu> <cuda> <mask|-> <row|->
            String[] fields = line.split(" ");
            assertTrue(fields.length >= 8, "malformed COVERAGE_NATIVE line: " + line);
            String key = fields[1];
            String kind = fields[2];
            String row = fields[7];
            assertTrue(seenKeys.add(key), "duplicate COVERAGE_NATIVE key: " + key);
            totalSeen++;
            boolean hasRow = !"-".equals(row);
            if (exemptKeys.contains(key)) {
                assertFalse(hasRow, "exempt op must not carry a KernelSpec row: " + line);
                exemptSeen++;
            } else if (hasRow) {
                withRow++;
            } else {
                nonExemptNoRowKeys.add(key);
                if ("DECLARABLE".equals(kind)) noRowDeclarable++;
                else if ("LEGACY".equals(kind)) noRowLegacy++;
                else if ("LOGIC".equals(kind)) noRowLogic++;
            }
        }
        assertEquals(denominator, totalSeen, "COVERAGE_NATIVE count must equal COVERAGE_DENOMINATOR");
        assertEquals(exemptKeys.size(), exemptSeen, "every CoverageExemptions.cpp entry must appear in COVERAGE_NATIVE");

        int target = denominator - exemptSeen;
        int nonExemptNoRow = nonExemptNoRowKeys.size();
        assertEquals(target, withRow + nonExemptNoRow);
        double pct = target > 0 ? (100.0 * withRow) / target : 100.0;
        System.out.println(String.format(Locale.ROOT,
                "SPEC_COVERAGE_RATIO covered=%d/%d (%.1f%%) total=%d exempt=%d non_exempt_no_row=%d "
                        + "(declarable=%d, legacy=%d, logic=%d) ratchet_max=%d",
                withRow, target, pct, denominator, exemptSeen, nonExemptNoRow,
                noRowDeclarable, noRowLegacy, noRowLogic, MAX_NON_EXEMPT_NO_ROW));
        assertTrue(nonExemptNoRow <= MAX_NON_EXEMPT_NO_ROW,
                "NO_ROW ratchet regressed: " + nonExemptNoRow + " non-exempt native identities lack a KernelSpec row "
                        + "(max allowed " + MAX_NON_EXEMPT_NO_ROW + "); first 20: "
                        + nonExemptNoRowKeys.subList(0, Math.min(20, nonExemptNoRowKeys.size())));
        assertEquals(0, noRowLegacy, "every legacy identity must carry a KernelSpec row");
    }

    private static boolean observed(JsonNode document, JsonNode cell, String phase) {
        for (JsonNode observation : document.path("observations")) {
            if (!observation.path("lane").asText().equals(cell.path("lane").asText())
                    || !observation.path("identity").asText().equals(cell.path("identity").asText())
                    || !observation.path("dtype").asText().equals(cell.path("dtype").asText())) continue;
            if (observation.path("compiled").asBoolean() || observation.path("executed").asBoolean())
                assertFalse(observation.path("artifact").asText().isEmpty(), "successful artifact evidence needs identity");
            if (observation.path(phase).asBoolean()) return true;
        }
        return false;
    }

    @Test
    public void nativeCoverageExportRoundTripsAndNeverClaimsUnverifiedAdmission() throws IOException {
        // The whole report and its export document (kernelSpecCatalogReport(exportPath)): batch-shared when
        // run_test_batch.sh writes the shared report (SharedCatalogReport FULL and EXPORT), rendered here otherwise.
        // Every check below compares a document with itself or with the report text, never with this JVM's evidence.
        {
            String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL);
            assertFalse(report.contains("COVERAGE_ERROR"), report);
            ObjectMapper mapper = new ObjectMapper();
            JsonNode document = mapper.readTree(SharedCatalogReport.catalogSectionReport(SharedCatalogReport.EXPORT));
            assertEquals(1, document.path("schemaVersion").asInt());
            assertEquals("CENTRAL_TYPED_ADMISSION", document.path("coverageEvidence").asText());
            assertTrue(document.has("buildVerified"));
            assertFalse(document.path("buildVerified").asBoolean(), "a census is not compiler evidence");
            assertTrue(coverageSummaryProblems(report).isEmpty(), report);
            assertEquals(parseLanes(report).size(), document.path("summaries").size());
            Map<String, Set<String>> summaryEmitted = new TreeMap<>();
            Map<String, Set<String>> summaryAdmitted = new TreeMap<>();
            Map<String, Set<String>> summarySuppliedIdentities = new TreeMap<>();
            Map<String, Integer> summarySuppliedCells = new TreeMap<>();
            for (String lane : parseLanes(report)) {
                summaryEmitted.put(lane, new TreeSet<>());
                summaryAdmitted.put(lane, new TreeSet<>());
                summarySuppliedIdentities.put(lane, new TreeSet<>());
                summarySuppliedCells.put(lane, 0);
            }
            for (JsonNode cell : document.path("cells")) {
                assertTrue(cell.has("buildVerified"));
                assertEquals(observed(document, cell, "compiled"), cell.path("buildVerified").asBoolean(),
                        "source generation/admission is not a successful compiler receipt");
                assertEquals(observed(document, cell, "executed"), cell.path("executed").asBoolean(),
                        "execution requires this exact native identity x storage dtype");
                assertEquals(cell.path("executed").asBoolean() ? "PRODUCTION_SUCCESS" : "NOT_OBSERVED",
                        cell.path("executionEvidence").asText());
                assertEquals(observed(document, cell, "generated") || observed(document, cell, "compiled")
                        || observed(document, cell, "executed"), cell.path("emitted").asBoolean());
                // A typed-probe-verified cell reports the verdict its typed walk reached as evidence:
                // CENTRAL_TYPED_ADMISSION (exact typed central walk) or SUPPLY (the lane's typed
                // native-region supply walk). An unverified cell must never claim either.
                String admissionVerdict = cell.path("verdict").asText();
                if (cell.path("typedProbeVerified").asBoolean()) {
                    assertTrue("CENTRAL_TYPED_ADMISSION".equals(admissionVerdict) || "SUPPLY".equals(admissionVerdict),
                            "typed-probe verification is only ever recorded for a CENTRAL_TYPED_ADMISSION or SUPPLY verdict, got "
                                    + admissionVerdict);
                    assertEquals(admissionVerdict, cell.path("admissionEvidence").asText());
                } else {
                    assertEquals("NOT_VERIFIED", cell.path("admissionEvidence").asText());
                }
                // Admission is a verified CENTRAL_TYPED_ADMISSION on the production route and nothing else: a
                // SUPPLY cell carries typedProbeVerified and productionAdmitted (the native-region route) but is
                // never counted in admitted.
                String lane = cell.path("lane").asText();
                String identity = cell.path("identity").asText();
                boolean admitted = cell.path("admitted").asBoolean();
                assertEquals(cell.path("typedProbeVerified").asBoolean() && cell.path("productionAdmitted").asBoolean()
                                && "CENTRAL_TYPED_ADMISSION".equals(admissionVerdict),
                        admitted, "admitted is a verified CENTRAL_TYPED_ADMISSION alone: " + lane + " " + identity
                                + " " + cell.path("dtype").asText() + " " + admissionVerdict);
                if ("SUPPLY".equals(admissionVerdict)) {
                    assertFalse(admitted, "a SUPPLY cell is the native op running as a native region, never admitted: "
                            + lane + " " + identity + " " + cell.path("dtype").asText());
                    assertEquals("NATIVE_SUPPLY", cell.path("route").asText(),
                            "a SUPPLY cell's route is the native supply: " + lane + " " + identity);
                    summarySuppliedIdentities.get(lane).add(identity);
                    summarySuppliedCells.merge(lane, 1, Integer::sum);
                }
                if (admitted) summaryAdmitted.get(lane).add(identity);
                if (cell.path("emitted").asBoolean()) summaryEmitted.get(lane).add(identity);
            }
            Set<String> summaryLanes = new TreeSet<>();
            for (JsonNode summary : document.path("summaries")) {
                String lane = summary.path("lane").asText();
                assertTrue(summaryLanes.add(lane), "duplicate JSON summary: " + lane);
                assertTrue(summaryEmitted.containsKey(lane), "unregistered JSON summary: " + lane);
                assertEquals(document.path("denominator").asInt(), summary.path("nativeOps").asInt());
                assertEquals(summaryEmitted.get(lane).size(), summary.path("centralImplementations").asInt());
                // centralTypedAdmissions counts the identities with an admitted cell and never a supplied one; the
                // supplied identities and cells are stated beside it.
                assertEquals(summaryAdmitted.get(lane).size(), summary.path("centralTypedAdmissions").asInt(),
                        "centralTypedAdmissions is the identities with a CENTRAL_TYPED_ADMISSION cell: " + lane);
                assertEquals(summarySuppliedIdentities.get(lane).size(), summary.path("suppliedIdentities").asInt(),
                        "suppliedIdentities is the identities with a SUPPLY cell, stated apart from the admitted ones: " + lane);
                assertEquals(summarySuppliedCells.get(lane).intValue(), summary.path("supplied").asInt(),
                        "supplied is the SUPPLY cells, stated apart from the admitted ones: " + lane);
            }
            assertEquals(summaryEmitted.keySet(), summaryLanes);
            // The text lines state the same counts as the export: COVERAGE_ADMISSION_SUMMARY's admitted column
            // is the identities with a CENTRAL_TYPED_ADMISSION cell and never a SUPPLY, and COVERAGE_LANE_TOTALS
            // keeps the SUPPLY cells in its own supplied column.
            Map<String, Integer> admissionLineCounts = new TreeMap<>();
            Matcher admissionLines = Pattern.compile("^COVERAGE_ADMISSION_SUMMARY (\\S+) ([0-9]+) ([0-9]+)$",
                    Pattern.MULTILINE).matcher(report);
            while (admissionLines.find()) {
                assertEquals(document.path("denominator").asInt(), Integer.parseInt(admissionLines.group(2)),
                        "COVERAGE_ADMISSION_SUMMARY lost native identities: " + admissionLines.group(1));
                admissionLineCounts.put(admissionLines.group(1), Integer.parseInt(admissionLines.group(3)));
            }
            Map<String, Integer> expectedAdmissionCounts = new TreeMap<>();
            for (Map.Entry<String, Set<String>> admitted : summaryAdmitted.entrySet())
                expectedAdmissionCounts.put(admitted.getKey(), admitted.getValue().size());
            assertEquals(expectedAdmissionCounts, admissionLineCounts,
                    "COVERAGE_ADMISSION_SUMMARY counts the identities with a CENTRAL_TYPED_ADMISSION cell, never a SUPPLY");
            Map<String, Integer> suppliedLineCounts = new TreeMap<>();
            Matcher totalsLines = Pattern.compile(
                    "^COVERAGE_LANE_TOTALS (\\S+) ([0-9]+) ([0-9]+) ([0-9]+) ([0-9]+) ([0-9]+)$",
                    Pattern.MULTILINE).matcher(report);
            while (totalsLines.find()) suppliedLineCounts.put(totalsLines.group(1), Integer.parseInt(totalsLines.group(5)));
            assertEquals(summarySuppliedCells, suppliedLineCounts,
                    "COVERAGE_LANE_TOTALS' supplied column counts the SUPPLY cells");
            assertEquals(document.path("denominator").asInt(), document.path("identities").size());
            assertEquals(document.path("denominator").asInt(), document.path("primaryCount").asInt()
                    + document.path("legacyCount").asInt());
            assertEquals(document, mapper.readTree(mapper.writeValueAsString(document)));
            List<String> problems = nativeCoverageHonestyProblems(document);
            assertTrue(problems.isEmpty(), String.join("\n", problems));
            int textCells = 0;
            for (String line : report.split("\n")) if (line.startsWith("COVERAGE_NATIVE_LANE ")) textCells++;
            assertEquals(textCells, document.path("cells").size(), "JSON and existing report API must expose the same full table");
            // The row sweep's cells: one per COVERAGE line, carrying that line's verdict and cause, the full
            // reason (the line's detail for a declining verdict), the call form COVERAGE_CALL_FORM names, and
            // the operand types of the sample that decided the cell. Every row cell is probed: its dtype is in
            // the row's own mask.
            Map<String, CoverageRow> textRows = new LinkedHashMap<>();
            int textRowLines = 0;
            for (CoverageRow row : parseRows(report)) {
                textRows.put(row.lane + " " + row.row + " " + row.dtype, row);
                textRowLines++;
            }
            assertEquals(textRowLines, textRows.size(), "one COVERAGE line per (lane, row, dtype)");
            Map<String, String> textCallForms = new LinkedHashMap<>();
            for (String line : report.split("\n")) {
                if (!line.startsWith("COVERAGE_CALL_FORM ")) continue;
                String[] fields = line.split(" ", 6);
                textCallForms.put(fields[1] + " " + fields[2] + " " + fields[3],
                        fields[4] + (fields.length > 5 ? " " + fields[5] : ""));
            }
            assertEquals(textRows.size(), document.path("rowCells").size(),
                    "the JSON rowCells and the report's COVERAGE lines must expose the same full row table");
            List<String> rowCellProblems = new ArrayList<>();
            Set<String> rowCellKeys = new HashSet<>();
            for (JsonNode cell : document.path("rowCells")) {
                String key = cell.path("lane").asText() + " " + cell.path("row").asText() + " " + cell.path("dtype").asText();
                if (!rowCellKeys.add(key)) {
                    rowCellProblems.add("duplicate row cell " + key);
                    continue;
                }
                CoverageRow text = textRows.get(key);
                if (text == null) {
                    rowCellProblems.add("row cell without a COVERAGE line " + key);
                    continue;
                }
                String verdict = cell.path("verdict").asText();
                String cause = cell.path("cause").asText();
                if (!text.verdict.equals(verdict))
                    rowCellProblems.add(key + " verdict " + verdict + " but COVERAGE says " + text.verdict);
                if (!text.cause.equals(cause))
                    rowCellProblems.add(key + " cause " + cause + " but COVERAGE says " + text.cause);
                boolean declining = "DECLINE".equals(verdict) || "NATIVE_DEFERRED".equals(verdict)
                        || "DEVICE_BUILD_UNVERIFIED".equals(verdict);
                if (declining && !text.reason.equals(cell.path("reason").asText()))
                    rowCellProblems.add(key + " reason differs from the COVERAGE line's detail");
                String callForm = cell.path("callForm").asText();
                String callFormIArgs = cell.path("callFormIArgs").asText();
                String jsonForm = callForm.isEmpty() ? null : callForm + (callFormIArgs.isEmpty() ? "" : " " + callFormIArgs);
                String textForm = textCallForms.get(key);
                if (textForm == null ? jsonForm != null : !textForm.equals(jsonForm))
                    rowCellProblems.add(key + " call form " + jsonForm + " but COVERAGE_CALL_FORM says " + textForm);
                if (!cell.path("probed").asBoolean())
                    rowCellProblems.add(key + " row cell was not probed (cause " + cause + ")");
                else if (cell.path("probeOutputTypes").asText().isEmpty())
                    rowCellProblems.add(key + " probed row cell exports no probeOutputTypes");
            }
            assertTrue(rowCellProblems.isEmpty(), String.join("\n", rowCellProblems));
            Map<String, Set<String>> refusedBasesByRow = new LinkedHashMap<>();
            for (String line : report.split("\n")) {
                if (!line.startsWith("COVERAGE_BASE_NOT_A_CELL ")) continue;
                String[] fields = line.split(" ", 4);
                if (fields.length >= 3) {
                    refusedBasesByRow.computeIfAbsent(fields[1], ignored -> new LinkedHashSet<>()).add(fields[2]);
                }
            }
            Map<String, Set<String>> expectedBases = new LinkedHashMap<>();
            Map<String, Boolean> hasRow = new LinkedHashMap<>();
            for (JsonNode identity : document.path("identities")) {
                String id = identity.path("identity").asText();
                String rowName = identity.path("row").asText();
                String mask = identity.path("nativeDtypeMask").asText();
                Set<String> bases = new LinkedHashSet<>();
                if (mask.isEmpty()) {
                    bases.add("NONE");
                } else {
                    Collections.addAll(bases, mask.split(","));
                }
                if (!"-".equals(rowName)) {
                    Set<String> refused = refusedBasesByRow.get(rowName);
                    if (refused != null) bases.removeAll(refused);
                }
                expectedBases.put(id, bases);
                hasRow.put(id, !"-".equals(rowName));
            }
            Map<String, Set<String>> actualBases = new LinkedHashMap<>();
            Map<String, Integer> actualCellCounts = new LinkedHashMap<>();
            // Per (lane, identity, base): the key targets the export itself declares. The expected
            // target set is read from the export, never hardcoded in Java (coordinator 2fb810b5).
            Map<String, Set<String>> targetsByBase = new LinkedHashMap<>();
            Set<String> keyedIdentityLanes = new HashSet<>();
            Set<String> seenCellKeys = new HashSet<>();
            for (JsonNode cell : document.path("cells")) {
                String lane = cell.path("lane").asText();
                String id = cell.path("identity").asText();
                String dtype = cell.path("dtype").asText();
                String baseDtype = cell.path("baseDtype").asText();
                String targetDtype = cell.path("targetDtype").asText();
                assertTrue(seenCellKeys.add(lane + " " + id + " " + dtype),
                        "duplicate exported identity cell: " + lane + " " + id + " " + dtype);
                if ("-".equals(targetDtype)) {
                    assertEquals(baseDtype, dtype,
                            "unkeyed identity cell dtype must match baseDtype for " + lane + "/" + id);
                } else {
                    assertEquals(baseDtype + ">" + targetDtype, dtype,
                            "keyed identity cell dtype must match baseDtype>targetDtype for " + lane + "/" + id);
                    keyedIdentityLanes.add(lane + " " + id);
                    targetsByBase.computeIfAbsent(lane + " " + id + " " + baseDtype, ignored -> new LinkedHashSet<>())
                            .add(targetDtype);
                }
                String key = lane + " " + id;
                actualCellCounts.merge(key, 1, Integer::sum);
                actualBases.computeIfAbsent(key, ignored -> new LinkedHashSet<>()).add(baseDtype);
            }
            for (String lane : parseLanes(report)) {
                for (Map.Entry<String, Set<String>> identity : expectedBases.entrySet()) {
                    String id = identity.getKey();
                    String key = lane + " " + id;
                    Set<String> observedBases = actualBases.getOrDefault(key, Collections.emptySet());
                    assertEquals(identity.getValue(), observedBases,
                            "an identity's non-refused base dtypes must not disappear for " + lane + "/" + id);
                    if (!Boolean.TRUE.equals(hasRow.get(id)) || !keyedIdentityLanes.contains(key)) {
                        assertEquals(identity.getValue().size(), actualCellCounts.getOrDefault(key, 0),
                                "an unkeyed identity must emit one cell per native dtype for " + lane + "/" + id);
                    } else {
                        // A keyed identity: every non-refused base within each domain (string vs
                        // numeric/BOOL — cast splits cleanly between string-to-string and
                        // numeric/BOOL-to-numeric/BOOL per cast.cpp:127) must carry the SAME
                        // key-target set, read from the export. A base missing one of its targets
                        // (e.g. 3 of 4 floats or 2 of 3 string encodings) fails.
                        Set<String> numericRef = null;
                        String numericRefBase = null;
                        Set<String> stringRef = null;
                        String stringRefBase = null;
                        for (String base : identity.getValue()) {
                            Set<String> targets = targetsByBase.get(key + " " + base);
                            assertTrue(targets != null && !targets.isEmpty(),
                                    "a keyed identity base with no target cell must not disappear for " + key + "/" + base);
                            boolean isStringBase = "UTF8".equals(base) || "UTF16".equals(base) || "UTF32".equals(base);
                            if (isStringBase) {
                                if (stringRef == null) {
                                    stringRef = targets;
                                    stringRefBase = base;
                                } else {
                                    assertEquals(stringRef, targets, "keyed identity " + key + " base " + base
                                            + " carries key targets " + targets + " but base " + stringRefBase
                                            + " carries " + stringRef);
                                }
                            } else {
                                if (numericRef == null) {
                                    numericRef = targets;
                                    numericRefBase = base;
                                } else {
                                    assertEquals(numericRef, targets, "keyed identity " + key + " base " + base
                                            + " carries key targets " + targets + " but base " + numericRefBase
                                            + " carries " + numericRef);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    @Test
    public void nativeCoverageHonestyCheckRejectsFabricatedAdmissionAndExecution() throws IOException {
        JsonNode fabricated = new ObjectMapper().readTree("{\"cells\":[{\"lane\":\"fake\",\"identity\":\"declarable/abs\","
                + "\"dtype\":\"F32\",\"declared\":true,\"admitted\":true,\"productionAdmitted\":false,"
                + "\"executed\":true,\"executionEvidence\":\"NOT_OBSERVED\",\"verdict\":\"CENTRAL_TYPED_ADMISSION\"}]}");
        List<String> problems = nativeCoverageHonestyProblems(fabricated);
        assertEquals(2, problems.size(), "a report-only CENTRAL_TYPED_ADMISSION or compile flag is not proof");

        // A SUPPLY cell counted in admitted is a fabricated admission: the native op running as a native region
        // is reported by its verdict, never admitted.
        String supplyCell = "{\"cells\":[{\"lane\":\"fake\",\"identity\":\"declarable/abs\",\"dtype\":\"F32\","
                + "\"declared\":true,\"admitted\":%s,\"productionAdmitted\":true,\"executed\":false,"
                + "\"executionEvidence\":\"NOT_OBSERVED\",\"verdict\":\"SUPPLY\"}]}";
        assertEquals(Collections.singletonList("SUPPLY counted as admitted fake declarable/abs F32"),
                nativeCoverageHonestyProblems(new ObjectMapper().readTree(String.format(supplyCell, "true"))));
        assertEquals(Collections.emptyList(),
                nativeCoverageHonestyProblems(new ObjectMapper().readTree(String.format(supplyCell, "false"))));
    }

    /**
     * ADR-0141 op-coverage probe honesty. The native census must:
     *   1. Probe each operand at the dtype native requires there: positions no
     *      KExpr signature constrains take the row's own OpDescriptor legality
     *      (gather's index operand probes at an integral dtype, not the swept
     *      data dtype). Every probed cell exports the operand types of the
     *      sample that decided it as probeInputTypes/probeOutputTypes; a
     *      declared cell decided before any sample (ROW_DTYPE_MASK) exports none.
     *   2. Decide every admitted cell by the complete typed central program
     *      walk over the registered lane tables. No per-backend op probe may
     *      implement a second admission/emission authority. Actual generation,
     *      compiler success and execution are separate production observations.
     *   3. Admit triton's declarable/gather F32 cell once the triton lane is
     *      registered (it is only reachable with an integral index probe).
     *   4. Report a device-coupled build (NNAPI's buildModel queries the live
     *      ANeuralNetworksModel runtime) as DEVICE_BUILD_UNVERIFIED, carried
     *      through export unless production admission itself declines.
     *   5. Export typedProbeVerified on every cell, so "probe never reached"
     *      (false) is distinguishable from "probe ran" (true); every admitted
     *      cell has it true.
     */
    @Test
    public void coverageProbesBindHonestOperandTypesAndNeverReportProbeMissing() throws IOException {
        // The whole report and its export document: batch-shared (SharedCatalogReport FULL and EXPORT) when
        // run_test_batch.sh writes the shared report, rendered here otherwise. Every check reads that document alone.
        {
            String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL);
            assertFalse(report.contains("COVERAGE_ERROR"), report);
            ObjectMapper mapper = new ObjectMapper();
            JsonNode document = mapper.readTree(SharedCatalogReport.catalogSectionReport(SharedCatalogReport.EXPORT));

            List<String> probeMissingCells = new ArrayList<>();
            List<String> typedProbeGapCells = new ArrayList<>();
            List<String> admissionBuildMismatchCells = new ArrayList<>();
            List<String> missingProbeTypeCells = new ArrayList<>();
            List<String> productionAdmittedWithoutAdmissionVerdictCells = new ArrayList<>();
            boolean sawTritonGatherF32Admitted = false;
            List<String> integralDtypes = Arrays.asList("I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64");
            // Per lane, did any cell reach admitted=true with
            // typedProbeVerified=true? Read from the exported field directly,
            // so a bug that mislabels or always-false's the field is caught
            // too, not just a bug in the admission math.
            Map<String, Boolean> laneHasVerifiedAdmittedCell = new LinkedHashMap<>();

            for (JsonNode cell : document.path("cells")) {
                String lane = cell.path("lane").asText();
                String identity = cell.path("identity").asText();
                String dtype = cell.path("dtype").asText();
                String cause = cell.path("cause").asText();
                String verdict = cell.path("verdict").asText();
                boolean admitted = cell.path("admitted").asBoolean();
                boolean productionAdmitted = cell.path("productionAdmitted").asBoolean();
                boolean typedProbeVerified = cell.path("typedProbeVerified").asBoolean();
                String key = lane + " " + identity + " " + dtype;

                laneHasVerifiedAdmittedCell.putIfAbsent(lane, false);
                if (admitted && typedProbeVerified) {
                    laneHasVerifiedAdmittedCell.put(lane, true);
                }

                if (!cause.isEmpty() && cause.startsWith("PROBE_MISSING")) {
                    probeMissingCells.add(key + " cause=" + cause);
                }
                if (!cause.isEmpty() && cause.startsWith("TYPED_PROBE_GAP")) {
                    typedProbeGapCells.add(key + " cause=" + cause);
                }
                if (!cause.isEmpty() && cause.startsWith("ADMISSION_BUILD_MISMATCH")) {
                    admissionBuildMismatchCells.add(key + " cause=" + cause);
                }

                // probeInputTypes/probeOutputTypes are the operand types of the sample that decided the
                // cell (KernelLaneCoverage.cpp's CachedCoverageCell::probe). A probed cell exports them. A
                // declared cell is unprobed only when it was decided before any sample existed, which for
                // a declared cell is a dtype outside the row's mask (ROW_DTYPE_MASK; a PROBE_MISSING cause
                // fails above), and an unprobed cell exports no types: no probe asked anything.
                if (!cell.has("probed")) {
                    missingProbeTypeCells.add(key + " (no probed field)");
                } else if (cell.path("probed").asBoolean()) {
                    if (cell.path("probeOutputTypes").asText().isEmpty())
                        missingProbeTypeCells.add(key + " (probed, no probeOutputTypes)");
                } else {
                    if (!cell.path("probeInputTypes").asText().isEmpty() || !cell.path("probeOutputTypes").asText().isEmpty())
                        missingProbeTypeCells.add(key + " (unprobed, yet exports probe types)");
                    if (cell.path("declared").asBoolean() && !"ROW_DTYPE_MASK".equals(cause) && !cause.startsWith("PROBE_MISSING"))
                        missingProbeTypeCells.add(key + " (declared and unprobed, cause=" + cause + ")");
                }

                // One central probe answers every registered lane
                // (KernelLaneCoverage.cpp's engineLaneCoverage): the production
                // route is set only on its CENTRAL_TYPED_ADMISSION and
                // native-region SUPPLY paths (productionAdmitted is that route,
                // not admission: a SUPPLY cell is never admitted), so on any lane
                // a cell on the production route carries one of those two verdicts.
                if (productionAdmitted && !servesCell(verdict)) {
                    productionAdmittedWithoutAdmissionVerdictCells.add(key + " verdict=" + verdict + " cause=" + cause);
                }

                if ("triton".equals(lane) && "declarable/gather".equals(identity) && "F32".equals(dtype)
                        && admitted) {
                    sawTritonGatherF32Admitted = true;
                    String probeInputTypes = cell.path("probeInputTypes").asText();
                    String[] parts = probeInputTypes.split(",");
                    assertTrue(parts.length >= 2,
                            "gather's probe must bind both the data and index operands: " + probeInputTypes);
                    assertTrue(integralDtypes.contains(parts[1]),
                            "gather's index operand (position 1) must probe at an integral dtype honoring "
                                    + "native's ALL_INTS contract, got " + parts[1] + " from " + probeInputTypes);
                }
            }

            assertTrue(probeMissingCells.isEmpty(),
                    "every central program walk needs its actual named admission reason, not a missing "
                            + "probe/device binding placeholder: " + probeMissingCells);
            assertTrue(typedProbeGapCells.isEmpty(),
                    "TYPED_PROBE_GAP is obsolete: all lanes use the same registered central program walk: "
                            + typedProbeGapCells);
            assertTrue(admissionBuildMismatchCells.isEmpty(),
                    "ADMISSION_BUILD_MISMATCH means production admission (canResolveSlot) said yes but the "
                            + "lane's own real build step (the same function compileSegment/executeSegment "
                            + "would call next) failed -- a genuine ADR-0141 bug that must be fixed, not "
                            + "hidden; every offending cell: " + admissionBuildMismatchCells);
            assertTrue(missingProbeTypeCells.isEmpty(),
                    "every probed cell must export its deciding sample's probeOutputTypes and every unprobed cell "
                            + "none, and a declared cell is unprobed only for ROW_DTYPE_MASK "
                            + "(formatKernelLaneCoverageReport's exportedCells block): " + missingProbeTypeCells);
            assertTrue(productionAdmittedWithoutAdmissionVerdictCells.isEmpty(),
                    "on every lane a cell on the production route (productionAdmitted) must carry the central "
                            + "probe's CENTRAL_TYPED_ADMISSION verdict or the native-region SUPPLY verdict (reported, "
                            + "never admitted), never DECLINE, NATIVE_DEFERRED or "
                            + "DEVICE_BUILD_UNVERIFIED: " + productionAdmittedWithoutAdmissionVerdictCells);

            List<String> lanesNeverVerified = new ArrayList<>();
            for (Map.Entry<String, Boolean> entry : laneHasVerifiedAdmittedCell.entrySet()) {
                if (!entry.getValue()) lanesNeverVerified.add(entry.getKey());
            }
            assertTrue(lanesNeverVerified.isEmpty(),
                    "every lane present in the coverage artifact must have at least one admitted cell "
                            + "(CENTRAL_TYPED_ADMISSION; a SUPPLY is never admitted) with "
                            + "typedProbeVerified=true -- real evidence that lane's registered build probe "
                            + "actually ran and the row survived production admission, not merely that the "
                            + "row was declared or wired to a dead dispatch path: " + lanesNeverVerified);

            if (parseLanes(report).contains("triton")) {
                assertTrue(sawTritonGatherF32Admitted,
                        "expected triton to admit declarable/gather at F32 with an integral index operand "
                                + "once kernelCoverageProbeInputTypes stops binding the index operand to the "
                                + "swept data dtype: " + report);
            }
        }
    }

}
