/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * What the CPU-MLIR, Hexagon, Vulkan and Level Zero lane tables state, held to what those lanes run
 * (ADR-0184: a lane implements every primitive, admission is the build, and a table says what runs).
 *
 * <p>Every case reads the native catalog reports ({@code kernelSpecCatalogInventoryReport()},
 * its consistency, coverage and device-type legalization sections, {@code kernelSpecPrimitiveDeclarationReport()}) of the artifact
 * under test: a lane this artifact does not register is skipped by name, never counted as passing.
 *
 * <ul>
 *   <li><b>PAD</b> ({@code TensorOp::PAD}): the padding statement a lane that EXPANDs REDUCE over a
 *       last-axis extent that is not a power of two asks for (KernelTemplates.h's admitGeometry).
 *       Every lane that lowers the per-position tensor tables EMITs it -- {@code kexprPad}
 *       (CpuKernelExprLane.cpp, feeding cpu_mlir and hexagon) and {@code vulkanTensorPad}
 *       (SpirvSimtLane.h, feeding vulkan and levelzero) -- so a sum over such an extent is lowered by
 *       the lane, never declined for want of the token. {@link #padWitnessRowMatchesNativeOnEveryLane}
 *       runs the primitive's isolation row on each lane; {@link CpuLaneContractAndPadParityTest} runs
 *       real graphs on the CPU lane.</li>
 *   <li><b>CONTRACT</b>: the cpu_mlir and hexagon tables EXPAND it. A per-position lane's CONTRACT
 *       statement is used only for a TILED_DOT contraction whose geometry (POSITION_VECTORS) and rounding
 *       tuple the lane declares; the CPU lane declares neither and its SERIAL_FMA contraction always
 *       expands, so a statement there would be dead text. The shared streamed contraction template folds
 *       every K position from the lane's own CHUNK / LOOP / MUL / ADD / FMA tokens in native's ascending
 *       order. The Vulkan table keeps its {@code spirv.Dot} statement (POSITION_VECTORS).</li>
 *   <li><b>Index region</b> ({@code LANE_INDEX_REGION_DECLARATION}): a lane declares
 *       {@code LaneTableTraits::indexRegionTypes} only for the position region of an <em>expanded</em>
 *       OFFSET or BELOW (RowDispatchTemplates.h's erasedIndexRegionMismatch). cpu_mlir, hexagon, vulkan
 *       and levelzero EMIT both tokens, so each must declare nothing; a declaration there is the
 *       "declares index region types but expands neither OFFSET nor BELOW" catalog issue.</li>
 *   <li><b>64-bit integers on a device without shaderInt64</b>: the Vulkan engine declares
 *       {@code TypeLegalization::INT64_WORD_PAIR}, built by {@code VulkanWideIntegerPass} (exact 32-bit
 *       word-pair arithmetic), so the 13 rows whose POSITIONS registers are 64-bit admit on the mali,
 *       adreno and moltenvk canonical profiles and no cell declines for missing INT64.</li>
 * </ul>
 */
@Tag("dsp")
public class KernelSpecLaneTableCoherenceTest {

    private static final String CPU_MLIR = "cpu_mlir";
    private static final String HEXAGON = "hexagon";
    private static final String VULKAN = "vulkan";
    private static final String LEVEL_ZERO = "levelzero";

    /** The lanes whose tensor tables lower PAD: cpu_mlir and hexagon share the CPU tables, vulkan and levelzero the SPIR-V ones. */
    private static final List<String> PAD_LANES = Arrays.asList(CPU_MLIR, HEXAGON, VULKAN, LEVEL_ZERO);

    /** The lanes whose tables EMIT OFFSET and BELOW, and so enter no expanded index region. */
    private static final List<String> EMITTING_POSITION_LANES = PAD_LANES;

    private static final String DESKTOP_TIER = "vulkan:desktop";
    /** The canonical Vulkan profiles that report no shaderInt64 (DeviceProfile.cpp's canonicalProfiles(kEngineVulkan)). */
    private static final List<String> MOBILE_TIERS = Arrays.asList("vulkan:mali", "vulkan:adreno", "vulkan:moltenvk");

    /**
     * The rows whose lowering holds 64-bit position registers (TensorOp::POSITIONS, which the Vulkan table
     * REQUIREs INT64 for): the index reductions, the three long-valued reductions, and the sampler rows.
     * Legacy rows are named {@code <family>/<functor>} (KernelSpecOpTable.cpp's legacyRow).
     */
    private static final List<String> POSITIONS_ROWS = Arrays.asList(
            "argmax", "argmin", "argamax", "argamin",
            "indexreduce/FirstIndex", "indexreduce/LastIndex",
            "reduce_long/CountNonZero", "reduce_long/CountZero", "reduce_long/MatchCondition",
            "sampling_penalties", "token_sample", "typical_p_filter", "xtc_filter");

    private static final Pattern TABLE_LANES = Pattern.compile("^COVERAGE_TABLE_LANES (.*)$", Pattern.MULTILINE);
    /** "COVERAGE_TENSOR_OP <lane> <TensorOp> TRANSLATED|COMPOSED|NOT_TRANSLATED|... <dtypes|ALL|NONE>". */
    private static final Pattern TENSOR_OP =
            Pattern.compile("^COVERAGE_TENSOR_OP (\\S+) (\\S+) (\\S+)(?: (.*))?$", Pattern.MULTILINE);
    /** "COVERAGE_EXPECTED <row> <dtype>": every (row, dtype) cell this artifact's registry declares. */
    private static final Pattern COVERAGE_EXPECTED =
            Pattern.compile("^COVERAGE_EXPECTED (\\S+) (\\S+)$", Pattern.MULTILINE);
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
    /** One catalog issue of kind LANE_INDEX_REGION_DECLARATION ("  [KIND] (catalog): lane '<engine>' <why>"). */
    private static final Pattern INDEX_REGION_ISSUE =
            Pattern.compile("^\\s*\\[LANE_INDEX_REGION_DECLARATION\\] .*$", Pattern.MULTILINE);
    private static final Pattern TRANSIENT_PROBE_LINE =
            Pattern.compile("^PRIMITIVE_TRANSIENT_PROBE (EXPR|TENSOR) (\\S+) (\\S+) (\\S+)$", Pattern.MULTILINE);

    // The inventory and the coverage census are facts of the compiled artifact, the same under every case;
    // the census is the expensive one, so each is read once per JVM.
    private static volatile String inventory;
    private static volatile String catalogReport;

    private static String catalogInventory() {
        String report = inventory;
        if (report == null) {
            report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY);
            assertTrue(report != null && !report.isEmpty(), "kernelSpecCatalogInventoryReport() returned nothing");
            // The native entry reports its own failure as text; without this it reads as a missing line.
            assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"), report);
            inventory = report;
        }
        return report;
    }

    private static String catalogReport() {
        String report = catalogReport;
        if (report == null) {
            // The catalog issues (LANE_INDEX_REGION_DECLARATION), the coverage census (COVERAGE_TABLE_LANES,
            // COVERAGE_EXPECTED, COVERAGE_PROFILE) and the DEVICE_TYPE_LEGALIZATION rows: every line read below.
            // The consistency and coverage sections are batch-shared when two or more consumer classes run
            // (SharedCatalogReport, ADR-0202 Decision 6); the legalization report is cheap and stays local.
            report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.CONSISTENCY) + "\n"
                    + SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE) + "\n"
                    + Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
            assertTrue(!report.trim().isEmpty(), "the catalog section reports returned nothing");
            catalogReport = report;
        }
        return report;
    }

    // ------------------------------------------------------------------------------------------
    // Report grammar
    // ------------------------------------------------------------------------------------------

    /** One COVERAGE_PROFILE cell of one device. */
    private static final class Cell {
        final String row;
        final String dtype;
        final String verdict;
        final String cause;
        final String reason;

        Cell(String row, String dtype, String verdict, String cause, String reason) {
            this.row = row;
            this.dtype = dtype;
            this.verdict = verdict;
            this.cause = cause;
            this.reason = reason;
        }

        boolean admitted() {
            return "CENTRAL_TYPED_ADMISSION".equals(verdict);
        }

        String describe() {
            return row + " " + dtype + " " + verdict + (cause.isEmpty() ? "" : " " + cause)
                    + (reason.isEmpty() ? "" : " " + reason);
        }
    }

    /** The lanes that registered tables: the inventory's {@code COVERAGE_TABLE_LANES <engine>,...} line. */
    private static List<String> tableLanes(String report) {
        Matcher m = TABLE_LANES.matcher(report);
        assertTrue(m.find(), "no COVERAGE_TABLE_LANES line in the catalog report");
        String list = m.group(1).trim();
        return list.isEmpty() ? new ArrayList<String>() : Arrays.asList(list.split(","));
    }

    /** "<lane> <TensorOp>" -> the table's state for that token (TRANSLATED is an EMIT, COMPOSED an EXPAND). */
    private static Map<String, String> tensorOpStates(String report) {
        Map<String, String> states = new LinkedHashMap<>();
        Matcher m = TENSOR_OP.matcher(report);
        while (m.find()) {
            states.put(m.group(1) + " " + m.group(2), m.group(3));
        }
        return states;
    }

    /** One engine's cells per device id, from its COVERAGE_PROFILE lines. */
    private static Map<String, List<Cell>> profileCells(String report, String engine) {
        Map<String, List<Cell>> byDevice = new LinkedHashMap<>();
        Matcher m = COVERAGE_PROFILE_ROW.matcher(report);
        while (m.find()) {
            if (!engine.equals(m.group(1))) continue;
            Cell cell = new Cell(m.group(3), m.group(4), m.group(5), m.group(6) == null ? "" : m.group(6),
                    m.group(7) == null ? "" : m.group(7));
            List<Cell> cells = byDevice.get(m.group(2));
            if (cells == null) {
                cells = new ArrayList<>();
                byDevice.put(m.group(2), cells);
            }
            cells.add(cell);
        }
        return byDevice;
    }

    /** One engine's device id -> {legalizes, admits}, each a comma list, from its DEVICE_TYPE_LEGALIZATION rows. */
    private static Map<String, String[]> deviceTypeLegalizations(String report, String engine) {
        Map<String, String[]> byDevice = new LinkedHashMap<>();
        Matcher m = DEVICE_TYPE_LEGALIZATION_ROW.matcher(report);
        while (m.find()) {
            if (engine.equals(m.group(1))) byDevice.put(m.group(2), new String[] {m.group(3), m.group(4)});
        }
        return byDevice;
    }

    /** The rows the artifact's registry declares: the {@code COVERAGE_EXPECTED} manifest. */
    private static Set<String> expectedRows(String report) {
        Set<String> rows = new LinkedHashSet<>();
        Matcher m = COVERAGE_EXPECTED.matcher(report);
        while (m.find()) {
            rows.add(m.group(1));
        }
        return rows;
    }

    private static boolean csvContains(String csv, String item) {
        return Arrays.asList(csv.split(",")).contains(item);
    }

    private static int admittedCells(List<Cell> cells, String row) {
        int admitted = 0;
        if (cells == null) return admitted;
        for (Cell cell : cells) {
            if (row.equals(cell.row) && cell.admitted()) admitted++;
        }
        return admitted;
    }

    private static void assumeLane(String lane, String report, String why) {
        List<String> registered = tableLanes(report);
        assumeTrue(registered.contains(lane), "the '" + lane + "' lane is not registered by this artifact (" + why
                + "); it registers " + registered);
    }

    // ------------------------------------------------------------------------------------------
    // W7: PAD
    // ------------------------------------------------------------------------------------------

    /**
     * PAD is EMIT on every lane that shares the per-position tensor tables. It is the one optional TensorOp
     * token (TensorLaneTable::seal): a lane that REJECTs it declines, whenever it EXPANDs REDUCE, every
     * reduction whose presented last-axis extent is not a power of two.
     */
    @Test
    public void padIsEmittedOnEveryLaneThatSharesTheKernelSpecTensorTables() {
        String report = catalogInventory();
        List<String> registered = tableLanes(report);
        Map<String, String> states = tensorOpStates(report);
        List<String> checked = new ArrayList<>();
        List<String> notEmitted = new ArrayList<>();
        for (String lane : PAD_LANES) {
            if (!registered.contains(lane)) continue;
            checked.add(lane);
            String state = states.get(lane + " PAD");
            if (!"TRANSLATED".equals(state)) notEmitted.add(lane + " PAD is " + state);
        }
        assumeTrue(!checked.isEmpty(), "none of " + PAD_LANES + " registers lane tables in this artifact "
                + "(it registers " + registered + ")");
        assertTrue(notEmitted.isEmpty(), "every lane that lowers the tensor tables must EMIT PAD (the checked "
                + "lanes were " + checked + "): " + notEmitted);
    }

    /**
     * The primitive's own isolation row (a SUM reduction over a rank-1 sample of 6 elements that an expanded
     * REDUCE pads to 8, TransientElementwiseRow.cpp's PAD_REDUCE) built on each lane and compared with native.
     * A lane that declines it for want of the padding statement, or builds a different value, fails; a host
     * that cannot run the lane at all skips it by name.
     */
    @Test
    public void padWitnessRowMatchesNativeOnEveryLane() {
        Matcher declared = TRANSIENT_PROBE_LINE.matcher(Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport());
        List<String> labels = new ArrayList<>();
        while (declared.find()) {
            if ("TENSOR".equals(declared.group(1)) && "PAD".equals(declared.group(2))) labels.add(declared.group(3));
        }
        assertFalse(labels.isEmpty(), "kernelSpecPrimitiveDeclarationReport() declares no PRIMITIVE_TRANSIENT_PROBE "
                + "isolation row for TensorOp::PAD: the primitive would go unwitnessed on every lane");

        String engineText = Nd4j.getNativeOps().kernelSpecPrimitiveProbeEngines();
        List<String> engines = new ArrayList<>();
        if (engineText != null) {
            for (String engine : engineText.split("\n")) {
                if (!engine.isEmpty()) engines.add(engine);
            }
        }

        List<String> failures = new ArrayList<>();
        List<String> probedLanes = new ArrayList<>();
        List<String> matchedLanes = new ArrayList<>();
        for (String lane : PAD_LANES) {
            if (!engines.contains(lane)) continue;
            boolean verdictSeen = false;
            boolean matched = false;
            Map<String, String> unmatched = new LinkedHashMap<>();
            for (String label : labels) {
                String verdict = Nd4j.getNativeOps().kernelSpecPrimitiveLaneProbe(lane, "TENSOR", "PAD", label);
                if (verdict == null || verdict.startsWith("NOT_RUN:no-such-cell")) continue;
                // A host that cannot run the lane at all says so; that is no verdict on PAD either way.
                if (verdict.startsWith("DECLINED:lane-not-available-on-this-host")) continue;
                verdictSeen = true;
                if (verdict.startsWith("MATCH")) {
                    matched = true;
                } else {
                    unmatched.put(label, verdict);
                }
            }
            if (!verdictSeen) continue;
            probedLanes.add(lane);
            if (matched) matchedLanes.add(lane);
            for (Map.Entry<String, String> entry : unmatched.entrySet()) {
                // Next to a dtype that matched native (so the padding statement works), a decline that names some
                // other reason is the lane's own: a storage type it does not carry. Everything else -- a decline
                // that names PAD, a mismatch, a throw, or no match anywhere -- is a lane that does not run PAD.
                boolean otherNamedDecline = entry.getValue().startsWith("DECLINED:") && !entry.getValue().contains("PAD");
                if (matched && otherNamedDecline) continue;
                failures.add(lane + "/TENSOR/PAD/" + entry.getKey() + ": " + entry.getValue());
            }
        }
        assumeTrue(!probedLanes.isEmpty(), "none of " + PAD_LANES + " can run the PAD isolation row in this "
                + "artifact (probe engines: " + engines + ")");
        assertTrue(failures.isEmpty(), "the PAD isolation row does not match native on every lane that runs it: "
                + failures + " (lanes that matched: " + matchedLanes + ")");
    }

    // ------------------------------------------------------------------------------------------
    // W5: the CPU contraction is a stated EXPAND
    // ------------------------------------------------------------------------------------------

    /**
     * The CPU tables EXPAND CONTRACT (a COMPOSED token): the shared streamed contraction template folds the K
     * positions from the lane's CHUNK / LOOP / MUL / ADD / FMA tokens in native's ascending order. The Vulkan
     * table keeps its short-vector dot statement, a live EMIT for the POSITION_VECTORS geometry it declares.
     */
    @Test
    public void cpuContractionIsExpandedAndTheVulkanContractionIsAStatement() {
        String report = catalogInventory();
        List<String> registered = tableLanes(report);
        Map<String, String> states = tensorOpStates(report);
        boolean any = false;
        for (String lane : Arrays.asList(CPU_MLIR, HEXAGON)) {
            if (!registered.contains(lane)) continue;
            any = true;
            assertEquals("COMPOSED", states.get(lane + " CONTRACT"), lane + ": the shared CPU tables EXPAND CONTRACT. "
                    + "A CONTRACT statement there is unreachable (the lane declares no POSITION_VECTORS geometry and "
                    + "a SERIAL_FMA contraction always expands), so its tuples would be declared and never used");
        }
        if (registered.contains(VULKAN)) {
            any = true;
            assertEquals("TRANSLATED", states.get(VULKAN + " CONTRACT"), "vulkan: the SPIR-V tables EMIT CONTRACT "
                    + "(vulkanTensorContract, the spirv.Dot tile)");
        }
        assumeTrue(any, "none of " + CPU_MLIR + ", " + HEXAGON + ", " + VULKAN + " registers lane tables in this "
                + "artifact (it registers " + registered + ")");
    }

    // ------------------------------------------------------------------------------------------
    // W6: index-region declarations
    // ------------------------------------------------------------------------------------------

    /**
     * Every registered lane's index-region declaration equals what its tables use. The four lanes whose tables
     * EMIT OFFSET and BELOW never enter the expanded position region, so the declaration that agrees with the
     * lane is the empty one: adding {@code withIndexRegionTypes(...)} to cpu_mlir, hexagon, vulkan or levelzero
     * is the defect {@code LANE_INDEX_REGION_DECLARATION} reports ("declares index region types but expands
     * neither OFFSET nor BELOW").
     */
    @Test
    public void noLaneDeclaresAnIndexRegionItsTablesDoNotEnter() {
        // Every registered lane, whichever it is: the catalog gate compares each declaration with the lane's own bindTypes.
        List<String> issues = new ArrayList<>();
        Matcher m = INDEX_REGION_ISSUE.matcher(catalogReport());
        while (m.find()) {
            issues.add(m.group().trim());
        }
        assertTrue(issues.isEmpty(), "a lane's declared index region types differ from what its tables use: " + issues);

        // The four lanes this work covers: OFFSET and BELOW are EMITs there, so the gate's only correct declaration
        // is the empty one. A lane this artifact does not register has nothing to state.
        String inventoryReport = catalogInventory();
        List<String> registered = tableLanes(inventoryReport);
        Map<String, String> states = tensorOpStates(inventoryReport);
        for (String lane : EMITTING_POSITION_LANES) {
            if (!registered.contains(lane)) continue;
            assertEquals("TRANSLATED", states.get(lane + " OFFSET"), lane + ": OFFSET is an EMIT, so the lane never "
                    + "expands it into the position region and must declare no index region type");
            assertEquals("TRANSLATED", states.get(lane + " BELOW"), lane + ": BELOW is an EMIT, so the lane never "
                    + "expands it into the position region and must declare no index region type");
        }
    }

    // ------------------------------------------------------------------------------------------
    // W8: 64-bit integers on a device without shaderInt64
    // ------------------------------------------------------------------------------------------

    /**
     * The ACL and NNAPI lanes hold no INT64 tensor at all (AclLaneMetadata.h / NnapiLaneMetadata.h holdsInputs and
     * their withIndexRegionTypes({INT32})), so an INT64-id index read (a gather over 64-bit ids) declines on them:
     * every gather-family COVERAGE_PROFILE cell of either lane at INT64 is a DECLINE with a stated cause, never a
     * CENTRAL_TYPED_ADMISSION, and no saturating or truncating narrow stands behind it (the NNAPI backend's
     * INT64_TO_INT32 boundary was provably dead and is gone). The census runs on every host the mobile lanes'
     * profiles register on; a host without their cells has nothing to state.
     */
    @Test
    public void mobileLanesDeclineEveryInt64GatherCell() {
        String report = catalogReport();
        boolean any = false;
        for (String engine : Arrays.asList("acl", "nnapi")) {
            Map<String, List<Cell>> byDevice = profileCells(report, engine);
            if (byDevice.isEmpty()) continue;
            any = true;
            for (Map.Entry<String, List<Cell>> device : byDevice.entrySet()) {
                for (Cell cell : device.getValue()) {
                    if (!cell.dtype.equals("INT64")) continue;
                    if (!cell.row.contains("gather") && !cell.row.contains("embedding_lookup")
                            && !cell.row.contains("pull_rows")) continue;
                    assertFalse(cell.admitted(), engine + " device " + device.getKey() + " admits an INT64 gather cell "
                            + cell.describe() + ": the lane holds no INT64 tensor and its index region is INT32-only");
                    assertFalse(cell.verdict.equals("SUPPLY"), engine + " device " + device.getKey()
                            + " supplies an INT64 gather cell " + cell.describe() + ": a delegation lane supplies nothing");
                }
            }
        }
        assumeTrue(any, "the mobile lanes printed no coverage cells in this artifact");
    }

    /**
     * The Vulkan engine declares INT64_WORD_PAIR, so a device without shaderInt64 admits INT64 / UINT64 through the
     * lowering's exact word-pair arithmetic: the mali, adreno and moltenvk canonical profiles list the legalization
     * and the two types it admits, and the desktop profile (shaderInt64 in hardware) legalizes nothing for INT64.
     */
    @Test
    public void mobileVulkanProfilesLegalizeInt64ThroughTheWordPair() {
        String report = catalogReport();
        assumeLane(VULKAN, report, "only a Vulkan chip build registers it");
        Map<String, String[]> legalizations = deviceTypeLegalizations(report, VULKAN);
        for (String tier : MOBILE_TIERS) {
            String[] row = legalizations.get(tier);
            assertNotNull(row, tier + " has no shaderInt64: the engine's INT64_WORD_PAIR legalization must apply to it "
                    + "and print a DEVICE_TYPE_LEGALIZATION row:\n" + linesStartingWith(report, "DEVICE_TYPE_LEGALIZATION"));
            assertTrue(csvContains(row[0], "INT64_WORD_PAIR"), tier + " legalizes [" + row[0] + "]");
            assertTrue(csvContains(row[1], "INT64"), tier + " admits [" + row[1] + "]: INT64 is admitted by the word pair");
            assertTrue(csvContains(row[1], "UINT64"), tier + " admits [" + row[1] + "]: UINT64 is admitted by the word pair");
        }
        String[] hardware = legalizations.get(DESKTOP_TIER);
        if (hardware != null) {
            assertFalse(csvContains(hardware[0], "INT64_WORD_PAIR"), DESKTOP_TIER
                    + " computes INT64 natively, so it legalizes nothing for it: " + Arrays.toString(hardware));
            assertFalse(csvContains(hardware[1], "INT64"), DESKTOP_TIER
                    + " admits INT64 natively, not by a legalization: " + Arrays.toString(hardware));
        }
    }

    /**
     * The 13 rows whose POSITIONS registers are 64-bit are admitted on every mobile Vulkan profile: no cell
     * declines for the missing INT64 capability (it is converted by the lowering, never declined), and a row
     * the hardware-INT64 desktop profile admits at some dtype is admitted at some dtype on each of them.
     */
    @Test
    public void positionsRowsAreAdmittedOnTheMobileVulkanProfiles() {
        String report = catalogReport();
        assumeLane(VULKAN, report, "only a Vulkan chip build registers it");
        List<String> problems = positionsRowProblems(report);
        assertTrue(problems.isEmpty(), "the POSITIONS rows must admit on the profiles without shaderInt64: " + problems);
    }

    /**
     * The user ruling behind the legalization, as a census-wide invariant: a type the lowering can convert is never
     * a reason to decline. No cell of the Vulkan lane on a profile without shaderInt64 carries the cause
     * {@code DEVICE_LIMIT:INT64}.
     */
    @Test
    public void noMobileVulkanCellIsDeclinedForMissingInt64() {
        String report = catalogReport();
        assumeLane(VULKAN, report, "only a Vulkan chip build registers it");
        Map<String, List<Cell>> cells = profileCells(report, VULKAN);
        List<String> declined = new ArrayList<>();
        for (String tier : MOBILE_TIERS) {
            List<Cell> tierCells = cells.get(tier);
            assertNotNull(tierCells, "no COVERAGE_PROFILE cell evaluates the vulkan lane on " + tier);
            for (Cell cell : tierCells) {
                if (cell.cause.startsWith("DEVICE_LIMIT:INT64")) declined.add(tier + " " + cell.describe());
            }
        }
        assertTrue(declined.isEmpty(), "a profile without shaderInt64 must convert INT64 in the lowering, never "
                + "decline the cell for the missing capability (" + declined.size() + " cells): " + declined);
    }

    /**
     * What is wrong with the 13 POSITIONS rows' cells on the mobile tiers of {@code report}; empty when nothing is.
     * A row this artifact does not declare (an op its build excludes) is not a cell to check, but at least one row
     * must exist or the check is vacuous.
     */
    private static List<String> positionsRowProblems(String report) {
        List<String> problems = new ArrayList<>();
        Map<String, List<Cell>> cells = profileCells(report, VULKAN);
        Set<String> declared = expectedRows(report);
        int rowsChecked = 0;
        for (String row : POSITIONS_ROWS) {
            if (!declared.contains(row)) continue;
            rowsChecked++;
            int desktopAdmitted = admittedCells(cells.get(DESKTOP_TIER), row);
            for (String tier : MOBILE_TIERS) {
                List<Cell> tierCells = cells.get(tier);
                if (tierCells == null) {
                    problems.add(tier + ": no COVERAGE_PROFILE cell evaluates the vulkan lane");
                    continue;
                }
                int rowCells = 0;
                for (Cell cell : tierCells) {
                    if (!row.equals(cell.row)) continue;
                    rowCells++;
                    if (cell.cause.startsWith("DEVICE_LIMIT:INT64"))
                        problems.add(tier + " " + cell.describe() + ": declined for the missing INT64 capability, "
                                + "which INT64_WORD_PAIR provides");
                }
                int admitted = admittedCells(tierCells, row);
                if (rowCells == 0) {
                    problems.add(tier + " " + row + ": the row has no cell on this profile");
                } else if (desktopAdmitted > 0 && admitted == 0) {
                    problems.add(tier + " " + row + ": admitted at " + desktopAdmitted + " dtype(s) on " + DESKTOP_TIER
                            + " and at none here");
                }
            }
        }
        if (rowsChecked == 0)
            problems.add("none of the " + POSITIONS_ROWS.size() + " POSITIONS rows is declared by this artifact's "
                    + "registry (COVERAGE_EXPECTED): " + POSITIONS_ROWS);
        return problems;
    }

    private static String linesStartingWith(String report, String prefix) {
        StringBuilder lines = new StringBuilder();
        for (String line : report.split("\n")) {
            if (line.startsWith(prefix)) lines.append(line).append('\n');
        }
        return lines.toString();
    }

    // ------------------------------------------------------------------------------------------
    // The report grammar above, on a synthetic report, so a format drift fails on every chip
    // ------------------------------------------------------------------------------------------

    @Test
    public void reportParsersReadTheNativeLineGrammar() {
        String inventoryText = "COVERAGE_TABLE_LANES cpu_mlir,hexagon,vulkan\n"
                + "COVERAGE_TENSOR_OP cpu_mlir PAD TRANSLATED ALL\n"
                + "COVERAGE_TENSOR_OP cpu_mlir CONTRACT COMPOSED NONE\n"
                + "COVERAGE_TENSOR_OP vulkan CONTRACT TRANSLATED F32 F64\n"
                + "COVERAGE_TENSOR_OP vulkan OFFSET TRANSLATED ALL\n";
        assertEquals(Arrays.asList("cpu_mlir", "hexagon", "vulkan"), tableLanes(inventoryText));
        Map<String, String> states = tensorOpStates(inventoryText);
        assertEquals("TRANSLATED", states.get("cpu_mlir PAD"));
        assertEquals("COMPOSED", states.get("cpu_mlir CONTRACT"));
        assertEquals("TRANSLATED", states.get("vulkan CONTRACT"));
        assertEquals("TRANSLATED", states.get("vulkan OFFSET"));

        String admitted = "COVERAGE_PROFILE vulkan vulkan:desktop argmax F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_PROFILE vulkan vulkan:mali argmax F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_PROFILE vulkan vulkan:adreno argmax F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_PROFILE vulkan vulkan:moltenvk argmax F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE_EXPECTED argmax F32\n"
                + "DEVICE_TYPE_LEGALIZATION engine=vulkan device=vulkan:mali legalizes=[INT64_WORD_PAIR,STORAGE8_PACKED] "
                + "admits=[INT64,UINT64,INT8]\n"
                + "DEVICE_TYPE_LEGALIZATION engines=3 profiles=9 legalizing=1\n";
        assertEquals(4, profileCells(admitted, VULKAN).size());
        assertEquals(1, admittedCells(profileCells(admitted, VULKAN).get("vulkan:mali"), "argmax"));
        assertEquals(Collections.singleton("argmax"), expectedRows(admitted));
        String[] mali = deviceTypeLegalizations(admitted, VULKAN).get("vulkan:mali");
        assertNotNull(mali);
        assertTrue(csvContains(mali[0], "INT64_WORD_PAIR"));
        assertTrue(csvContains(mali[1], "UINT64"));
        assertTrue(positionsRowProblems(admitted).isEmpty(), positionsRowProblems(admitted).toString());

        // The check itself: a decline for the missing capability, and a mobile tier that admits nothing the desktop does.
        String declined = admitted.replace(
                "COVERAGE_PROFILE vulkan vulkan:mali argmax F32 CENTRAL_TYPED_ADMISSION",
                "COVERAGE_PROFILE vulkan vulkan:mali argmax F32 DECLINE DEVICE_LIMIT:INT64 "
                        + "vulkan cannot hold INT64 compute: device vulkan:mali lacks INT64");
        List<String> problems = positionsRowProblems(declined);
        assertEquals(2, problems.size(), problems.toString());
        assertTrue(problems.get(0).contains("vulkan:mali argmax F32 DECLINE DEVICE_LIMIT:INT64"), problems.toString());
        assertTrue(problems.get(1).contains("admitted at 1 dtype(s) on vulkan:desktop and at none here"), problems.toString());
        assertFalse(positionsRowProblems("COVERAGE_EXPECTED sum F32\n").isEmpty(),
                "a census with none of the POSITIONS rows must not pass vacuously");

        String issues = "KernelSpec catalog cross-check: 1 issue(s), 10 spec(s) checked\n"
                + "  [LANE_INDEX_REGION_DECLARATION] (catalog): lane 'cpu_mlir' declares index region types but "
                + "expands neither OFFSET nor BELOW\n";
        Matcher issue = INDEX_REGION_ISSUE.matcher(issues);
        assertTrue(issue.find());
        assertTrue(issue.group().contains("lane 'cpu_mlir'"), issue.group());

        Matcher probe = TRANSIENT_PROBE_LINE.matcher("PRIMITIVE_TRANSIENT_PROBE TENSOR PAD F32 transient_pad_reduce_f32\n");
        assertTrue(probe.find());
        assertEquals("PAD", probe.group(2));
        assertEquals("F32", probe.group(3));
    }
}
