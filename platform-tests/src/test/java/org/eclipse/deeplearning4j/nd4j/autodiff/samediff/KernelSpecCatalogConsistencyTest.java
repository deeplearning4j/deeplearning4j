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
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0116 phase-0 drift gate over the ADR-0141 op table: every builtin KernelSpec row must
 * resolve by its name, its identity and every alias, and the op's addTraits() must carry the row's
 * category trait. The check runs natively (KernelSpecConsistency.cpp) on whichever backend is
 * loaded; every backend links the same kernelspec sources, so a failure on any backend means the
 * catalog drifted. ADR-0135 I1 also checks the report's real registry indexes, preserved descriptor
 * aliases and default metadata without adding a Java mutation or lookup export. ADR-0135 I3 adds
 * the identity, dtype signature and fused_elementwise_chain binding of every spec.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class KernelSpecCatalogConsistencyTest {

    /** Why the second render's determinism check does not run in a consumer JVM of the batch-shared report. */
    private static final String DETERMINISM_WITNESSED_BY_THE_WRITER = "a second render's determinism is checked once "
            + "per batch by ScopedCoverageReportWitnessTest#assertSectionsAreTheWholeReportsSlices, which the JVM that "
            + "writes the batch-shared report runs on the whole report it wrote (SharedCatalogReport.writeWitnessed); "
            + "here it would be this JVM's first render, a cold whole sweep";

    /** In the gate JVM that writes the batch's shared report: every catalog section rendered alone before the gate's
     *  whole report, for the write's slice witness. Null in every other JVM of this class. */
    private static List<String> catalogSectionsRenderedFirst;

    @BeforeAll
    static void renderTheCatalogSectionsFirstWhenThisGateWritesTheSharedReport() {
        if (SharedCatalogReport.writesSharedReport()
                && SharedCatalogReport.sectionsToWrite().contains(SharedCatalogReport.FULL))
            catalogSectionsRenderedFirst = ScopedCoverageReportWitnessTest.renderCatalogSections();
    }

    /**
     * ADR-0202 Decision 6: in a --gate batch with no user define, run_test_batch.sh makes the gate's JVM the batch's
     * shared-report writer. It renders the whole report for the gate anyway, so after the gate's tests it writes the
     * sections the batch's consumers read, through the writer's own witnessed path, and the writer stage is skipped. A
     * failed write fails the gate. In every other JVM of this class it does nothing.
     */
    @AfterAll
    static void writeTheBatchSharedReportWhenThisGateIsItsWriter() throws IOException {
        if (!SharedCatalogReport.writesSharedReport()) return;
        Path target = Paths.get(SharedCatalogReport.sharedReportFile());
        Map<String, String> rendered = SharedCatalogReport.writeWitnessed(target, SharedCatalogReport.sectionsToWrite(),
                catalogSectionsRenderedFirst);
        System.out.println("SHARED_CATALOG_REPORT_WRITTEN " + target.toAbsolutePath() + " sections="
                + String.join(",", rendered.keySet()) + " bytes=" + Files.size(target) + " writer=gate");
    }
    // First line of formatKernelSpecCatalogReport (KernelSpecConsistency.cpp).
    private static final Pattern SPECS_CHECKED = Pattern.compile("(\\d+) spec\\(s\\) checked");
    // The spec rows that read real INPUT ordinals as a single element-0 scalar (scalarBoundInputs=[...]).
    private static final Map<String, String> SCALAR_BOUND_INPUTS = Map.of("clipbyvalue", "[1,2]", "axpy", "[2]");
    // The cross-check's first line: its issue count and how many expression rows it walked.
    private static final Pattern CHECKED_HEADER = Pattern.compile(
            "^KernelSpec catalog cross-check: (\\d+) issue\\(s\\), (\\d+) spec\\(s\\) checked$");

    private static String sectionReport(String section) {
        String report = KernelSpecContract.catalogSectionReport(section);
        assertFalse(report.isEmpty(), "kernelSpecCatalogSectionReport(" + section + ") returned empty text");
        return report;
    }

    /**
     * The registration half of the catalog cross-check (kernelSpecCatalogRegistrationReport, NativeOps_dsp_shared.cpp):
     * formatKernelSpecCatalogReport over the registration issues. Its header and registry rows (spec, opRow, indexes,
     * fused, descriptorAlias, legacyAlias, exprOp, primitivePolicy) are the ones the consistency section and the whole
     * report open with: they are read off the registry (appendKernelSpecCatalogInventory), never off the issues. It runs
     * no emission sweep (every lane x row x dtype dry-run emission) and no coverage or reference sweep. Fails unless the
     * registration check found no issue; the emission sweep's issues are kernelSpecsMatchOpTable's gate.
     */
    private static String registryReport() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogRegistrationReport();
        assertNotNull(report, "kernelSpecCatalogRegistrationReport() returned null");
        int firstLineEnd = report.indexOf('\n');
        Matcher header = CHECKED_HEADER.matcher(firstLineEnd < 0 ? report : report.substring(0, firstLineEnd));
        assertTrue(header.matches(), report);
        assertEquals(0, Integer.parseInt(header.group(1)), report);
        return report;
    }

    private static String inventoryReport() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertNotNull(report, "kernelSpecCatalogInventoryReport() returned null");
        assertFalse(report.isEmpty(), "kernelSpecCatalogInventoryReport() returned empty text");
        assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"), report);
        return report;
    }
    private static final Pattern INDEXES = Pattern.compile(
            "^indexes hash=(\\d+) legacy=(\\d+) fused=(\\d+) descriptorAliases=(\\d+)"
                    + " hashEntries=(\\d+) lookupFailures=(\\d+) nativeFused=(\\d+) opRows=(\\d+)$", Pattern.MULTILINE);
    private static final String QUOTED = "\"((?:[^\"\\\\]|\\\\.)*)\"";
    // ADR-0141 M0 op-table rows: identity and category without a body.
    private static final Pattern OP_ROW = Pattern.compile(
            "^opRow name=\"([^\"]+)\" hash=(-?\\d+) category=([A-Z_]+) legacy=(-?\\d+):(-?\\d+) inputs=(-?\\d+)"
                    + " nameResolved=([01]) hashResolved=([01]|n/a) legacyResolved=([01]|n/a)"
                    + " aliasesResolved=([01]) identity=([A-Z_]+) aliases=\\[([^\\r\\n]*)\\]$",
            Pattern.MULTILINE);
    private static final Pattern SPEC_ROW = Pattern.compile(
            "^spec name=\"([^\"]+)\" hash=(-?\\d+) category=([A-Z_]+) legacy=(-?\\d+):(-?\\d+)"
                    + " scalars=(\\[[^\\r\\n]*?\\]) acc=([^ ]+) nameResolved=([01])"
                    + " hashResolved=([01]|n/a) legacyResolved=([01]|n/a) aliasesResolved=([01])"
                    + " identity=([A-Z_]+) authority=" + QUOTED + " dtypes=([A-Z0-9_|]+)"
                    + " signatures=\\[([^\\r\\n]*)\\] alignments=\\[([A-Z_;]*)\\] outputs=\\[([^\\r\\n]*)\\]"
                    + " reduce=(n/a|\\{[^}\\r\\n]*\\}) norm=(n/a|\\{[^}\\r\\n]*\\}) order=(n/a|\\{[^}\\r\\n]*\\})"
                    // Group 21: real INPUT ordinals this row reads as a single element-0 scalar
                    // (clipbyvalue's dynamic min/max via scalarBoundInput(1)/(2), KernelSpecPilots.cpp)
                    // rather than a ScalarParamSpec/tArg entry -- appended last so every other group
                    // index above stays unshifted. Group 22: whether those bounds, given as tArgs,
                    // must be strictly ascending (clipbyvalue's left < right). Group 23: the real
                    // INPUT ordinal a MAP-domain row reads for its index space when it differs from
                    // input 0 (broadcast backprops reading gradO's shape, KernelSpec.h's
                    // indexSpaceInput; -1 means input 0). Group 24: each output's epilogue
                    // ExprGraph, ';'-joined in output order ("<empty>" per output with none;
                    // subtract_bp's output 1 negates the shared upstream sum). Both appended last
                    // so every group index above stays unshifted (KernelSpec.cpp's report writer).
                    + " scalarBoundInputs=(\\[[^\\r\\n]*?\\]) tArgBoundsAscending=([01])"
                    + " indexSpaceInput=(-?\\d+) outputEpilogues=\\[([^\\r\\n]*)\\]$",
            Pattern.MULTILINE);
    private static final Pattern SIGNATURE = Pattern.compile(
            "\\{in=\\[[A-Z0-9_|;]*\\] sameInputs=[01] out=[A-Z0-9_|]+ rule=[A-Z0-9_]+ compute=[A-Z_]+"
                    + " body=[01] note=" + QUOTED + "\\}");
    private static final Pattern FUSED_ROW = Pattern.compile(
            "^fused code=(\\d+) member=\"([^\"]+)\" target=\"([^\"]+)\" resolved=([01])"
                    + " inputs=(\\[[^\\]\\r\\n]*\\]) scalars=(\\[[^\\]\\r\\n]*\\]) storage=([A-Z0-9_|]+)"
                    + " authority=" + QUOTED + "$",
            Pattern.MULTILINE);
    private static final Pattern DESCRIPTOR_ALIAS = Pattern.compile(
            "^descriptorAlias hash=(-?\\d+) target=\"([^\"]+)\" resolved=([01])$", Pattern.MULTILINE);
    private static final Pattern LEGACY_ALIAS = Pattern.compile(
            "^legacyAlias family=(\\d+) opNum=(\\d+) target=\"([^\"]+)\" resolved=([01])(?: placement=\\[[^\\]]*\\])?$",
            Pattern.MULTILINE);
    private static final Pattern SCALAR = Pattern.compile(
            "\\{\"name\":\"([^\"]+)\",\"tArgIndex\":(\\d+),\"default\":([^,]+),\"required\":(true|false)"
                    + "(?:,\"boundGroup\":(\\d+))?\\}");
    private static final Pattern EXPR_OP = Pattern.compile(
            "^exprOp ordinal=(\\d+) name=\"([^\"]+)\" arity=(-?\\d+) boolean=([01])$", Pattern.MULTILINE);

    // kernelDTypeMaskName renderings of the types.h lists.
    private static final String FLOAT = "F16|BF16|F32|F64";

    // LegacyOpTypeCodes.h family codes.
    private static final int TRANSFORM_SAME = 1;
    private static final int TRANSFORM_STRICT = 2;
    private static final int TRANSFORM_BOOL = 4;
    private static final int SCALAR_FAMILY = 5;
    private static final int PAIRWISE = 6;
    private static final int REDUCE_FLOAT = 8;
    private static final int REDUCE_SAME = 9;
    private static final int INDEX_REDUCE = 14;

    // A fused member row's authority: the fusedChainStep case that applies it.
    private static final String FUSED_AUTHORITY = "fusedElementwiseChainMath.h fusedChainStep ";

    // Writes the full catalog report to ND4JSystemProperties.KERNELSPEC_REPORT_FILE, when set,
    // before any assertion in this class runs -- so a failing issue count or lane-coverage check
    // still leaves the report kernelspec_gate.sh and coverage_ledger.py need on disk.
    private static void writeReportFileIfConfigured(String report) throws IOException {
        String path = System.getProperty(ND4JSystemProperties.KERNELSPEC_REPORT_FILE, "");
        if (!path.isEmpty()) {
            Files.write(Paths.get(path), report.getBytes(StandardCharsets.UTF_8));
        }
    }

    // A report that is not part of the catalog report (the registration-only check, the
    // operand-dtype census) goes beside it as "<KERNELSPEC_REPORT_FILE>.<suffix>", headed by how
    // long the native call took: those two exist because of what they cost, so the cost is kept
    // with the answer.
    private static void writeCompanionReportIfConfigured(String suffix, long elapsedMillis, String report)
            throws IOException {
        String path = System.getProperty(ND4JSystemProperties.KERNELSPEC_REPORT_FILE, "");
        if (!path.isEmpty()) {
            String text = "# elapsedMillis=" + elapsedMillis + "\n" + report;
            Files.write(Paths.get(path + "." + suffix), text.getBytes(StandardCharsets.UTF_8));
        }
    }

    // Where the catalog report's per-cell coverage export goes: "<KERNELSPEC_REPORT_FILE>.cells.json"
    // when the report file is set, else "" (no export). The export is formatKernelLaneCoverageReport's
    // JSON, one entry per (lane, native identity, dtype) cell with its verdict, cause and route
    // (TRANSLATED / MAPPED_TRANSLATE / DELEGATED when the lane admits the cell, NATIVE_SUPPLY when the
    // lane runs the slot's native op as a native region). Only a CENTRAL_TYPED_ADMISSION cell is
    // admitted: a SUPPLY cell keeps its NATIVE_SUPPLY route and is never counted in the admitted flag.
    // The COVERAGE text lines carry no route, so this file is the census's per-cell route evidence.
    private static String cellExportPathIfConfigured() {
        String path = System.getProperty(ND4JSystemProperties.KERNELSPEC_REPORT_FILE, "");
        return path.isEmpty() ? "" : path + ".cells.json";
    }

    // The golden snapshot of every spec row's rendered contract, one "<name>\t<contract>" line per
    // row in name order ('#' lines are comments), relative to the platform-tests basedir surefire
    // runs in. Rewritten only by -Dnd4j.kernelspec.goldenUpdate=true; a catalog change is reviewed
    // as this file's diff.
    private static final Path GOLDEN_SPEC_CONTRACTS =
            Paths.get("src", "test", "resources", "kernelspec", "spec-contracts.golden");

    private static Map<String, String> goldenSpecContracts() throws IOException {
        assertTrue(Files.isRegularFile(GOLDEN_SPEC_CONTRACTS), GOLDEN_SPEC_CONTRACTS.toAbsolutePath()
                + " is missing; generate it with -D" + ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE + "=true");
        Map<String, String> specs = new TreeMap<>();
        for (String line : Files.readAllLines(GOLDEN_SPEC_CONTRACTS, StandardCharsets.UTF_8)) {
            if (line.isEmpty() || line.startsWith("#")) continue;
            int tab = line.indexOf('\t');
            assertTrue(tab > 0, "Malformed golden line in " + GOLDEN_SPEC_CONTRACTS + ": " + line);
            assertNull(specs.put(line.substring(0, tab), line.substring(tab + 1)),
                    "Repeated golden spec in " + GOLDEN_SPEC_CONTRACTS + ": " + line);
        }
        return specs;
    }

    private static void writeGoldenSpecContracts(Map<String, String> specs) throws IOException {
        List<String> lines = new ArrayList<>();
        lines.add("# KernelSpecCatalogConsistencyTest#registryIndexes golden snapshot: <spec name>\\t<rendered contract>.");
        lines.add("# Generated from the native catalog by -Dnd4j.kernelspec.goldenUpdate=true; never edit by hand.");
        for (Map.Entry<String, String> entry : specs.entrySet())
            lines.add(entry.getKey() + '\t' + entry.getValue());
        Files.createDirectories(GOLDEN_SPEC_CONTRACTS.getParent());
        Files.write(GOLDEN_SPEC_CONTRACTS, lines, StandardCharsets.UTF_8);
    }

    /**
     * The registration half of the catalog cross-check on its own: what is registered is
     * well-formed. It runs no lane emission and no (lane, row, dtype) sweep, so it is the fast
     * preflight; {@link #kernelSpecsMatchOpTable()} below is this plus the emission sweep. Runs
     * alone with {@code -Dtest=KernelSpecCatalogConsistencyTest#catalogRegistrationHasNoIssues};
     * it deliberately calls nothing that sweeps.
     */
    @Test
    public void catalogRegistrationHasNoIssues() throws IOException {
        NativeOps nativeOps = Nd4j.getNativeOps();
        long started = System.nanoTime();
        int issues = nativeOps.kernelSpecCatalogRegistrationIssueCount();
        long elapsedMillis = (System.nanoTime() - started) / 1_000_000L;
        String report = nativeOps.kernelSpecCatalogRegistrationReport();
        writeCompanionReportIfConfigured("registration", elapsedMillis, report);
        assertEquals(0, issues, report);
    }

    // Bounds JUnit failure messages derived from the multi-hundred-megabyte full catalog report so Surefire's
    // EventChannelEncoder never overflows ByteBuffer.allocate when reporting non-zero catalog issues.
    private static String summarizeCatalogIssues(String report) {
        final int maxChars = 200_000;
        StringBuilder summary = new StringBuilder();
        int idx = 0;
        int len = report.length();
        boolean firstLine = true;
        int issueLines = 0;
        boolean truncated = false;
        while (idx < len) {
            int nl = report.indexOf('\n', idx);
            int end = nl < 0 ? len : nl;
            if (firstLine || report.startsWith("  [", idx) || report.startsWith("COVERAGE_ERROR", idx)
                    || report.startsWith("REFERENCE_ERROR", idx)) {
                if (!firstLine) ++issueLines;
                if (summary.length() + (end - idx) + 1 <= maxChars) {
                    summary.append(report, idx, end).append('\n');
                } else {
                    truncated = true;
                }
                firstLine = false;
            }
            if (nl < 0) break;
            idx = nl + 1;
        }
        if (truncated) {
            summary.append("... (truncated; total matching issue lines=").append(issueLines)
                    .append(", full report chars=").append(len).append(")\n");
        }
        String reportPath = System.getProperty(ND4JSystemProperties.KERNELSPEC_REPORT_FILE, "");
        if (!reportPath.isEmpty()) {
            summary.append("Full report written to: ").append(reportPath).append('\n');
        }
        return summary.toString();
    }

    @Test
    @Order(1)
    public void kernelSpecsMatchOpTable() throws IOException {
        NativeOps nativeOps = Nd4j.getNativeOps();
        int issues = nativeOps.kernelSpecCatalogIssueCount();
        // The gate (reportFile set) exports the cells natively: its render is the batch's one. A stage reads the whole
        // report batch-shared when run_test_batch.sh wrote it (SharedCatalogReport), rendered here otherwise.
        String exportPath = cellExportPathIfConfigured();
        String report = exportPath.isEmpty() ? SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL)
                : nativeOps.kernelSpecCatalogReport(exportPath);
        writeReportFileIfConfigured(report);
        assertEquals(0, issues, summarizeCatalogIssues(report));

        // Zero issues over zero specs would mean builtin registration dropped everything
        // (full builds carry every canonical op the builtin specs name).
        Matcher checked = SPECS_CHECKED.matcher(report);
        assertTrue(checked.find(), summarizeCatalogIssues(report));
        assertTrue(Integer.parseInt(checked.group(1)) > 0, summarizeCatalogIssues(report));
    }

    /**
     * The lane COVERAGE section sits outside the issue count kernelSpecsMatchOpTable gates on,
     * and the reference-lane section sits outside referenceLaneAgreesWithNative's deeper per-cell
     * walk. A lane table that cannot be built (one that fails to seal, a backend emitter catalog
     * with no shared row) appears only as COVERAGE_ERROR here, and a reference-lane registration
     * or dispatch failure appears only as REFERENCE_ERROR; either leaves every slot that section
     * would have covered compiling then failing at runtime. This runs as its own test so that
     * signal fails on its own, never hidden behind kernelSpecsMatchOpTable's issue count.
     */
    @Test
    public void laneCoverageTablesBuild() throws IOException {
        String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL);
        writeReportFileIfConfigured(report);
        assertFalse(report.contains("COVERAGE_ERROR"), report);
        assertFalse(report.contains("REFERENCE_ERROR"), report);
    }

    /**
     * The probe-coverage contract (KernelSpecConsistency.cpp's crossCheckProbeCoverage, ADR-0202 CWU-4.1): every lane
     * in registeredLaneTables() either implements probeEmission (EmissionProbe.h: admission dry-runs the lane's real
     * emission, and a defect is an EMISSION_DEFECT the census reports) or is marked retired
     * (LaneTableTraits::emissionProbeRetired). A lane marked retired reached EMISSION_DEFECT == 0 and deleted its probe
     * in the same unit (ADR-0202 CWU-4.2): its admission is compositional and an emission throw on it is a production
     * THROW. An unretired lane with no probe is a PROBE_COVERAGE_GAP; a retired lane that still implements one is a
     * PROBE_RETIREMENT_CONFLICT. checkableLaneTables() (ACL/NNAPI's SDK-free metadata projections) is outside the
     * check: their emission is never instantiated on that host. The same issues are folded into
     * kernelSpecsMatchOpTable's 0-issue gate (crossCheckKernelSpecCatalog() calls crossCheckProbeCoverage()); this
     * method is the standalone, same-data assertion a probe-coverage regression shows up on first.
     */
    @Test
    public void everyRegisteredLaneProbesEmission() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        int issues = nativeOps.kernelSpecProbeCoverageIssueCount();
        String report = nativeOps.kernelSpecProbeCoverageReport();
        assertEquals(0, issues, report);
    }

    @Test
    public void sharedPrimitivePolicyAndSimtLiftRegressions() {
        // The probes run in the registration half of the cross-check (crossCheckPrimitivePolicies), whose issues
        // registryReport() fails on. This introspection entry point exercises instrumented scalar and lifted tables;
        // it is not evidence of a compiled device execution.
        String report = registryReport();
        assertTrue(report.contains("primitivePolicy probes=scalar,simt,missing-policy,every-node,"
                + "compare-child,scalar-storage,repeat-prefix"), report);
    }

    /** Two renders of the whole report in one process are byte-identical. */
    @Test
    public void catalogReportsAreDeterministic() {
        assumeTrue(SharedCatalogReport.sharedReportFile().isEmpty(), DETERMINISM_WITNESSED_BY_THE_WRITER);
        NativeOps nativeOps = Nd4j.getNativeOps();
        String report = nativeOps.kernelSpecCatalogReport();
        assertEquals(report, nativeOps.kernelSpecCatalogReport(), "Catalog reports must be deterministic");
    }

    @Test
    public void registryIndexes() throws IOException {
        // The registry's rows and the registration check alone (registryReport): no emission, coverage or reference
        // sweep, so the golden-update stage costs the registration check, not a whole catalog sweep.
        String report = registryReport();
        // The header's spec count is the number of expression rows the cross-check walked; the spec
        // walk below must find exactly that many rows, each pinned by name in GOLDEN_SPEC_CONTRACTS
        // (so a row total is never asserted on its own: every row is accounted for by identity).
        Matcher header = CHECKED_HEADER.matcher(report.substring(0, report.indexOf('\n')));
        assertTrue(header.matches(), report);
        assertEquals(0, Integer.parseInt(header.group(1)), report);
        final int checkedSpecs = Integer.parseInt(header.group(2));

        // 332 expression rows: 139 canonical (the prior 113 plus add_bp/add_inplace/argamax/
        // argamin/biasadd_bp/cross/digamma/identity_bp/igamma/igammac/lgamma/maximum_bp/mergeadd/
        // mergeavg/mergemax/mergemaxindex/minimum_bp/multiply_bp/normalize_moments/
        // polygamma/reduce_mean_bp/reduce_norm1_bp/reduce_sum_bp/silu_and_mul/softmax_bp/
        // subtract_bp -- 26 new canonical rows; add_bp/biasadd_bp/maximum_bp/minimum_bp/
        // multiply_bp/subtract_bp read gradO's shape through KernelSpec.h's indexSpaceInput
        // rather than input 0's, and subtract_bp's output 1 epilogue negates the shared sum),
        // 192 legacy (the prior 137 plus the reduce_bool/reduce_long/reduce3 dedicated rows and
        // the broadcast/pairwise/scalar_bool/broadcast_bool/pairwise_bool legacy functor rows the
        // R10 coverage-reconcile campaign gave their own spec -- see
        // legacyCentralR10IdentitiesResolve) and 1 native-fused. ADR-0141 M0 adds body-less
        // op-table rows, 206 canonical once the FUSED_LLM/CONVOLUTION/ORDER/SCAN/LINEAR_SOLVE
        // families and the R10 campaign's CONSTANT_GENERATION/DATA_MOVEMENT growth are counted.
        // The legacy index holds 302 tuples: the 192 owned legacy expression rows above, the 73
        // legacy-tuple aliases (the prior 35, plus argamax/argamin on INDEX_REDUCE opNum 2/3, plus
        // the R10 campaign's BROADCAST(17)/BROADCAST_BOOL(9)/PAIRWISE_BOOL_FAMILY(9) aliases and
        // LEGACY_TRANSFORM_ANY's one Assign->identity alias) that hand a legacy (family, opNum) to
        // the canonical spec running the same kernel, and the 16 LEGACY_RANDOM op-table rows
        // (legacyRandomRow(), KernelSpecOpTable.cpp): one CONSTANT_GENERATION row per legacy
        // RANDOM_OPS opNumber -- UniformDistribution, DropOut, ProbablisticMerge, Choice,
        // DropOutInverted, GaussianDistribution, BernoulliDistribution, BinomialDistribution,
        // BinomialDistributionEx, LogNormalDistribution, TruncatedNormalDistribution,
        // AlphaDropOut, ExponentialDistribution, ExponentialDistributionInv,
        // PoissonDistribution and GammaDistribution -- each keyed by (LEGACY_RANDOM, opNum) so
        // Vulkan's RANDOM_GENERIC dispatch reads the kind through metaConstantGenRngKind(slot)
        // instead of switching on the opNumber itself (ADR-0141). findLegacy() is each tuple's
        // one identity, so no descriptor alias exists and the hash index holds exactly the 345
        // canonical descriptors (139 expression rows + 206 op-table rows). All 47
        // fused_elementwise_chain codes stay bound. The 206 canonical op-table rows split across
        // IDENTITY(1), CAST(1), MATMUL(10), NORMALIZATION(5), FUSED_ATTENTION(13),
        // SHAPE_MANIPULATION(11), DATA_MOVEMENT(69), CONSTANT_GENERATION(21), CONVOLUTION(25),
        // ROPE(4), FUSED_LLM(21), ORDER(8), SCAN(4), LINEAR_SOLVE(1) and REDUCTION(12); the growth
        // over the prior 135 reflects every lowering-pipeline and ADR campaign since. ADR-0159's
        // delegation regions add 10 more body-less canonical op rows: LINEAR_SOLVE gains the 8
        // LINALG/1 rows (lu, matrix_inverse, cholesky, qr, svd, solve, matrix_determinant,
        // log_matrix_determinant) and REDUCTION the 2 CTC/1 rows (ctc_loss, ctc_loss_grad). Being
        // body-less with no REDUCE program, the CTC rows are op rows, not REDUCTION expression rows,
        // so the 56 below does not move. DATA_MOVEMENT gains the 2 SPATIAL_TRANSFORM/1 rows
        // (affine_grid, grid_sample), body-less and stating spatialTransformProgram(). The global
        // totals are NOT pinned as literals: they are derived below from the rows this report
        // itself lists (the hash index holds exactly the canonical spec rows' and canonical op
        // rows' descriptors, the opRows count is exactly the op rows listed, the spec count is
        // exactly the spec rows walked), so adding a row moves the totals with it while every
        // structural invariant still holds.
        Matcher indexes = INDEXES.matcher(report);
        assertTrue(indexes.find(), report);
        final int hashCount = Integer.parseInt(indexes.group(1));
        final int opRowCount = Integer.parseInt(indexes.group(8));
        // The legacy (family, opNum) index: the legacy expression rows, the 16 LEGACY_RANDOM op
        // rows and the legacy-tuple aliases (each alias pinned identity-by-identity below).
        assertEquals(326, Integer.parseInt(indexes.group(2)), report);
        // Every fused_elementwise_chain code stays bound (everyFusedChainCodeIsBound pins them by code).
        assertEquals(47, Integer.parseInt(indexes.group(3)), report);
        // No legacy op keeps a descriptor-hash alias, so the hash map holds exactly the canonical
        // descriptors, and every name/hash/legacy lookup resolves.
        assertEquals(0, Integer.parseInt(indexes.group(4)), report);
        assertEquals(hashCount, Integer.parseInt(indexes.group(5)), report);
        assertEquals(0, Integer.parseInt(indexes.group(6)), report);
        assertEquals(1, Integer.parseInt(indexes.group(7)), report);
        assertFalse(indexes.find(), report);

        // Every op-table row resolves by its name, its identity and every alias. Canonical rows own
        // a descriptor hash; legacy rows own a (family, opNum) tuple and no hash.
        Set<String> opRowNames = new HashSet<>();
        // Each canonical op row's own descriptor hash: distinct per row, never shared with an
        // expression row (checked after the spec walk), together exactly the hash index.
        Set<Long> canonicalOpRowHashes = new HashSet<>();
        Matcher opRows = OP_ROW.matcher(report);
        int legacyOpRows = 0;
        while (opRows.find()) {
            assertTrue(opRowNames.add(opRows.group(1)), "Repeated op row " + opRows.group(1) + '\n' + report);
            assertTrue(!"UNSUPPORTED".equals(opRows.group(3)), report);
            assertEquals("1", opRows.group(7), report);
            assertEquals("1", opRows.group(10), report);
            if ("CANONICAL".equals(opRows.group(11))) {
                long hash = Long.parseLong(opRows.group(2));
                assertTrue(hash != 0, report);
                assertTrue(canonicalOpRowHashes.add(hash),
                        "Op row " + opRows.group(1) + " repeats another op row's descriptor hash\n" + report);
                assertEquals("1", opRows.group(8), report);
                assertEquals("n/a", opRows.group(9), report);
            } else {
                assertEquals("LEGACY", opRows.group(11), report);
                assertEquals(0L, Long.parseLong(opRows.group(2)), report);
                assertEquals("n/a", opRows.group(8), report);
                assertEquals("1", opRows.group(9), report);
                ++legacyOpRows;
            }
        }
        // The index's opRows count is exactly the op rows the report lists: every canonical row
        // above plus the 16 LEGACY_RANDOM rows, one per legacy RANDOM_OPS opNumber (asserted
        // separately by the walk's CONSTANT_GENERATION/LEGACY/17 branch below).
        assertEquals(opRowCount, opRowNames.size(), report);
        assertEquals(opRowNames.size(), canonicalOpRowHashes.size() + legacyOpRows, report);
        assertEquals(16, legacyOpRows, report);
        // The LEGACY_RANDOM CONSTANT_GENERATION rows encountered by the walk.
        int legacyRandomRows = 0;

        boolean goldenUpdate = Boolean.getBoolean(ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE);
        // A regeneration diffs against the snapshot it replaces (none for the first one).
        Map<String, String> expectedSpecs = goldenUpdate && !Files.isRegularFile(GOLDEN_SPEC_CONTRACTS)
                ? new TreeMap<>() : goldenSpecContracts();
        // Every walked row's rendered contract, the golden snapshot's content.
        Map<String, String> actualSpecs = new TreeMap<>();
        Set<Long> canonicalHashes = new HashSet<>();
        Map<String, String> scalarRows = new HashMap<>();
        Matcher specs = SPEC_ROW.matcher(report);
        String previousName = "";
        int specRows = 0;
        int reductions = 0;
        int normalizations = 0;
        // Every drifted contract, reported together once the walk ends.
        List<String> drifted = new ArrayList<>();
        while (specs.find()) {
            String name = specs.group(1);
            // The 16 LEGACY_RANDOM op-table rows (KernelSpecOpTable.cpp legacyRandomRow()) carry
            // no rendered contract in this inventory: their shapes are stated by the central
            // random contracts (RandomGenerationContract) and their admission is exercised by
            // the random replay tests, so the catalog walk skips contract comparison for them.
            if (specs.group(3).equals("CONSTANT_GENERATION") && specs.group(12).equals("LEGACY")
                    && specs.group(4).equals("17")) {
                ++specRows;
                ++legacyRandomRows;
                previousName = name;
                continue;
            }
            String expected = expectedSpecs.remove(name);
            // A regeneration records a new row as drift instead of stopping before the snapshot is written.
            assertTrue(goldenUpdate || expected != null, "Spec " + name + " is repeated or not in "
                    + GOLDEN_SPEC_CONTRACTS + " (regenerate deliberately with -D"
                    + ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE + "=true)\n" + report);
            assertTrue(previousName.compareTo(name) < 0, "Spec rows must be name-ordered: " + report);
            previousName = name;
            String identity = specs.group(12);
            String actual = identity + " legacy=" + specs.group(4) + ':' + specs.group(5)
                    + " category=" + specs.group(3) + " authority=\"" + specs.group(13) + "\""
                    + ("[]".equals(specs.group(6)) ? "" : " scalars=" + specs.group(6))
                    + " dtypes=" + specs.group(14) + " signatures=[" + specs.group(15) + ']'
                    + layout(specs.group(16), specs.group(17))
                    + ("n/a".equals(specs.group(18)) ? "" : " reduce=" + specs.group(18))
                    + ("n/a".equals(specs.group(19)) ? "" : " norm=" + specs.group(19))
                    + ("n/a".equals(specs.group(20)) ? "" : " order=" + specs.group(20));
            actualSpecs.put(name, actual);
            if (!actual.equals(expected))
                drifted.add(name + "\n  expected: " + expected + "\n  actual:   " + actual);

            long hash = Long.parseLong(specs.group(2));
            assertEquals("1", specs.group(8), report);
            assertEquals("1", specs.group(11), report);
            if ("CANONICAL".equals(identity)) {
                assertTrue(hash != 0 && canonicalHashes.add(hash), report);
                assertEquals("1", specs.group(9), report);
                assertEquals("n/a", specs.group(10), report);
            } else {
                // Explicit legacy and native-fused identities never occupy descriptor-hash rows.
                assertEquals(0L, hash, report);
                assertEquals("n/a", specs.group(9), report);
                assertEquals("LEGACY".equals(identity) ? "1" : "n/a", specs.group(10), report);
            }
            // Every REDUCTION expression row is either a fold that states its REDUCE program, a
            // gradient MAP (KernelSpec.cpp isGradientMap: a body over input indexSpaceInput's full
            // shape, the sum over broadcast axes carried by its output specs), or a multi-pass
            // row-statistics loss (distillation_kl_loss, NormExpansion::DISTILLATION_KL) whose
            // reduction program is carried by norm={...}. No other row has a REDUCE program.
            if ("REDUCTION".equals(specs.group(3))) {
                if (Integer.parseInt(specs.group(23)) >= 0 || !"n/a".equals(specs.group(19))) {
                    assertEquals("n/a", specs.group(7), report);
                    assertEquals("n/a", specs.group(18), report);
                } else {
                    assertEquals("IMPLICIT", specs.group(7), report);
                    assertTrue(!"n/a".equals(specs.group(18)), report);
                }
                ++reductions;
            } else {
                assertEquals("n/a", specs.group(7), report);
                assertEquals("n/a", specs.group(18), report);
            }
            // Every NORMALIZATION expression row states its norm program; the only non-NORMALIZATION
            // rows that carry a row-statistics norm program are distillation_kl_loss (REDUCTION) and
            // distillation_kl_loss_grad (FUSED_LLM), admitted by KernelSpec::validate
            // (normExpansionIsRowStatistics).
            if ("NORMALIZATION".equals(specs.group(3))) {
                assertTrue(!"n/a".equals(specs.group(19)), report);
                ++normalizations;
            } else if ("distillation_kl_loss".equals(name) || "distillation_kl_loss_grad".equals(name)) {
                assertTrue(!"n/a".equals(specs.group(19)), report);
            } else {
                assertEquals("n/a", specs.group(19), report);
            }
            scalarRows.put(name, specs.group(6));
            // clipbyvalue's canonical row binds its dynamic min/max as real inputs 1 and 2
            // (KernelSpecPilots.cpp scalarBoundInput(1)/(2)), and axpy's its scale `a` as real
            // input 2 (scalarBoundInput(2, 1.0): tArg 0, else 1.0, when input 2 is not wired), each
            // cast to input 0's storage type rather than carried as ScalarParamSpec/tArg entries
            // (the scalars=[...] field). No other spec row uses this mechanism.
            assertEquals(SCALAR_BOUND_INPUTS.getOrDefault(name, "[]"), specs.group(21), report);
            // Its tArg-bound form REQUIREs left < right (clip_by_value.cpp), stated on the row so every
            // lane's shared admission declines descending bounds to the native op.
            assertEquals("clipbyvalue".equals(name) ? "1" : "0", specs.group(22), report);
            ++specRows;
        }
        if (goldenUpdate) {
            writeGoldenSpecContracts(actualSpecs);
            fail("Rewrote " + GOLDEN_SPEC_CONTRACTS + " with " + actualSpecs.size()
                    + " spec contract(s); review its diff, then rerun without -D"
                    + ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE + ". " + drifted.size()
                    + " differ from the snapshot it replaced, which also listed " + expectedSpecs.keySet()
                    + " no longer in the catalog:\n" + String.join("\n", drifted));
        }
        assertTrue(drifted.isEmpty(), drifted.size() + " spec contract(s) drifted from " + GOLDEN_SPEC_CONTRACTS
                + " (regenerate deliberately with -D" + ND4JSystemProperties.KERNELSPEC_GOLDEN_UPDATE
                + "=true and review the diff):\n" + String.join("\n", drifted));
        assertTrue(expectedSpecs.isEmpty(), "Specs in " + GOLDEN_SPEC_CONTRACTS + " missing from the catalog: "
                + expectedSpecs.keySet() + '\n' + report);
        // The cross-check walked exactly the spec rows the snapshot pins by name.
        assertEquals(checkedSpecs, specRows, report);
        // The hash index holds exactly the canonical descriptors the report lists: every canonical
        // expression row's (distinct, asserted in the walk) plus every canonical op row's, with no
        // descriptor shared between an expression row and an op row.
        for (Long opRowHash : canonicalOpRowHashes)
            assertFalse(canonicalHashes.contains(opRowHash), "Op-row descriptor " + opRowHash
                    + " is also an expression row's\n" + report);
        assertEquals(hashCount, canonicalHashes.size() + canonicalOpRowHashes.size(), report);
        for (String name : actualSpecs.keySet())
            assertFalse(opRowNames.contains(name), "Expression row repeated as an op row: " + name + '\n' + report);
        // ADR-0141 M3's prior 18 (the 16 declarable reductions -- moments joins the other 15, the
        // ADR-0141 multi-output REDUCTION row whose two outputs resolve through
        // reduce_mean/reduce_variance -- and the 2 legacy STATS rows) plus the R10 coverage-reconcile
        // campaign's argamax/argamin (IndexAbsoluteMax/Min), the reduce_bool octet (All/Any/
        // IsFinite/IsInf/IsInfOrNan/IsNan/IsNegative/IsPositive), the reduce_long triple
        // (CountNonZero/CountZero/MatchCondition), the reduce3 octet (CosineDistance/
        // CosineSimilarity/Dot/EqualsWithEps/EuclideanDistance/JaccardDistance/ManhattanDistance/
        // SimpleHammingDistance), the reduce_float triple (Entropy/LogEntropy/ShannonEntropy), the
        // 3 bp rows that reduce their own gradient (reduce_mean_bp/reduce_norm1_bp/reduce_sum_bp)
        // and biasadd_bp/maximum_bp/minimum_bp, each a REDUCTION row because their gradient to the
        // broadcast operand sums over the broadcast axes. The family wave adds the indexreduce
        // pair (FirstIndex/LastIndex) and the reduce_float absolute trio (AMean/NormFrobenius/NormP),
        // plus the reduce_same absolute triple (ASum/AMax/AMin) and the fused/layer rms
        // backward's gradient-sum rows (layer_norm_bp/fused_layer_norm_bp also reduce the
        // broadcast gain's gradient; rms_norm_bp folds gain*gain*x*x).
        assertEquals(66, reductions, report);
        // ADR-0141 M3's prior 6 (softmax, log_softmax, layer_norm, fused_layer_norm, rms_norm and
        // skip_rms_norm) plus softmax_bp, whose gradient is itself a normalization program over the
        // forward softmax output, and the family wave's three backward rows (layer_norm_bp/
        // fused_layer_norm_bp/rms_norm_bp), each a normalization program over its forward's state,
        // and batchnorm_bp/log_softmax_bp, which recompute their forward's statistics, plus
        // l2_normalize (one sum-of-squares pass) and lrn (ADR-0159's LRN expansion, whose window
        // geometry is NormContract args rather than a pass list), and lrn_bp (its backward,
        // LRN_BP: the same window args with gradO as the one parameter), plus adjust_contrast and
        // adjust_contrast_v2 (NormContract's adjustContrastProgram: a per-channel spatial mean,
        // then (x - mean) * factor + mean).
        assertEquals(18, normalizations, report);

        // These native resolved flags compare the actual hash lookup with the
        // registry-owned primary object; no Java registry mutation/export is needed.
        // LegacyOpTypeCodes.h TRANSFORM_STRICT = 2, PAIRWISE = 6; the canonical native
        // TRANSFORM_STRICT_OPS numbers are Tanh=29, Sigmoid=26, HardSigmoid=36 and the
        // PAIRWISE_TRANSFORM_OPS numbers Mod=23, Atan2=16, FloorDiv=18, ReverseDivide=11,
        // ReverseSubtract=5, SquaredSubtract=20.
        final int BROADCAST = 15;
        final int BROADCAST_BOOL = 16;
        final int PAIRWISE_BOOL_FAMILY = 18;
        final int LEGACY_TRANSFORM_ANY = 19;
        Map<String, String> expectedAliases = new HashMap<>();
        expectedAliases.put(legacyTuple(TRANSFORM_STRICT, 29), "tanh");
        expectedAliases.put(legacyTuple(TRANSFORM_STRICT, 26), "sigmoid");
        expectedAliases.put(legacyTuple(TRANSFORM_STRICT, 36), "hardsigmoid");
        expectedAliases.put(legacyTuple(PAIRWISE, 23), "mod");
        // PAIRWISE opNums 0-9 (PairwiseTransform family): the same declarables the BROADCAST
        // family 15 aliases to, through PAIRWISE's own (family, opNum) tuples.
        expectedAliases.put(legacyTuple(PAIRWISE, 0), "add");
        expectedAliases.put(legacyTuple(PAIRWISE, 1), "assign");
        expectedAliases.put(legacyTuple(PAIRWISE, 2), "divide");
        expectedAliases.put(legacyTuple(PAIRWISE, 3), "multiply");
        expectedAliases.put(legacyTuple(PAIRWISE, 5), "reversesubtract");
        expectedAliases.put(legacyTuple(PAIRWISE, 6), "subtract");
        expectedAliases.put(legacyTuple(PAIRWISE, 7), "maximum");
        expectedAliases.put(legacyTuple(PAIRWISE, 8), "minimum");
        expectedAliases.put(legacyTuple(PAIRWISE, 9), "assign");
        expectedAliases.put(legacyTuple(PAIRWISE, 16), "tf_atan2");
        expectedAliases.put(legacyTuple(PAIRWISE, 18), "floordiv");
        expectedAliases.put(legacyTuple(PAIRWISE, 11), "reversedivide");
        expectedAliases.put(legacyTuple(PAIRWISE, 5), "reversesubtract");
        expectedAliases.put(legacyTuple(PAIRWISE, 20), "squaredsubtract");
        // PAIRWISE FloorMod=19 runs the floormod declarable's functor (ADR-0141 M1).
        expectedAliases.put(legacyTuple(PAIRWISE, 19), "floormod");
        // PAIRWISE TruncateDiv=17, ReverseMod=21, SafeDivide=22, DivideNoNan=38, Xdivy=41, Xlogy=42
        // and Xlog1py=43 run their declarables' functors.
        expectedAliases.put(legacyTuple(PAIRWISE, 17), "truncatediv");
        expectedAliases.put(legacyTuple(PAIRWISE, 21), "reversemod");
        expectedAliases.put(legacyTuple(PAIRWISE, 22), "divide_no_nan");
        expectedAliases.put(legacyTuple(PAIRWISE, 38), "divide_no_nan");
        expectedAliases.put(legacyTuple(PAIRWISE, 41), "xdivy");
        expectedAliases.put(legacyTuple(PAIRWISE, 42), "xlogy");
        expectedAliases.put(legacyTuple(PAIRWISE, 43), "xlog1py");
        // TRANSFORM_SAME Cube=6 and TRANSFORM_STRICT RationalTanh=37, RectifiedTanh=38, Rint=48 run
        // their declarables' functors.
        expectedAliases.put(legacyTuple(TRANSFORM_SAME, 6), "cube");
        expectedAliases.put(legacyTuple(TRANSFORM_STRICT, 37), "rationaltanh");
        expectedAliases.put(legacyTuple(TRANSFORM_STRICT, 38), "rectifiedtanh");
        expectedAliases.put(legacyTuple(TRANSFORM_STRICT, 48), "rint");
        // PAIRWISE MaxPairwise=7, MinPairwise=8; TRANSFORM_BOOL Not=7; REDUCE_SAME Sum=0, Max=1,
        // Min=2, Prod=3; REDUCE_FLOAT Mean=0, Norm1=2, Norm2=3, NormMax=4, SquaredNorm=7;
        // INDEX_REDUCE IndexMax=0, IndexMin=1.
        expectedAliases.put(legacyTuple(PAIRWISE, 7), "maximum");
        expectedAliases.put(legacyTuple(PAIRWISE, 8), "minimum");
        expectedAliases.put(legacyTuple(TRANSFORM_BOOL, 7), "boolean_not");
        expectedAliases.put(legacyTuple(REDUCE_SAME, 0), "reduce_sum");
        expectedAliases.put(legacyTuple(REDUCE_SAME, 1), "reduce_max");
        expectedAliases.put(legacyTuple(REDUCE_SAME, 2), "reduce_min");
        expectedAliases.put(legacyTuple(REDUCE_SAME, 3), "reduce_prod");
        expectedAliases.put(legacyTuple(REDUCE_FLOAT, 0), "reduce_mean");
        expectedAliases.put(legacyTuple(REDUCE_FLOAT, 2), "reduce_norm1");
        expectedAliases.put(legacyTuple(REDUCE_FLOAT, 3), "reduce_norm2");
        expectedAliases.put(legacyTuple(REDUCE_FLOAT, 4), "reduce_norm_max");
        expectedAliases.put(legacyTuple(REDUCE_FLOAT, 7), "reduce_sqnorm");
        expectedAliases.put(legacyTuple(INDEX_REDUCE, 0), "argmax");
        expectedAliases.put(legacyTuple(INDEX_REDUCE, 1), "argmin");
        // IndexAbsoluteMax/IndexAbsoluteMin (the |element|-comparing legacy IndexReduce
        // opNumbers) run the exact argamax/argamin declarables' functor.
        expectedAliases.put(legacyTuple(INDEX_REDUCE, 2), "argamax");
        expectedAliases.put(legacyTuple(INDEX_REDUCE, 3), "argamin");
        // R10 coverage-reconcile campaign (legacyCentralR10IdentitiesResolve): the BROADCAST,
        // BROADCAST_BOOL and PAIRWISE_BOOL_FAMILY legacy opNumbers that run an existing canonical
        // declarable's kernel rather than their own dedicated row, plus LEGACY_TRANSFORM_ANY's one
        // Assign opNumber (every LEGACY_TRANSFORM_ANY opNum is the same one-input same-mode copy
        // "identity" already states). broadcast/IGamma and broadcast/IGammac (opNum 32/33) are not
        // their own dedicated rows any more -- igamma/igammac gained real ExprGraph bodies
        // (KernelSpecOpTable.cpp, lgamma/digamma/polygamma/igamma/igammac builder rows) and the
        // legacy BROADCAST opNumbers now alias onto them like every other consolidated functor
        // here, so they appear below rather than in legacyCentralR10IdentitiesResolve's dedicated
        // map.
        expectedAliases.put(legacyTuple(BROADCAST, 0), "add");
        expectedAliases.put(legacyTuple(BROADCAST, 1), "subtract");
        expectedAliases.put(legacyTuple(BROADCAST, 2), "multiply");
        expectedAliases.put(legacyTuple(BROADCAST, 3), "divide");
        expectedAliases.put(legacyTuple(BROADCAST, 6), "assign");
        expectedAliases.put(legacyTuple(BROADCAST, 13), "minimum");
        expectedAliases.put(legacyTuple(BROADCAST, 14), "maximum");
        expectedAliases.put(legacyTuple(BROADCAST, 18), "floormod");
        expectedAliases.put(legacyTuple(BROADCAST, 20), "reversemod");
        expectedAliases.put(legacyTuple(BROADCAST, 21), "divide_no_nan");
        expectedAliases.put(legacyTuple(BROADCAST, 23), "truncatediv");
        expectedAliases.put(legacyTuple(BROADCAST, 31), "divide_no_nan");
        expectedAliases.put(legacyTuple(BROADCAST, 32), "igamma");
        expectedAliases.put(legacyTuple(BROADCAST, 33), "igammac");
        // igamma/igammac's PAIRWISE_TRANSFORM and BROADCAST_FLOAT legacy aliases
        // (KernelSpecOpTable.cpp); SCALAR 47/48 (scalar/IGamma, scalar/IGammac) are dedicated
        // legacyScalarRow specs so tArg 0 binds as input 1.
        expectedAliases.put(legacyTuple(PAIRWISE, 39), "igamma");
        expectedAliases.put(legacyTuple(PAIRWISE, 40), "igammac");
        expectedAliases.put(legacyTuple(15, 32), "igamma");
        expectedAliases.put(legacyTuple(15, 33), "igammac");
        expectedAliases.put(legacyTuple(BROADCAST, 35), "xdivy");
        expectedAliases.put(legacyTuple(BROADCAST, 36), "xlogy");
        expectedAliases.put(legacyTuple(BROADCAST, 37), "xlog1py");
        for (int opNum : new int[] {0, 1, 2, 4, 6, 7, 8, 9, 11}) {
            String target;
            switch (opNum) {
                case 0: target = "equals"; break;
                case 1: target = "greater"; break;
                case 2: target = "less"; break;
                case 4: target = "greater_equal"; break;
                case 6: target = "not_equals"; break;
                case 7: target = "boolean_and"; break;
                case 8: target = "boolean_or"; break;
                case 9: target = "boolean_xor"; break;
                default: target = "less_equal"; break;
            }
            expectedAliases.put(legacyTuple(BROADCAST_BOOL, opNum), target);
            expectedAliases.put(legacyTuple(PAIRWISE_BOOL_FAMILY, opNum), target);
        }
        expectedAliases.put(legacyTuple(LEGACY_TRANSFORM_ANY, 0), "identity");
        // Each tuple resolves through findLegacy()'s one legacy index; no legacy op keeps a
        // descriptor-hash alias.
        assertFalse(DESCRIPTOR_ALIAS.matcher(report).find(), report);
        Matcher aliases = LEGACY_ALIAS.matcher(report);
        int aliasRows = 0;
        while (aliases.find()) {
            String tuple = legacyTuple(Integer.parseInt(aliases.group(1)), Integer.parseInt(aliases.group(2)));
            assertEquals(expectedAliases.remove(tuple), aliases.group(3), tuple + '\n' + report);
            assertEquals("1", aliases.group(4), report);
            ++aliasRows;
        }
        // 81 alias rows: the prior 83 minus SCALAR 47/48 (now dedicated legacyScalarRow rows).
        assertEquals(81, aliasRows, report);
        assertTrue(expectedAliases.isEmpty(), report);

        // Every row's scalars=[...] field (ScalarParamSpec/tArg-backed entries only) is pinned by
        // GOLDEN_SPEC_CONTRACTS; here each must also parse entry by entry, with no name repeated.
        for (Map.Entry<String, String> entry : scalarRows.entrySet()) {
            Matcher scalar = SCALAR.matcher(entry.getValue());
            StringBuilder reconstructed = new StringBuilder("[");
            Set<String> names = new HashSet<>();
            while (scalar.find()) {
                if (!names.isEmpty()) reconstructed.append(',');
                assertTrue(names.add(scalar.group(1)), "Repeated scalar " + entry.getKey() + ':' + scalar.group(1));
                reconstructed.append(scalar.group());
            }
            assertEquals(entry.getValue(), reconstructed.append(']').toString(), report);
        }
    }

    // Covers the 95 typed-legacy identities
    // (BROADCAST 31, BROADCAST_BOOL 12, BROADCAST_INT 7, PAIRWISE_BOOL 12,
    // PAIRWISE_INT 7, SCALAR_INT 7, REDUCE_BOOL 8, REDUCE_LONG 3, REDUCE3 8)
    // that VulkanLegacyOpCatalog.cpp lists per (family, opNum) with
    // no central KernelSpec row to resolve against (KernelSpecOpTable.cpp).
    // Asserts every one of the 95 tuples resolves -- either as its own
    // dedicated opRow/spec row (legacy=family:opNum) or as a legacyAlias onto
    // an existing canonical/legacy spec -- without depending on the catalog's
    // global totals: registryIndexes() above asserts those independently,
    // since those totals shift whenever KernelSpecOpTable.cpp gains or loses
    // rows. BROADCAST_INT/PAIRWISE_INT/SCALAR_INT use
    // negative family codes (LegacyOpTypeCodes.h: Vulkan-only eager-execution
    // identities with no Java DSP wire-protocol family of their own), which
    // the file's own LEGACY_ALIAS pattern does not match (its family group is
    // unsigned); this test's local aliasLine pattern allows a leading '-'.
    @Test
    public void legacyCentralR10IdentitiesResolve() {
        final int BROADCAST = 15;
        final int BROADCAST_BOOL = 16;
        final int PAIRWISE_BOOL_FAMILY = 18;
        final int REDUCE_BOOL = 10;
        final int REDUCE_LONG = 11;
        final int REDUCE3 = 12;
        final int BROADCAST_INT = -1;
        final int PAIRWISE_INT = -2;
        final int SCALAR_INT = -3;

        String report = registryReport();

        Map<String, String> dedicatedRowLegacy = new HashMap<>();
        Matcher opRows = OP_ROW.matcher(report);
        while (opRows.find()) {
            dedicatedRowLegacy.put(opRows.group(1), opRows.group(4) + ":" + opRows.group(5));
        }
        Matcher specRows = SPEC_ROW.matcher(report);
        while (specRows.find()) {
            dedicatedRowLegacy.put(specRows.group(1), specRows.group(4) + ":" + specRows.group(5));
        }

        Map<String, String> expectedDedicated = new HashMap<>();
        // BROADCAST: 14 dedicated rows (31 identities - 17 aliases below). opNum 32/33
        // (IGamma/IGammac) are not dedicated any more -- igamma/igammac (KernelSpecOpTable.cpp)
        // gained real ExprGraph bodies and the legacy BROADCAST opNumbers now alias onto them
        // like every other consolidated functor, so they are in expectedAliasTuples below instead.
        expectedDedicated.put("broadcast/ReverseDivide", BROADCAST + ":4");
        expectedDedicated.put("broadcast/ReverseSubtract", BROADCAST + ":5");
        expectedDedicated.put("broadcast/Pow", BROADCAST + ":7");
        expectedDedicated.put("broadcast/AMinPairwise", BROADCAST + ":15");
        expectedDedicated.put("broadcast/AMaxPairwise", BROADCAST + ":16");
        expectedDedicated.put("broadcast/SquaredSubtract", BROADCAST + ":17");
        expectedDedicated.put("broadcast/FloorDiv", BROADCAST + ":19");
        expectedDedicated.put("broadcast/Mod", BROADCAST + ":22");
        expectedDedicated.put("broadcast/Atan2", BROADCAST + ":26");
        expectedDedicated.put("broadcast/LogicalOr", BROADCAST + ":27");
        expectedDedicated.put("broadcast/LogicalXor", BROADCAST + ":28");
        expectedDedicated.put("broadcast/LogicalNot", BROADCAST + ":29");
        expectedDedicated.put("broadcast/LogicalAnd", BROADCAST + ":30");
        expectedDedicated.put("broadcast/PowDerivative", BROADCAST + ":34");
        // BROADCAST_BOOL / PAIRWISE_BOOL: 3 dedicated rows each (Epsilon,
        // MatchCondition, Not have no two-array canonical predicate to alias
        // onto; the other 9 of each do, and are checked as aliases below).
        expectedDedicated.put("broadcast_bool/Epsilon", BROADCAST_BOOL + ":3");
        expectedDedicated.put("broadcast_bool/MatchCondition", BROADCAST_BOOL + ":5");
        expectedDedicated.put("broadcast_bool/Not", BROADCAST_BOOL + ":10");
        expectedDedicated.put("pairwise_bool/Epsilon", PAIRWISE_BOOL_FAMILY + ":3");
        expectedDedicated.put("pairwise_bool/MatchCondition", PAIRWISE_BOOL_FAMILY + ":5");
        expectedDedicated.put("pairwise_bool/Not", PAIRWISE_BOOL_FAMILY + ":10");
        // REDUCE_BOOL: 8 dedicated rows (Any/All/IsFinite/IsInfOrNan/IsNan/IsInf/
        // IsPositive/IsNegative), each with a working (init, combine, finalize)
        // reduction triple.
        expectedDedicated.put("reduce_bool/Any", REDUCE_BOOL + ":0");
        expectedDedicated.put("reduce_bool/All", REDUCE_BOOL + ":1");
        expectedDedicated.put("reduce_bool/IsFinite", REDUCE_BOOL + ":2");
        expectedDedicated.put("reduce_bool/IsInfOrNan", REDUCE_BOOL + ":3");
        expectedDedicated.put("reduce_bool/IsNan", REDUCE_BOOL + ":4");
        expectedDedicated.put("reduce_bool/IsInf", REDUCE_BOOL + ":5");
        expectedDedicated.put("reduce_bool/IsPositive", REDUCE_BOOL + ":6");
        expectedDedicated.put("reduce_bool/IsNegative", REDUCE_BOOL + ":7");
        // REDUCE_LONG: 3 dedicated rows, also with working reduction triples.
        expectedDedicated.put("reduce_long/CountNonZero", REDUCE_LONG + ":0");
        expectedDedicated.put("reduce_long/CountZero", REDUCE_LONG + ":1");
        expectedDedicated.put("reduce_long/MatchCondition", REDUCE_LONG + ":2");
        // REDUCE3 (reduce3Pair, ADR-0141 extension): 8 dedicated rows, each with
        // a real two-data-stream (x, y) reduction triple via .reduction3()/
        // .reductionExtra() (ReduceContract.h's dataStreams/extras mechanism).
        // Every KernelExpr lane admits and builds these rows now; a lane whose
        // SDK genuinely has no primitive for a given dtype still declines with
        // its own specific reason -- never a silent fallback. See
        // Reduce3LaneParityTest for the cross-lane bit-exactness coverage.
        expectedDedicated.put("reduce3/ManhattanDistance", REDUCE3 + ":0");
        expectedDedicated.put("reduce3/EuclideanDistance", REDUCE3 + ":1");
        expectedDedicated.put("reduce3/CosineSimilarity", REDUCE3 + ":2");
        expectedDedicated.put("reduce3/Dot", REDUCE3 + ":3");
        expectedDedicated.put("reduce3/EqualsWithEps", REDUCE3 + ":4");
        expectedDedicated.put("reduce3/CosineDistance", REDUCE3 + ":5");
        expectedDedicated.put("reduce3/JaccardDistance", REDUCE3 + ":6");
        expectedDedicated.put("reduce3/SimpleHammingDistance", REDUCE3 + ":7");
        assertEquals(39, expectedDedicated.size());
        for (Map.Entry<String, String> entry : expectedDedicated.entrySet()) {
            assertEquals(entry.getValue(), dedicatedRowLegacy.get(entry.getKey()),
                    entry.getKey() + " missing its central legacy row\n" + report);
        }

        Pattern aliasLine = Pattern.compile(
                "^legacyAlias family=(-?\\d+) opNum=(\\d+) target=\"([^\"]+)\" resolved=([01])(?: placement=\\[[^\\]]*\\])?$",
                Pattern.MULTILINE);
        Set<String> aliasTuples = new HashSet<>();
        Matcher aliasMatcher = aliasLine.matcher(report);
        while (aliasMatcher.find()) {
            aliasTuples.add(aliasMatcher.group(1) + ":" + aliasMatcher.group(2) + "->" + aliasMatcher.group(3)
                    + "=" + aliasMatcher.group(4));
        }

        List<String> expectedAliasTuples = Arrays.asList(
                // BROADCAST (15): plain arithmetic + pairwise-functor ops that run the
                // same kernel as an existing two-array declarable.
                BROADCAST + ":0->add=1", BROADCAST + ":1->subtract=1", BROADCAST + ":2->multiply=1",
                BROADCAST + ":3->divide=1", BROADCAST + ":6->assign=1", BROADCAST + ":13->minimum=1",
                BROADCAST + ":14->maximum=1", BROADCAST + ":18->floormod=1", BROADCAST + ":20->reversemod=1",
                BROADCAST + ":21->divide_no_nan=1", BROADCAST + ":23->truncatediv=1",
                BROADCAST + ":31->divide_no_nan=1", BROADCAST + ":35->xdivy=1", BROADCAST + ":36->xlogy=1",
                BROADCAST + ":37->xlog1py=1",
                // IGamma/IGammac (opNum 32/33): the same consolidation onto the canonical
                // igamma/igammac rows described above expectedDedicated.
                BROADCAST + ":32->igamma=1", BROADCAST + ":33->igammac=1",
                // BROADCAST_BOOL / PAIRWISE_BOOL (9 each): comparison/logical ops that run
                // the same two-array kernel as an existing predicate declarable.
                BROADCAST_BOOL + ":0->equals=1", BROADCAST_BOOL + ":1->greater=1", BROADCAST_BOOL + ":2->less=1",
                BROADCAST_BOOL + ":4->greater_equal=1", BROADCAST_BOOL + ":6->not_equals=1",
                BROADCAST_BOOL + ":7->boolean_and=1", BROADCAST_BOOL + ":8->boolean_or=1",
                BROADCAST_BOOL + ":9->boolean_xor=1", BROADCAST_BOOL + ":11->less_equal=1",
                PAIRWISE_BOOL_FAMILY + ":0->equals=1", PAIRWISE_BOOL_FAMILY + ":1->greater=1",
                PAIRWISE_BOOL_FAMILY + ":2->less=1", PAIRWISE_BOOL_FAMILY + ":4->greater_equal=1",
                PAIRWISE_BOOL_FAMILY + ":6->not_equals=1", PAIRWISE_BOOL_FAMILY + ":7->boolean_and=1",
                PAIRWISE_BOOL_FAMILY + ":8->boolean_or=1", PAIRWISE_BOOL_FAMILY + ":9->boolean_xor=1",
                PAIRWISE_BOOL_FAMILY + ":11->less_equal=1",
                // SCALAR_INT / PAIRWISE_INT / BROADCAST_INT (7 each): Vulkan-only negative
                // family codes (LegacyOpTypeCodes.h) that reuse the same bitwise/shift
                // canonical rows as the positive-family scalar int ops.
                SCALAR_INT + ":0->shift_bits=1", SCALAR_INT + ":1->rshift_bits=1",
                SCALAR_INT + ":2->cyclic_shift_bits=1", SCALAR_INT + ":3->cyclic_rshift_bits=1",
                SCALAR_INT + ":4->bitwise_and=1", SCALAR_INT + ":5->bitwise_or=1",
                SCALAR_INT + ":6->bitwise_xor=1",
                PAIRWISE_INT + ":0->shift_bits=1", PAIRWISE_INT + ":1->rshift_bits=1",
                PAIRWISE_INT + ":2->cyclic_shift_bits=1", PAIRWISE_INT + ":3->cyclic_rshift_bits=1",
                PAIRWISE_INT + ":4->bitwise_and=1", PAIRWISE_INT + ":5->bitwise_or=1",
                PAIRWISE_INT + ":6->bitwise_xor=1",
                BROADCAST_INT + ":0->shift_bits=1", BROADCAST_INT + ":1->rshift_bits=1",
                BROADCAST_INT + ":2->cyclic_shift_bits=1", BROADCAST_INT + ":3->cyclic_rshift_bits=1",
                BROADCAST_INT + ":4->bitwise_and=1", BROADCAST_INT + ":5->bitwise_or=1",
                BROADCAST_INT + ":6->bitwise_xor=1");
        assertEquals(56, expectedAliasTuples.size());
        for (String expected : expectedAliasTuples) {
            assertTrue(aliasTuples.contains(expected), "missing legacyAlias " + expected + "\n" + report);
        }
    }

    @Test
    public void everyFusedChainCodeIsBound() {
        String report = registryReport();

        Map<Integer, String> expected = expectedFusedBindings();
        Matcher fused = FUSED_ROW.matcher(report);
        int rows = 0;
        while (fused.find()) {
            int code = Integer.parseInt(fused.group(1));
            String binding = expected.remove(code);
            assertNotNull(binding, "Unexpected or repeated FUSED code " + code + '\n' + report);
            String member = fused.group(2);
            assertEquals(binding, member + " -> " + fused.group(3) + " inputs=" + fused.group(5)
                    + " scalars=" + fused.group(6), "FUSED binding drifted: code " + code + '\n' + report);
            assertEquals("1", fused.group(4), report);
            // Full builds compile the fused kernels for every float storage type.
            assertEquals(FLOAT, fused.group(7), report);
            assertEquals(FUSED_AUTHORITY + member, fused.group(8), report);
            ++rows;
        }
        assertTrue(expected.isEmpty(), "Unbound FUSED codes " + expected.keySet() + '\n' + report);
        assertEquals(47, rows, report);
    }

    @Test
    public void expressionPrimitiveMetadataPreservesOrdinals() {
        String report = registryReport();
        // Independently specified published ordinals 0..34, I2's 13 additions, then ADR-0141 M1's tan
        // and its integer-only ops, then the ADR-0141 RNG contract's mul_hi (the 32x32->64 widening
        // multiply's high half, Philox's philoxBlock step) and position_word (a zero-arity leaf:
        // the destination element's own flat linear output index, low or high 32-bit half selected
        // by ExprNode.index -- the Philox4x32-10 mixing network's counter words, ADR-0126/ADR-0141).
        // Both are KernelComputeType::INTEGRAL-only, like every other bitwise/shift primitive above.
        // Then remainder (sd_remainder: IEEE-754 over float storage, ties-away-from-zero DIV over
        // integer storage) and the integral-only rotl/rotr (platformmath.h's sdRotateBits, the
        // cyclic_shift_bits/cyclic_rshift_bits bodies), all three binary. Then the gamma-family
        // unary/binary intrinsics lgamma/digamma/polygamma/igamma/igammac (templatemath.h
        // sd_lgamma/sd_igamma/sd_igammac, gammaMathFunc.h diGammaScalar/polyGamma) and the
        // ExprOp::BOUNDED_LOOP control-flow construct's three primitives -- bounded_loop (a
        // zero-arity loop-open marker), loop_result (the one-input value a lane reads back out)
        // and loop_carried (a zero-arity reference to the loop's own carried accumulator) --
        // IGAMMA/IGAMMAC's data-dependent series/continued-fraction convergence loop composes
        // through these rather than a fixed unroll (KernelSpecOpTable.cpp). Then input_shifted (a
        // zero-arity leaf reading another input's element through the OP_TRAIT_OFFSET_READ offset,
        // mergeadd/mergemax's own row) and bitcast (a one-input storage reinterpretation, no value
        // conversion). Then truth (70): native truthiness, the one-input boolean primitive truthy()
        // emits (KernelExpr.h ExprOp::TRUTH). Then exp_scaled (71): binary exp(x) * 2^scale as one
        // fused Cody-Waite exp (KernelExpr.h ExprOp::EXP_SCALED), the token sinh/cosh's narrow-width
        // compositions reach instead of calling expCore with a hidden extra scale. Then the three
        // zero-arity lane-bound leaves output_coord (72), input_gather (73) and reduce_position (74),
        // and the unary fast_exp (75) and fast_exp_approx (76) (KernelExpr.h ExprOp::FAST_EXP*).
        // Then fma (77): ternary a*b+c, one IEEE single rounding (KernelExpr.h ExprOp::FMA),
        // contractFmaSumGraph's SERIAL_FMA K-step. Then convert (78) and sqrt_seed (79), and
        // output_extent (80): the zero-arity lane-bound leaf that is the extent of one output axis (the bound
        // output_coord's coordinate stays below), appended so every ordinal above stays stable. Last, log10 (81)
        // and log2 (82), the raw libm base-10 and base-2 logarithms (ADR-0179 leaves, like log), and
        // input_last_axis_at (83), the read at a computed last-axis coordinate that the central dispatcher
        // resolves into an input_gather (KernelExpr.h ExprOp::INPUT_LAST_AXIS_AT).
        String[] expectedNames = {
                "input", "scalar", "const", "neg", "abs", "exp", "log", "sqrt", "tanh",
                "sin", "cos", "erf", "floor", "ceil", "round", "not", "add", "sub", "mul",
                "div", "pow", "min", "max", "lt", "le", "gt", "ge", "eq", "ne", "and", "or",
                "select", "storage_round", "expm1", "log1p", "erfc", "atan2", "fmod", "rint",
                "asin", "acos", "atan", "sinh", "cosh", "asinh", "acosh", "atanh", "trunc", "tan",
                "bit_and", "bit_or", "bit_xor", "bit_not", "shl", "shr", "mul_hi", "position_word",
                "remainder", "rotl", "rotr", "lgamma", "digamma", "polygamma", "igamma", "igammac",
                "bounded_loop", "loop_result", "loop_carried", "input_shifted", "bitcast", "truth",
                "exp_scaled", "output_coord", "input_gather", "reduce_position", "fast_exp",
                "fast_exp_approx", "fma", "convert", "sqrt_seed", "output_extent",
                "log10", "log2", "input_last_axis_at", "input_extent", "arg_param", "scalar_integral",
                "words_to_64", "high_word_64"
        };
        Matcher primitives = EXPR_OP.matcher(report);
        int ordinal = 0;
        while (primitives.find()) {
            assertTrue(ordinal < expectedNames.length, "Unexpected expression primitive row:\n" + report);
            assertEquals(ordinal, Integer.parseInt(primitives.group(1)), report);
            assertEquals(expectedNames[ordinal], primitives.group(2), report);
            // position_word (56) is the one zero-arity leaf appended after the binary ops; mul_hi
            // (55) falls into the existing ">= 49, != 52" binary bucket alongside bit_and/bit_or/
            // bit_xor/shl/shr (bit_not at 52 is the bucket's one unary exception), now bounded
            // above at 59 (rotr) so it does not swallow polygamma/igamma/igammac (62-64) by an
            // unbounded ">= 49" reach. bounded_loop (65), loop_carried (67) and input_shifted (68)
            // are the three new zero-arity leaves; loop_result (66) and bitcast (69) are unary,
            // like lgamma/digamma (60/61) above them; polygamma/igamma/igammac (62-64) and
            // exp_scaled (71) are binary. fma (77) is ternary, like select (31).
            // convert (78, ADR-0165 step 2, KernelExpr.h) is unary and non-boolean like
            // bitcast (69) above it, so it needs no bucket of its own: it falls through
            // to the trailing unary default and is absent from expectedBoolean below.
            // sqrt_seed (79, KernelExpr.h ExprOp::SQRT_SEED) is unary and non-boolean
            // the same way: the lane's own square-root seed exprComposition(SQRT) refines.
            // output_extent (80, KernelExpr.h ExprOp::OUTPUT_EXTENT) is the fourth zero-arity
            // lane-bound leaf (with output_coord 72, input_gather 73, reduce_position 74) and not
            // boolean: a count, with both an integral and a float meaning.
            // log10 (81) and log2 (82, KernelExpr.h) are unary libm leaves like log (6), and
            // input_last_axis_at (83) is unary too: its one child is the INT64 coordinate it reads at. None is
            // boolean, so all three fall through to the trailing unary default.
            // input_extent (84), arg_param (85) and scalar_integral (86, KernelExpr.h) are zero-arity leaves: the
            // two values of the call the central restatement turns into the runtime integral scalar, and that scalar.
            // words_to_64 (87) is binary and high_word_64 (88) unary (KernelExpr.h): the word pair a 64-bit integer
            // computed on UINT32 words enters and leaves its storage through. Neither is boolean.
            int expectedArity = (ordinal <= 2 || ordinal == 56 || ordinal == 65 || ordinal == 67 || ordinal == 68
                    || (ordinal >= 72 && ordinal <= 74) || ordinal == 80 || (ordinal >= 84 && ordinal <= 86))
                    ? 0
                    : (ordinal == 31 || ordinal == 77) ? 3
                    : ((ordinal >= 16 && ordinal <= 30) || ordinal == 36 || ordinal == 37
                            || (ordinal >= 49 && ordinal <= 59 && ordinal != 52)
                            || (ordinal >= 62 && ordinal <= 64) || ordinal == 71 || ordinal == 87) ? 2
                    : 1;
            // not (15), the comparisons and and/or (23-30), and truth (70).
            boolean expectedBoolean = ordinal == 15 || (ordinal >= 23 && ordinal <= 30) || ordinal == 70;
            assertEquals(expectedArity, Integer.parseInt(primitives.group(3)), report);
            assertEquals(expectedBoolean ? "1" : "0", primitives.group(4), report);
            ++ordinal;
        }
        assertEquals(expectedNames.length, ordinal, "Missing expression primitive metadata:\n" + report);
    }

    private static final Pattern PROGRAM_CONDITION_LINE =
            Pattern.compile("^PROGRAM_CONDITION (\\d+) ([A-Z][A-Z0-9_]*) (ROW|DTYPE|SHAPE|LANE)$");
    private static final Pattern PROGRAM_CONDITION_TOTAL_LINE = Pattern.compile("^PROGRAM_CONDITION_TOTAL (\\d+)$");

    /**
     * The program-condition vocabulary, whole. The catalog's {@code program_conditions} section has one
     * {@code PROGRAM_CONDITION <ordinal> <name> <source>} line per ProgramPrimitives.h {@code ProgramCondition}, ordinals
     * from 0 without a gap, then {@code PROGRAM_CONDITION_TOTAL}. It must equal {@link ProgramConditionSources#SOURCES}
     * entry for entry, in order. KernelPrimitiveConformanceTest's ROWFACTS_LANE comparison could not hold this. It sees
     * only the LANE-sourced conditions, so a missing ROW, DTYPE or SHAPE entry (MATMUL_STAGED_RETYPES_SCRATCH) never
     * reached it. It also runs only in a batch that selects rowFactLinesAreWellFormed, which no gate does, so three
     * conditions went missing from the table unseen. This check covers every source and runs on every gate pass
     * (kernelspec_gate.sh runs this class). A library without the section fails: catalogSectionReport throws for an
     * unknown section.
     */
    @Test
    public void programConditionVocabularyMatchesNative() {
        String section = KernelSpecContract.catalogSectionReport("program_conditions");
        assertFalse(section.contains("PROGRAM_CONDITION_ERROR core"), "the program_conditions section threw:\n" + section);
        List<String> rendered = new ArrayList<>();
        Integer total = null;
        for (String line : section.split("\n")) {
            if (line.isEmpty()) continue;
            Matcher condition = PROGRAM_CONDITION_LINE.matcher(line);
            if (condition.matches()) {
                assertNull(total, "a PROGRAM_CONDITION line after the total: " + line);
                assertEquals(rendered.size(), Integer.parseInt(condition.group(1)),
                        "PROGRAM_CONDITION ordinals must run from 0 without a gap: " + line);
                rendered.add(condition.group(2) + " " + condition.group(3));
                continue;
            }
            Matcher count = PROGRAM_CONDITION_TOTAL_LINE.matcher(line);
            if (count.matches()) {
                assertNull(total, "a second PROGRAM_CONDITION_TOTAL line: " + line);
                total = Integer.valueOf(count.group(1));
                continue;
            }
            fail("a malformed line in the program_conditions section: " + line);
        }
        assertNotNull(total, "the program_conditions section rendered no total:\n" + section);
        assertEquals(total.intValue(), rendered.size(), "PROGRAM_CONDITION_TOTAL is not the line count:\n" + section);

        List<String> expected = new ArrayList<>();
        for (Map.Entry<String, String> entry : ProgramConditionSources.SOURCES.entrySet()) {
            expected.add(entry.getKey() + " " + entry.getValue());
        }
        List<String> differences = new ArrayList<>();
        for (int i = 0; i < Math.max(expected.size(), rendered.size()); i++) {
            String want = i < expected.size() ? expected.get(i) : "(none)";
            String got = i < rendered.size() ? rendered.get(i) : "(none)";
            if (!want.equals(got)) {
                differences.add("ordinal " + i + ": native " + got + ", ProgramConditionSources " + want);
            }
        }
        int shown = Math.min(20, differences.size());
        assertTrue(differences.isEmpty(), differences.size() + " program-condition difference(s) between the artifact "
                + "and ProgramConditionSources (a new condition is appended there in native order); first " + shown
                + ":\n" + String.join("\n", differences.subList(0, shown)));
    }

    @Test
    public void signatureNotesAreWellFormed() {
        String report = registryReport();
        Matcher specs = SPEC_ROW.matcher(report);
        while (specs.find()) {
            String signatures = specs.group(15);
            Matcher signature = SIGNATURE.matcher(signatures);
            StringBuilder reconstructed = new StringBuilder();
            while (signature.find()) {
                if (reconstructed.length() != 0) reconstructed.append(',');
                reconstructed.append(signature.group());
            }
            assertEquals(signatures, reconstructed.toString(), "Malformed signatures for " + specs.group(1));
        }
    }

    // FusedElemOp code -> "<member> -> <target spec> inputs=[...] scalars=[...]".
    private static Map<Integer, String> expectedFusedBindings() {
        String unary = "[CHAIN_VALUE]";
        String binary = "[CHAIN_VALUE,SECONDARY]";
        Map<Integer, String> bindings = new TreeMap<>();
        bindFused(bindings, 0, "FUSED_ADD", "add", binary, "[]");
        bindFused(bindings, 1, "FUSED_SUB", "subtract", binary, "[]");
        bindFused(bindings, 2, "FUSED_MUL", "multiply", binary, "[]");
        bindFused(bindings, 3, "FUSED_DIV", "divide", binary, "[]");
        bindFused(bindings, 10, "FUSED_RELU", "relu", unary, "[FIXED(0)]");
        bindFused(bindings, 11, "FUSED_SIGMOID", "sigmoid", unary, "[]");
        bindFused(bindings, 12, "FUSED_TANH", "tanh", unary, "[]");
        bindFused(bindings, 13, "FUSED_GELU", "transform_strict/GELU", unary, "[]");
        bindFused(bindings, 14, "FUSED_EXP", "transform_strict/Exp", unary, "[]");
        bindFused(bindings, 15, "FUSED_LOG", "transform_strict/Log", unary, "[]");
        bindFused(bindings, 16, "FUSED_ABS", "transform_same/Abs", unary, "[]");
        bindFused(bindings, 17, "FUSED_NEG", "transform_same/Neg", unary, "[]");
        bindFused(bindings, 18, "FUSED_SQUARE", "transform_same/Square", unary, "[]");
        bindFused(bindings, 19, "FUSED_SQRT", "transform_float/Sqrt", unary, "[]");
        // fusedElementwiseChainMath.h applies Swish with params == nullptr: native's beta = 1.
        bindFused(bindings, 20, "FUSED_SWISH", "transform_strict/Swish", unary, "[FIXED(1)]");
        bindFused(bindings, 21, "FUSED_SILU", "silu", unary, "[]");
        bindFused(bindings, 22, "FUSED_MISH", "transform_strict/Mish", unary, "[]");
        bindFused(bindings, 23, "FUSED_RSQRT", "transform_float/RSqrt", unary, "[]");
        bindFused(bindings, 24, "FUSED_RECIPROCAL", "transform_same/Reciprocal", unary, "[]");
        bindFused(bindings, 25, "FUSED_SIGN", "transform_same/Sign", unary, "[]");
        bindFused(bindings, 26, "FUSED_ERF", "transform_strict/Erf", unary, "[]");
        bindFused(bindings, 27, "FUSED_ERFC", "transform_strict/Erfc", unary, "[]");
        bindFused(bindings, 28, "FUSED_LOG1P", "transform_strict/Log1p", unary, "[]");
        bindFused(bindings, 29, "FUSED_CEIL", "transform_same/Ceiling", unary, "[]");
        // clipbyvalue's canonical row (KernelSpecPilots.cpp) binds its bounds as real
        // inputs 1 and 2 (scalarBoundInput(1)/(2)), not as tArg-backed ScalarParamSpec
        // entries, so the FUSED_CLIP member's profile carries them as inputs, not scalars.
        bindFused(bindings, 30, "FUSED_CLIP", "clipbyvalue", "[CHAIN_VALUE,CLIP_MIN,CLIP_MAX]", "[]");
        bindFused(bindings, 31, "FUSED_LEAKY_RELU", "scalar/LeakyRELU", binary, "[]");
        bindFused(bindings, 32, "FUSED_FLOOR", "transform_same/Floor", unary, "[]");
        bindFused(bindings, 33, "FUSED_ROUND", "transform_same/Round", unary, "[]");
        bindFused(bindings, 34, "FUSED_SIN", "transform_strict/Sin", unary, "[]");
        bindFused(bindings, 35, "FUSED_COS", "transform_strict/Cosine", unary, "[]");
        bindFused(bindings, 36, "FUSED_ELU", "elu", unary, "[FIXED(1)]");
        bindFused(bindings, 37, "FUSED_SELU", "transform_strict/SELU", unary, "[]");
        bindFused(bindings, 38, "FUSED_SOFTPLUS", "transform_strict/SoftPlus", unary, "[]");
        bindFused(bindings, 39, "FUSED_SOFTSIGN", "transform_strict/SoftSign", unary, "[]");
        bindFused(bindings, 40, "FUSED_HARD_SIGMOID", "hardsigmoid", unary, "[]");
        bindFused(bindings, 41, "FUSED_HARDTANH", "transform_strict/HardTanh", unary, "[]");
        // RELU6's threshold binds the SECONDARY role (the same role LEAKY_RELU's alpha binds,
        // FusionPass.cpp's fusedChainStep `s` parameter), carried as a per-member constant
        // (FusedChainSecondaryPolicy::FUSED_SECONDARY_CONSTANT) rather than a FIXED input --
        // ADR-0141.
        bindFused(bindings, 42, "FUSED_RELU6", "scalar/RELU6", binary, "[]");
        bindFused(bindings, 50, "FUSED_MIN", "minimum", binary, "[]");
        bindFused(bindings, 51, "FUSED_MAX", "maximum", binary, "[]");
        bindFused(bindings, 52, "FUSED_MOD", "mod", binary, "[]");
        bindFused(bindings, 53, "FUSED_ATAN2", "tf_atan2", binary, "[]");
        bindFused(bindings, 54, "FUSED_FLOORDIV", "floordiv", binary, "[]");
        bindFused(bindings, 55, "FUSED_REVERSE_DIV", "reversedivide", binary, "[]");
        bindFused(bindings, 56, "FUSED_REVERSE_SUB", "reversesubtract", binary, "[]");
        bindFused(bindings, 57, "FUSED_SQUARED_SUB", "squaredsubtract", binary, "[]");
        bindFused(bindings, 58, "FUSED_MUL_NO_NAN", "fused_elementwise_chain/MUL_NO_NAN", binary, "[]");
        bindFused(bindings, 59, "FUSED_POW", "Pow", binary, "[]");
        return bindings;
    }

    private static void bindFused(Map<Integer, String> bindings, int code, String member, String target,
                                  String inputs, String scalars) {
        assertNull(bindings.put(code, member + " -> " + target + " inputs=" + inputs + " scalars=" + scalars));
    }

    // A body's operand alignments and output specs, rendered only when the spec declares them:
    // the default places every operand from the right into one output in input 0's type.
    private static String layout(String alignments, String outputs) {
        return (alignments.isEmpty() ? "" : " alignments=[" + alignments + ']')
                + (outputs.isEmpty() ? "" : " outputs=[" + outputs + ']');
    }

    // Key of a legacyAlias report row: the legacy (family, opNum) tuple.
    private static String legacyTuple(int family, int opNum) {
        return family + "/" + opNum;
    }

    // One line per (row, dtype, shape-variant, mode) cell, appended after the COVERAGE
    // section by NativeOps_dsp_shared.cpp's runKernelSpecCatalogCheck:
    //   REFERENCE_CELL <row> <dtype> <variant> <mode> <verdict> kind=<RowProgramKind> [detail]
    private static final Pattern REFERENCE_CELL = Pattern.compile(
            "^REFERENCE_CELL (\\S+) (\\S+) (\\S+) (\\S+) (\\S+) kind=(\\S+)(?: (.*))?$");

    // ADR-0141 Phase 1 reference-interpreter lane (libnd4j/include/graph/reference/):
    // RefWholeLane / RefStreamedLane replay every registered row's sample instance and are
    // diffed bit-exact against each other and against the row's own native op. This is a NEW
    // oracle built to surface central bugs, not a gate expected to pass clean on day one --
    // MISMATCH/MODE_DIVERGENCE/CONTRACT_VIOLATION findings are triaged as real bugs (in the
    // op, the central templates, or the reference lane itself), never weakened into an
    // allow-list or a narrowed assertion to make this test green.
    @Test
    public void referenceLaneAgreesWithNative() {
        // Every row sample executed: batch-shared when run_test_batch.sh wrote the report, rendered here otherwise.
        String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.REFERENCE);
        assertFalse(report.contains("REFERENCE_ERROR"), report);

        // The reference lane runs on every artifact, CUDA included (ReferenceLaneHarness.h: GPU-compiled
        // lanes need the same oracle), and formatKernelReferenceLaneReport never emits REFERENCE_SKIPPED
        // anymore. The token is tolerated only defensively, as a historical string; it is not expected.
        if (report.contains("REFERENCE_SKIPPED")) {
            return;
        }

        List<String> cellLines = new ArrayList<>();
        for (String line : report.split("\n")) {
            if (line.startsWith("REFERENCE_CELL ")) cellLines.add(line);
        }
        assertFalse(cellLines.isEmpty(), "expected at least one REFERENCE_CELL line in:\n" + report);
        Map<String, String> cellDetails = referenceCellDetails(report);

        Set<String> phaseOneKinds = new HashSet<>(Arrays.asList(
                "MAP", "CAST", "REDUCE", "NORM", "MATMUL", "FILL", "SCALAR_FILL",
                "LAYOUT", "EYE", "SHAPE_METADATA", "DTYPE_LIMIT", "LINSPACE", "ARITHMETIC_SEQUENCE"));
        Map<String, Integer> nonSkippedPerKind = new TreeMap<>();
        // The whole presentation's cells that matched native bit for bit (and, by the harness, the streamed
        // presentation's bits), per RowProgramKind: the kinds a whole-tensor program needs the tensorized carried
        // region (and the serial scans / ordered sorts) for.
        Map<String, Integer> wholeMatchesPerKind = new TreeMap<>();

        for (String line : cellLines) {
            Matcher m = REFERENCE_CELL.matcher(line);
            assertTrue(m.matches(), "malformed REFERENCE_CELL line: " + line);
            String verdict = m.group(5);
            String kind = m.group(6);
            String verdictKey = verdict.contains(":") ? verdict.substring(0, verdict.indexOf(':')) : verdict;
            if (m.group(4).equals("whole") && verdict.equals("MATCH")) wholeMatchesPerKind.merge(kind, 1, Integer::sum);
            if (!verdictKey.equals("SAMPLE_INVALID") && !verdictKey.equals("NO_PROGRAM")) {
                nonSkippedPerKind.merge(kind, 1, Integer::sum);
            }
        }

        assertNoReferenceLaneHardFailures(referenceLaneHardFailures(report));

        for (String kind : phaseOneKinds) {
            assertTrue(nonSkippedPerKind.getOrDefault(kind, 0) > 0,
                    "expected at least one non-skipped reference-lane cell for Phase 1 kind " + kind
                    + "; report:\n" + report);
        }

        // RefWholeLane declares the TensorizedCarriedRegionProvider and the serial scans and ordered sorts a
        // whole-tensor program asks for (ReferenceKernelLane.h), so the whole presentation SERVES the rows that
        // need them -- it no longer declines them -- and the harness above held every such cell to native's bits
        // and to the streamed presentation's. A decline for lacking the provider or a serial scan on a whole cell
        // is therefore a regression of that capability, whatever kind the row is.
        for (Map.Entry<String, String> detail : cellDetails.entrySet()) {
            if (!detail.getKey().endsWith(" whole")) continue;
            assertFalse(detail.getValue().contains("declares no TensorizedCarriedRegionProvider"),
                    "the reference lane's whole presentation declined " + detail.getKey()
                    + " for lacking the tensorized carried region: " + detail.getValue());
            assertFalse(detail.getValue().contains("has no serial AFFINE scan primitive")
                            || detail.getValue().contains("has no serial scan primitive"),
                    "the reference lane's whole presentation declined " + detail.getKey()
                    + " for lacking a serial scan: " + detail.getValue());
        }
        for (String kind : new String[] {"SCAN", "ORDER", "RECURRENT_SCAN", "DENSE_RECURRENCE"}) {
            assertTrue(wholeMatchesPerKind.getOrDefault(kind, 0) > 0,
                    "expected the reference lane's whole presentation to MATCH native on at least one " + kind
                    + " cell (it declares the tensorized carried region and the serial scans); report:\n" + report);
        }
    }

    /** Comma-separated registered row names whose reference-lane cells {@link #referenceLaneAgreesWithNativeForRows}
     *  checks ({@code NativeOps#kernelSpecReferenceLaneRowsReport}), without the whole-catalog sweep
     *  {@link #referenceLaneAgreesWithNative} pays. Unset, that test does not run. */
    private static final String REFERENCE_ROWS_PROPERTY = "kernelspec.reference.rows";

    // The named rows' reference-lane cells alone, held to the same hard-failure rules as the whole catalog's
    // (referenceLaneHardFailures). The census assertions of referenceLaneAgreesWithNative (a non-skipped cell per
    // Phase 1 kind, a whole MATCH per carried-region kind) describe the whole catalog, not a selection, so they stay
    // there. The report is printed: its MATCH_BOUND / DIVERGENT_DECLARED cells and detail lines are the evidence a
    // row selection is run for.
    @Test
    public void referenceLaneAgreesWithNativeForRows() {
        String rows = System.getProperty(REFERENCE_ROWS_PROPERTY, "").trim();
        assumeTrue(!rows.isEmpty(), "-D" + REFERENCE_ROWS_PROPERTY + "=<row,...> names the rows to check");
        String report = Nd4j.getNativeOps().kernelSpecReferenceLaneRowsReport(rows);
        assertFalse(report.startsWith("REFERENCE_ERROR"), "rows " + rows + ": " + report);
        System.out.println(report);
        assertTrue(report.contains("REFERENCE_CELL "),
                "expected at least one REFERENCE_CELL line for rows " + rows + ":\n" + report);
        assertNoReferenceLaneHardFailures(referenceLaneHardFailures(report));
    }

    // "<row> <dtype> <variant> <mode>" -> the cell's REFERENCE_CELL_DETAIL reasons (the violated contract, the
    // decline or the native error), joined in report order.
    private static Map<String, String> referenceCellDetails(String report) {
        Map<String, String> cellDetails = new HashMap<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("REFERENCE_CELL_DETAIL ")) continue;
            String[] parts = line.split(" ", 6);
            if (parts.length == 6)
                cellDetails.merge(parts[1] + " " + parts[2] + " " + parts[3] + " " + parts[4], parts[5],
                        (earlier, later) -> earlier + "\n    " + later);
        }
        return cellDetails;
    }

    // The hard failures of a reference-lane report (whole catalog or a row selection): each MISMATCH /
    // MODE_DIVERGENCE / CONTRACT_VIOLATION / LANE_THREW / NATIVE_THREW cell with its detail lines, and each
    // UNFAITHFUL / REPLAY_FAILED RowGraph. Every REFERENCE_CELL line must be well formed on the way.
    private static List<String> referenceLaneHardFailures(String report) {
        Map<String, String> cellDetails = referenceCellDetails(report);
        List<String> hardFailures = new ArrayList<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("REFERENCE_CELL ")) continue;
            Matcher m = REFERENCE_CELL.matcher(line);
            assertTrue(m.matches(), "malformed REFERENCE_CELL line: " + line);
            String verdict = m.group(5);
            String kind = m.group(6);
            String verdictKey = verdict.contains(":") ? verdict.substring(0, verdict.indexOf(':')) : verdict;
            // SAMPLE_INVALID: the row's sample instance never built (its shape function threw or every
            // output was empty), so no slot was dispatched and no RowProgramKind exists -- exactly
            // those cells carry kind=n/a, with the reason on a separate REFERENCE_CELL_DETAIL line.
            assertEquals(verdictKey.equals("SAMPLE_INVALID"), "n/a".equals(kind),
                    "kind=n/a must mark exactly the SAMPLE_INVALID cells: " + line);

            // NATIVE_THREW is only reported for a lane that ran: the spec admits an instance the native
            // op (the baseline) rejects, an over-claimed contract like any other disagreement with native.
            if (verdictKey.equals("MISMATCH") || verdictKey.equals("MODE_DIVERGENCE")
                    || verdictKey.equals("CONTRACT_VIOLATION") || verdictKey.equals("LANE_THREW")
                    || verdictKey.equals("NATIVE_THREW")) {
                String detail = cellDetails.get(m.group(1) + " " + m.group(2) + " " + m.group(3) + " " + m.group(4));
                hardFailures.add(detail == null ? line : line + "\n    " + detail);
            }
        }

        // A declared RowGraph replayed through its nodes' own native ops must reproduce the composite
        // native op (the native op is the baseline). Each of these is a hard failure, whether or not the graph
        // is wired into a row yet:
        // - UNFAITHFUL: the graph is not native's program.
        // - REPLAY_FAILED: a node cannot run as its own row natively.
        // - DOMAIN_CONTRADICTS_ADMISSION: the graph's domain rule declines a dtype the row's body-described
        //   signatures admit. OUT_OF_DOMAIN, a dtype the row does not admit, is not a failure.
        for (String line : report.split("\n")) {
            if (!line.startsWith("REFERENCE_GRAPH ")) continue;
            if (line.contains(" UNFAITHFUL ") || line.contains(" REPLAY_FAILED ")
                    || line.contains(" DOMAIN_CONTRADICTS_ADMISSION ")) {
                hardFailures.add(line);
            }
        }
        return hardFailures;
    }

    private static void assertNoReferenceLaneHardFailures(List<String> hardFailures) {
        assertTrue(hardFailures.isEmpty(),
                "reference lane found " + hardFailures.size() + " MISMATCH/MODE_DIVERGENCE/"
                + "CONTRACT_VIOLATION/LANE_THREW cell(s) or UNFAITHFUL/REPLAY_FAILED/DOMAIN_CONTRADICTS_ADMISSION "
                + "RowGraph(s) -- "
                + "a real central or reference-lane bug. "
                + "First " + Math.min(20, hardFailures.size()) + " of them:\n"
                + String.join("\n", hardFailures.subList(0, Math.min(20, hardFailures.size()))));
    }

    // One line per row KernelSpecConsistency.cpp's formatDelegationProjectionGapsReport probes
    // (ADR-0159 central delegation-projection gaps): either a populated projection --
    //   DELEGATION_PROJECTION_PROBE <label> semantic=<semantic> <field>=<value> ...
    // -- or a decline/lookup failure:
    //   DELEGATION_PROJECTION_PROBE <label> DECLINED <reason>
    //   DELEGATION_PROJECTION_PROBE <label> ROW_NOT_FOUND
    private static final Pattern DELEGATION_PROBE_OK = Pattern.compile(
            "^DELEGATION_PROJECTION_PROBE (\\S+) semantic=(\\S+)(.*)$");
    private static final Pattern DELEGATION_PROBE_FIELD = Pattern.compile("(\\S+)=(\\S*)");

    private static Map<String, String> delegationProbeFields(String trailing) {
        Map<String, String> fields = new HashMap<>();
        Matcher m = DELEGATION_PROBE_FIELD.matcher(trailing);
        while (m.find()) {
            fields.put(m.group(1), m.group(2));
        }
        return fields;
    }

    // Parses every DELEGATION_PROJECTION_PROBE line in `report` into label -> (field -> value),
    // failing loudly on a DECLINED/ROW_NOT_FOUND line: every op probed below is expected to
    // admit (the whole point of closing G-A/G-B/G-C), so a decline here is a real regression,
    // never a condition this test is meant to tolerate.
    private static Map<String, Map<String, String>> parseDelegationProbes(String report) {
        Map<String, Map<String, String>> probes = new HashMap<>();
        for (String line : report.split("\n")) {
            if (!line.startsWith("DELEGATION_PROJECTION_PROBE ")) continue;
            Matcher ok = DELEGATION_PROBE_OK.matcher(line);
            assertTrue(ok.matches(), "a delegation-projection probe did not admit: " + line + "\nreport:\n" + report);
            probes.put(ok.group(1), delegationProbeFields(ok.group(3)));
        }
        return probes;
    }

    // ADR-0159 central delegation-projection gaps (G-A: REDUCE's full-program projection, G-B:
    // ORDER/1, G-C: ATTENTION/1's attention_projection_roles). Asserts the exact attributes
    // dispatchProgramMetadata now projects for reduce_variance (biased and bias-corrected),
    // reduce_stdev, reduce_logsumexp, a REDUCE3 row, legacy_sort/top_k and the projected
    // multi_head_dot_product_attention row, and that a simple REDUCE row (reduce_sum) and an
    // unprojected ATTENTION row (dot_product_attention) render the SAME new fields ABSENT --
    // the byte-identical-attribute-set guarantee for every pre-existing row's mapping.
    @Test
    public void delegationProjectionGapsAreClosedCentrally() {
        String report = sectionReport("delegation_projection");
        assertFalse(report.contains("DELEGATION_PROJECTION_PROBE_ERROR"), report);
        Map<String, Map<String, String>> probes = parseDelegationProbes(report);

        // G-A: reduce_variance -- one MOMENTS pass with 2 extras, single stream.
        Map<String, String> variance = probes.get("reduce_variance");
        assertNotNull(variance, "missing reduce_variance probe:\n" + report);
        assertEquals("1", variance.get("pass_count"), report);
        assertEquals("1", variance.get("stream_count"), report);
        assertEquals("6", variance.get("pass_0_monoid"), report); // ReduceMonoid::MOMENTS
        assertEquals("2", variance.get("pass_0_extra_count"), report);

        Map<String, String> varianceFlipped = probes.get("reduce_variance[biasCorrected_flipped]");
        assertNotNull(varianceFlipped, "missing flipped reduce_variance probe:\n" + report);
        assertEquals("1", varianceFlipped.get("pass_count"), report);
        assertEquals("6", varianceFlipped.get("pass_0_monoid"), report);
        // Flipping the sample's biasCorrected bArg must flip the projected bias_correction bit.
        assertFalse(variance.get("bias_correction").equals(varianceFlipped.get("bias_correction")),
                "bias_correction did not track the flipped biasCorrected bArg:\n" + report);

        Map<String, String> stdev = probes.get("reduce_stdev");
        assertNotNull(stdev, "missing reduce_stdev probe:\n" + report);
        assertEquals("1", stdev.get("pass_count"), report);
        assertEquals("6", stdev.get("pass_0_monoid"), report);
        assertEquals("2", stdev.get("pass_0_extra_count"), report);

        // reduce_logsumexp: MAX-then-SUM, two passes, no extras on either.
        Map<String, String> logSumExp = probes.get("reduce_logsumexp");
        assertNotNull(logSumExp, "missing reduce_logsumexp probe:\n" + report);
        assertEquals("2", logSumExp.get("pass_count"), report);
        assertEquals("2", logSumExp.get("pass_0_monoid"), report); // ReduceMonoid::MAX
        assertEquals("0", logSumExp.get("pass_1_monoid"), report); // ReduceMonoid::SUM
        assertEquals("0", logSumExp.get("pass_0_extra_count"), report);
        assertEquals("0", logSumExp.get("pass_1_extra_count"), report);

        // reduce3/EuclideanDistance: a SUM combine over two coequal data streams (x, y).
        Map<String, String> reduce3 = probes.get("reduce3/EuclideanDistance");
        assertNotNull(reduce3, "missing reduce3/EuclideanDistance probe:\n" + report);
        assertEquals("1", reduce3.get("pass_count"), report);
        assertEquals("2", reduce3.get("stream_count"), report);
        assertEquals("0", reduce3.get("pass_0_monoid"), report); // ReduceMonoid::SUM

        // G-B: legacy_sort (FULL_SORT) and top_k.
        Map<String, String> legacySort = probes.get("legacy_sort");
        assertNotNull(legacySort, "missing legacy_sort probe:\n" + report);
        assertEquals("0", legacySort.get("order_kind"), report); // OrderKind::FULL_SORT
        assertNotNull(legacySort.get("order"), report);

        Map<String, String> topK = probes.get("top_k");
        assertNotNull(topK, "missing top_k probe:\n" + report);
        assertEquals("4", topK.get("order_kind"), report); // OrderKind::TOP_K
        assertNotNull(topK.get("axes"), report);
        assertNotNull(topK.get("order"), report);

        // G-C: multi_head_dot_product_attention is the one projected row -- its
        // attention_projection_roles carries exactly the 4 wq/wk/wv/wo plan sources.
        Map<String, String> mhdpa = probes.get("multi_head_dot_product_attention");
        assertNotNull(mhdpa, "missing multi_head_dot_product_attention probe:\n" + report);
        assertNotNull(mhdpa.get("attention_roles"), report);
        String projectionRoles = mhdpa.get("attention_projection_roles");
        assertFalse("ABSENT".equals(projectionRoles),
                "multi_head_dot_product_attention must carry attention_projection_roles:\n" + report);
        assertEquals(4, projectionRoles.split(",").length,
                "attention_projection_roles must carry exactly wq,wk,wv,wo:\n" + report);

        // Regression baseline: a simple REDUCE row and an unprojected ATTENTION row render the
        // SAME new fields ABSENT -- their attribute set is unchanged from before G-A/G-C existed.
        Map<String, String> reduceSum = probes.get("reduce_sum");
        assertNotNull(reduceSum, "missing reduce_sum probe:\n" + report);
        for (String field : new String[] {"pass_count", "stream_count", "bias_correction", "pass_0_monoid",
                "pass_0_extra_count"}) {
            assertEquals("ABSENT", reduceSum.get(field),
                    "simple REDUCE row reduce_sum must not carry the full-program field " + field + ":\n" + report);
        }

        Map<String, String> unprojectedAttention = probes.get("dot_product_attention");
        assertNotNull(unprojectedAttention, "missing dot_product_attention probe:\n" + report);
        assertNotNull(unprojectedAttention.get("attention_roles"), report);
        assertEquals("ABSENT", unprojectedAttention.get("attention_projection_roles"),
                "unprojected dot_product_attention must not carry attention_projection_roles:\n" + report);
    }

    /**
     * The catalog report ends with sections that list findings without counting them as issues
     * (NativeOps_dsp_shared.cpp runKernelSpecCatalogCheck). Each one is appended under its own
     * guard: a section that throws leaves one {@code <SECTION>_ERROR core} line and no totals, and
     * nothing else fails. This test is what makes that visible -- every section must have run to
     * its total line. The findings themselves are not asserted here; they are what the lines are
     * read for.
     */
    @Test
    public void reportOnlySectionsRender() {
        String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL);
        assertNotNull(report);

        for (String section : new String[] {"PROGRAM_SELECTOR_OVERLAP", "DTYPE_SWEEP_GAP",
                "DELEGATION_MAPPING_VOCABULARY", "ROUTE_VERDICT_TEXT_FALLBACK"}) {
            assertFalse(report.contains(section + "_ERROR core"),
                    "report-only section " + section + " threw instead of rendering:\n" + report);
        }

        List<String> lines = Arrays.asList(report.split("\n"));
        for (String total : new String[] {"PROGRAM_SELECTOR_OVERLAP_TOTAL ",
                "DTYPE_SWEEP_GAP_TOTAL rows=", "DTYPE_PAIR_SWEEP_GAP_TOTAL rows=",
                "DELEGATION_MAPPING_VOCABULARY_TOTAL regionKeys=", "ROUTE_VERDICT_TEXT_FALLBACK_TOTAL "}) {
            long rendered = lines.stream().filter(line -> line.startsWith(total)).count();
            assertEquals(1, rendered, "expected exactly one '" + total.trim() + "' line:\n" + report);
        }
    }

    /**
     * The operand-dtype census (libnd4j graph/kernelspec/OperandTypeSample.h): every call the
     * one-dimensional dtype sweep never binds -- one input retyped to a dtype native admits there --
     * put through each registered lane's admission, so what a lane does with INT32 indices or a
     * BOOL mask is stated by the catalog instead of found by running that lane on that op. Each
     * lane cell is a real dry-run emission, so the census has its own entry point and is no part
     * of the catalog report. This test asserts it renders and its totals account for every lane
     * cell; the {@code OPERAND_DTYPE_DECLINE} lines themselves are the worklist, not a failure.
     * A lane cell is admitted only when the lane's own typed tables translate the call
     * (CENTRAL_TYPED_ADMISSION); a call the lane runs as a native region (SUPPLY) is never admitted,
     * so it is counted in {@code supplied} and is a decline (or a decline inherited from its base
     * cell) as well.
     */
    @Test
    @Order(2)
    public void operandDtypeCensusRendersAndAccountsForEveryLaneCell() throws IOException {
        NativeOps nativeOps = Nd4j.getNativeOps();
        assertFalse(SharedCatalogReport.catalogSectionReport(SharedCatalogReport.FULL).contains("OPERAND_DTYPE_CENSUS_TOTAL"),
                "the catalog report must not pay for the operand-dtype census");

        long started = System.nanoTime();
        String report = nativeOps.kernelSpecOperandDtypeCensusReport();
        long elapsedMillis = (System.nanoTime() - started) / 1_000_000L;
        assertNotNull(report);
        writeCompanionReportIfConfigured("operand-dtype-census", elapsedMillis, report);
        assertFalse(report.contains("OPERAND_DTYPE_CENSUS_ERROR core"),
                "the operand-dtype census threw instead of rendering:\n" + report);

        List<String> lines = Arrays.asList(report.split("\n"));
        List<String> totals = new ArrayList<>();
        long declineLines = 0;
        for (String line : lines) {
            if (line.startsWith("OPERAND_DTYPE_CENSUS_TOTAL ")) totals.add(line);
            if (line.startsWith("OPERAND_DTYPE_DECLINE ")) declineLines++;
        }
        assertEquals(1, totals.size(), "expected exactly one OPERAND_DTYPE_CENSUS_TOTAL line:\n" + report);

        Map<String, Long> fields = new HashMap<>();
        Matcher matcher = Pattern.compile("([A-Za-z]+)=([0-9]+)").matcher(totals.get(0));
        while (matcher.find()) fields.put(matcher.group(1), Long.parseLong(matcher.group(2)));
        for (String field : new String[] {"rows", "calls", "nativeRejected", "laneCells", "admitted", "supplied",
                "declines", "inheritedDeclines", "errors"}) {
            assertTrue(fields.containsKey(field), "census total is missing '" + field + "': " + totals.get(0));
        }
        assertEquals(fields.get("declines").longValue(), declineLines,
                "every counted decline must have its OPERAND_DTYPE_DECLINE line: " + totals.get(0));
        // A row whose iArg selects output 0's type through the op's own code space (ggml_dequantize's
        // GgmlDequantOutputType code, declared on the row as its output-type codec) is found by the
        // output-type sweep and swept over the codec's types, not skipped for stating a code that is
        // not a DataType ordinal.
        if (inventoryReport().contains("ggml_dequantize")) {
            assertTrue(report.contains("OPERAND_DTYPE_OUTPUT_ARGUMENT ggml_dequantize iArg=1 outputDtype"),
                    "the ggml_dequantize outputDtype codec argument was not found by the census:\n" + report);
        }
        if (fields.get("errors") == 0) {
            assertEquals(fields.get("laneCells").longValue(),
                    fields.get("admitted") + fields.get("declines") + fields.get("inheritedDeclines"),
                    "every lane cell must be admitted, a decline or an inherited decline: " + totals.get(0));
            // Native supply is the lane running the call's native op as a native region, never admission:
            // a supplied cell is one of the declines, not one of the admitted cells.
            assertTrue(fields.get("supplied") <= fields.get("declines") + fields.get("inheritedDeclines"),
                    "a supplied cell is never admitted, so it is a decline or an inherited decline: "
                            + totals.get(0));
        }

        // The (lane, primitive, compute type) bindings every probe so far reached, with the ones only
        // this census reached counted apart (KernelExpr.h's formatPrimitiveBindingReport): a binding
        // the row sweep never exercises is one whose defects were only findable op by op.
        List<String> bindingTotals = new ArrayList<>();
        long bindingLines = 0;
        for (String line : lines) {
            if (line.startsWith("PRIMITIVE_BINDING_TOTAL ")) bindingTotals.add(line);
            else if (line.startsWith("PRIMITIVE_BINDING ")) bindingLines++;
        }
        assertEquals(1, bindingTotals.size(), "expected exactly one PRIMITIVE_BINDING_TOTAL line:\n" + report);
        Map<String, Long> bindingFields = new HashMap<>();
        Matcher bindingMatcher = Pattern.compile("([A-Za-z]+)=([0-9]+)").matcher(bindingTotals.get(0));
        while (bindingMatcher.find()) bindingFields.put(bindingMatcher.group(1), Long.parseLong(bindingMatcher.group(2)));
        for (String field : new String[] {"bindings", "operandCensusOnly", "operandCensusEmissions",
                "elsewhereEmissions"}) {
            assertTrue(bindingFields.containsKey(field),
                    "binding total is missing '" + field + "': " + bindingTotals.get(0));
        }
        assertEquals(bindingFields.get("bindings").longValue(), bindingLines,
                "every counted binding must have its PRIMITIVE_BINDING line: " + bindingTotals.get(0));
        assertTrue(bindingFields.get("elsewhereEmissions") > 0,
                "the row sweep ran before this census, so it must have emitted primitives: " + bindingTotals.get(0));
    }

    /**
     * A census decline whose cause is {@code EMISSION_DEFECT} is not a decline a lane chose: the
     * lane's typed admission accepted a call native accepts, and its dry-run emission then threw
     * (the row sweep never bound that operand dtype, so nothing had emitted it before). Found
     * this way: {@code range} over an INT8 / INT16 / UINT8 / UINT16 / UINT32 output on Triton,
     * whose STORAGE_ROUND handed an integer compute type to a float-only conversion. Every such
     * line is a defect to fix, so none may remain.
     *
     * <p>The failure lists the defects by class, not by row: the probe closes each message with
     * the primitive and compute binding the emission failed in ({@code [failed in EXPR
     * storage_round compute=INT32 integral]}, EmissionProbe.h), and one (lane, primitive, binding)
     * is one defect however many rows and dtypes reach it. Fix the class where the primitive is
     * defined; a fix made per row leaves the next row that reaches it to be found the same way.
     */
    @Test
    public void operandDtypeCensusHasNoEmissionDefect() {
        String report = Nd4j.getNativeOps().kernelSpecOperandDtypeCensusReport();
        assertNotNull(report);
        Map<String, List<String>> defectClasses = new TreeMap<>();
        int defects = 0;
        for (String line : report.split("\n")) {
            if (!line.startsWith("OPERAND_DTYPE_DECLINE ")) continue;
            String[] parts = line.split(" ", 7);
            if (parts.length <= 5 || !parts[5].startsWith("EMISSION_DEFECT")) continue;
            defects++;
            defectClasses.computeIfAbsent(emissionDefectClass(parts[1], line), k -> new ArrayList<>())
                    .add(parts[2] + " " + parts[3] + " " + parts[4]);
        }
        StringBuilder listing = new StringBuilder();
        for (Map.Entry<String, List<String>> defectClass : defectClasses.entrySet())
            listing.append('\n').append(defectClass.getKey()).append(": ").append(defectClass.getValue().size())
                    .append(" call(s): ").append(String.join(", ", defectClass.getValue()));
        assertTrue(defectClasses.isEmpty(),
                defects + " census call(s) were admitted and then threw during emission, in "
                        + defectClasses.size() + " class(es):" + listing);
    }

    private static final String EMISSION_FAILED_IN = " [failed in ";

    /** {@code <lane> <primitive and compute binding>}: the class one emission defect belongs to. A
     *  message with no failed-in suffix (the throw left no primitive open) is its own class. */
    private static String emissionDefectClass(String lane, String line) {
        int at = line.lastIndexOf(EMISSION_FAILED_IN);
        int end = at < 0 ? -1 : line.indexOf(']', at);
        return lane + " " + (end < 0 ? "outside any primitive"
                : line.substring(at + EMISSION_FAILED_IN.length(), end));
    }
}
