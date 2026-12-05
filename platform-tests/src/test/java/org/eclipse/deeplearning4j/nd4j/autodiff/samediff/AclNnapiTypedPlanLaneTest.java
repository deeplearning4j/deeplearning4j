/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The ARM Compute Library lane ({@code AclKernelExprLane}) and the Android NNAPI lane
 * ({@code NnapiKernelExprLane}) tell the KernelExpr walk the type their own value holds
 * ({@code exprValueType}), which is what the one post-emission cross-check of {@code emitExpr} compares
 * against the typed plan (ADR-0161): a value records the logical type it holds -- BOOL for a truth value held
 * in a one-byte operand, INT64 for a position the compute carrier holds, a CONVERT's target -- and never the
 * carrier's own type. A lane without the accessor is neither checked nor asked.
 *
 * <p>The cross-check is live for both lanes as a build-time fact ({@code static_assert} on
 * {@code LaneHeldValueTypes} in each lane's translation unit), and as a census fact on a build that loads a
 * lane: a row a lane admits is dry-run emitted through it, so a node whose value holds another type than the
 * plan's is an {@code EMISSION_DEFECT} cell of the row sweep.
 *
 * <p>What executes where:
 * <ul>
 *   <li>{@link #mobileLaneEmitsRowsWithoutACrossCheckDefect}: the sweep cells of the lane for the rows below.
 *       Skipped, naming the lane and the backend, on a build that does not load the lane (an x86 host loads
 *       neither).</li>
 *   <li>{@link #mobileLaneTellsTheTypeItsValueHolds} and {@link #everyMobileStatementRecordsTheTypeItHolds}:
 *       source lints, which run on every host.</li>
 *   <li>The numeric comparison with native is the existing
 *       {@code KernelSpecLaneRowParityTest#spatialTransformAclNnapiParity}, which runs the same rows at FLOAT
 *       and HALF on both lanes through the census gate and the ran-in-lane proof, e.g.
 *       {@code -Dtest=KernelSpecLaneRowParityTest#spatialTransformAclNnapiParity*
 *       -Dtest.cases.match='^(ARM_ACL|ANDROID_NNAPI)/(affine_grid|grid_sample)/(HALF|FLOAT)/'}.</li>
 * </ul>
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class AclNnapiTypedPlanLaneTest {

    private static final Path INCLUDE = Path.of("..", "libnd4j", "include");

    /**
     * The rows the two lanes' own spatial-transform parity covers. Their bodies read a destination
     * element's coordinates (OUTPUT_COORD), and the position of a source element (a position the plan holds
     * as INT64 and a lane holds on its compute carrier), so they run the positions and the gathered reads of
     * the walk beside its arithmetic and selects.
     */
    private static final List<String> ROWS = List.of("affine_grid", "grid_sample");

    /** The COVERAGE code of a HALF storage, the narrow type the walks of these rows widen from. */
    private static final String NARROW_STORAGE = "F16";

    // formatKernelLaneCoverageReport's cell line: COVERAGE <engine> <row> <dtype> <verdict> [<cause> [<detail>]].
    private static final Pattern COVERAGE_CELL = Pattern.compile(
            "^COVERAGE (\\S+) (\\S+) (\\S+) (CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)"
                    + "(?: (\\S+)(?: (.*))?)?$");

    /** {@code RouteCause::EMISSION_DEFECT}'s census spelling ({@code EMISSION_DEFECT:<row>}). */
    private static final String EMISSION_DEFECT_CAUSE = "EMISSION_DEFECT";

    private static final class Cell {
        final String line;
        final String dtype;
        final String verdict;
        final String cause;

        Cell(String line, Matcher match) {
            this.line = line;
            this.dtype = match.group(3);
            this.verdict = match.group(4);
            this.cause = match.group(5) == null ? "" : match.group(5);
        }

        /** The lane's own compiled emission took the row at this dtype. */
        boolean emitted() {
            return "CENTRAL_TYPED_ADMISSION".equals(verdict);
        }

        /** The lane's admission took the call and its emission then failed. */
        boolean emissionDefect() {
            return "DECLINE".equals(verdict) && cause.startsWith(EMISSION_DEFECT_CAUSE);
        }
    }

    /** The census cells of {@code engine} in a row-sweep report; a line that is not a cell fails. */
    private static List<Cell> cellsOf(String report, String engine) {
        List<Cell> cells = new ArrayList<>();
        for (String line : report.split("\\R")) {
            if (!line.startsWith("COVERAGE ")) {
                continue;
            }
            Matcher match = COVERAGE_CELL.matcher(line);
            assertTrue(match.matches(), "Malformed census cell: " + line);
            if (engine.equals(match.group(1))) {
                cells.add(new Cell(line, match));
            }
        }
        return cells;
    }

    /**
     * The rows of {@link #ROWS} on the lane, at every dtype it admits: each cell is a dry-run emission of
     * the row's whole body through the lane (ADR-0141 "admission == build"), so a value the typed plan holds
     * in another type than the lane's ({@code emitExpr}'s cross-check, read through {@code exprValueType}) is
     * a cell that was admitted and then failed to emit, an {@code EMISSION_DEFECT} decline. None may exist.
     * When the lane admits no row at the narrow storage, nothing narrow reached the emission and the case is
     * skipped, not passed.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = LaneUnderTest.class, names = {"ARM_ACL", "ANDROID_NNAPI"})
    public void mobileLaneEmitsRowsWithoutACrossCheckDefect(LaneUnderTest lane) {
        lane.requireRunnable();
        String rows = String.join(",", ROWS);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(rows);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "the row sweep of " + rows + ": " + report);

        List<Cell> cells = cellsOf(report, lane.coverageEngineName);
        Assumptions.assumeFalse(cells.isEmpty(),
                "this artifact registers no " + lane.coverageEngineName + " lane tables: " + lane.assumptionMessage());

        List<String> defects = new ArrayList<>();
        for (Cell cell : cells) {
            if (cell.emissionDefect()) {
                defects.add(cell.line);
            }
        }
        assertEquals(0, defects.size(),
                "the " + lane.coverageEngineName + " lane admitted a row and failed to emit it:\n"
                        + String.join("\n", defects));

        long narrowEmitted = cells.stream().filter(cell -> cell.emitted() && NARROW_STORAGE.equals(cell.dtype)).count();
        Assumptions.assumeTrue(narrowEmitted > 0,
                "the " + lane.coverageEngineName + " lane emits " + ROWS + " at no " + NARROW_STORAGE
                        + " storage, so no emission read a narrow-storage walk");
    }

    // ── Source lint ─────────────────────────────────────────────────────────────

    private static String source(String relative) throws Exception {
        return Files.readString(INCLUDE.resolve(relative));
    }

    /**
     * Each lane tells the walk the type its value holds, and states at build time that it does: the cross-check
     * of the typed plan (KernelExprEmitter.h's {@code LaneHeldValueTypes}) is silent for a lane without the
     * accessor, so the {@code static_assert} is what keeps the check live for the lane.
     */
    @Tag("source-lint")
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"graph/cpu/AclKernelExprLane.cpp", "graph/cpu/NnapiKernelExprLane.cpp"})
    public void mobileLaneTellsTheTypeItsValueHolds(String file) throws Exception {
        String text = source(file);
        assertTrue(Pattern.compile("\\bDataType\\s+exprValueType\\s*\\(").matcher(text).find(),
                file + " does not declare exprValueType");
        assertTrue(Pattern.compile("static_assert\\(\\s*kernelspec::detail::LaneHeldValueTypes<").matcher(text).find(),
                file + " does not assert at build time that its lane answers exprValueType");
    }

    /**
     * Every statement a lane's table maps goes through the recording wrapper, which records a position's
     * INT64 over the compute carrier that holds it; a lane table that maps a statement bare would answer the
     * carrier's type for a position the plan holds as INT64. Both macros of the shared translation list
     * (ADMIT beside MAP) register through it.
     */
    @Tag("source-lint")
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"graph/cpu/AclKernelExprLane.cpp:aclRecordedStatement",
            "graph/cpu/NnapiKernelExprLane.cpp:nnapiRecordedStatement"})
    public void everyMobileStatementRecordsTheTypeItHolds(String fileAndWrapper) throws Exception {
        String[] parts = fileAndWrapper.split(":");
        String text = source(parts[0]);
        Matcher registrations = Pattern.compile("lane\\.map\\(ExprOp::OP, " + parts[1] + "<STATEMENT>").matcher(text);
        int count = 0;
        while (registrations.find()) {
            count++;
        }
        assertEquals(2, count, parts[0] + " maps its MAP and ADMIT translations through " + parts[1]);
        assertFalse(Pattern.compile("lane\\.map\\(ExprOp::OP, STATEMENT").matcher(text).find(),
                parts[0] + " maps a statement outside " + parts[1]);
    }
}
