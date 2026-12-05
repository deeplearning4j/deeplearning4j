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
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The SIMT lanes -- Vulkan and Level Zero (SpirvSimtLane), NVRTC (NvrtcKernelExprLane) and PTX
 * (PtxKernelExprLane) -- realize the typed plan of the KernelExpr walk (ADR-0161): a node's operand
 * reaches its statement in the type the plan reads it in, converted exactly where the child holds
 * another, and the statement returns the plan's held type. Each lane tells the walk the type its own
 * value holds ({@code exprValueType}), which is what the one post-emission cross-check of
 * {@code emitExpr} compares against the plan.
 *
 * <p>What the plan holds, the float-walk rule over a SELECT's arms and a comparison's operands, the
 * cross-check and the shared node policy are exercised by {@link KernelExprTypePlanTest}. This class
 * adds what is specific to the SIMT lanes:
 * <ul>
 *   <li>{@link #vulkanEmitsSelectsWhoseArmsHoldTwoTypes}: a float walk whose SELECT reads one arm
 *       the caller binds in the walk's compute type and one a computeType scope produced in another
 *       emits on the Vulkan lane, whose arms then match.</li>
 *   <li>the source-lint cases: the lanes' retired type shadows and their per-op BITCAST exemption are
 *       gone, and every SIMT lane answers {@code exprValueType}.</li>
 * </ul>
 *
 * <p>{@code kv_scatter_dynamic} (a FLOAT32 BITCAST decode, an INT32 write-once select, an INT32
 * BITCAST encode) is not repeated here. It runs on the Vulkan, NVRTC and PTX lanes through these
 * selectors:
 * <ul>
 *   <li>{@code KernelSpecLaneRowParityTest#laneRowParity*} with
 *       {@code -Dkernelspec.rowParity.rows=kv_scatter_dynamic
 *       -Dtest.cases.match='^(NVRTC|PTX|VULKAN)/kv_scatter_dynamic/'}: the row's catalog cells;</li>
 *   <li>{@code KernelSpecDataMovementCoverageTest#newAdmissionRowAdmitted*} with the same
 *       {@code -Dtest.cases.match}: the row's parity cells at an in-range position, on every lane;</li>
 *   <li>{@code KernelSpecDataMovementCoverageTest#kvScatterDynamicNonZeroStatusMatchesNative*} with
 *       the same {@code -Dtest.cases.match}: every lane and every storage type the row moves, the
 *       status record's BITCAST words compared with native at every step of a failing position
 *       sequence;</li>
 *   <li>{@code FusedLlmKernelSpecLaneParityTest#mutableCacheAndStickyStatusMatchNative*} with
 *       {@code -Dtest.cases.match='^VULKAN/'}: the same sequence on the mutable-cache lanes, of which
 *       Vulkan is the SIMT one (its display name names no row);</li>
 *   <li>{@code KernelExprTypePlanTest#statusGraphsOfKvScatterDynamicType}: the plan's types for the
 *       status graphs.</li>
 * </ul>
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class SimtTypedPlanLaneTest {

    private static final Path INCLUDE = Path.of("..", "libnd4j", "include");

    /**
     * The rows whose composed body carries a SELECT with a mixed pair of arms in a float walk. The
     * lgamma composition declares every node it builds 64-bit (composeLgammaCore), so
     * {@code select(argLessThanOne, a, yShifted - one)} (composeGammaCody) and
     * {@code select(isFiniteX, naive, x)} (composeLgammaStirling) read the INPUT the MAP row binds in
     * the walk's compute type beside a DOUBLE value its scope produced; igamma and igammac compose
     * the same lgamma through an LGAMMA token. Below 64-bit storage the walk's compute type is not
     * the scope's type, so the plan holds the two arms in two decided types and reads both in the
     * scope's.
     */
    private static final List<String> MIXED_ARM_ROWS = List.of("lgamma", "igamma", "igammac");

    /** The storage a row's walk computes in without a scope's widening: the 64-bit one holds both arms alike. */
    private static final String WIDE_STORAGE = "F64";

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

        /** The lane's own typed translation took the call: CENTRAL_TYPED_ADMISSION alone, the cells whose body the
         *  lane emitted. A SUPPLY cell is the native op running as a native region, never admission, and emits
         *  nothing. */
        boolean admitted() {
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
     * The rows of {@link #MIXED_ARM_ROWS} on the Vulkan lane, at every dtype the lane admits: the
     * cell is a dry-run emission of the row's whole body through the lane (ADR-0141 "admission ==
     * build"), so a SELECT whose arms the lane left in two types -- MLIR's {@code arith.select}
     * demands one -- or a value the typed plan holds in another type than the lane's
     * ({@code emitExpr}'s cross-check) is a cell that was admitted and then failed to emit, an
     * {@code EMISSION_DEFECT} decline. None may exist. The cells below 64-bit storage are the ones
     * whose SELECT reads two types; when the device profile admits none of them, nothing reached the
     * emission and the case is skipped, not passed.
     */
    @Test
    public void vulkanEmitsSelectsWhoseArmsHoldTwoTypes() {
        String rows = String.join(",", MIXED_ARM_ROWS);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(rows);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "the row sweep of " + rows + ": " + report);

        List<Cell> vulkan = cellsOf(report, LaneUnderTest.VULKAN.coverageEngineName);
        Assumptions.assumeFalse(vulkan.isEmpty(), "this artifact registers no Vulkan lane");

        List<String> defects = new ArrayList<>();
        for (Cell cell : vulkan) {
            if (cell.emissionDefect()) {
                defects.add(cell.line);
            }
        }
        assertEquals(0, defects.size(),
                "the Vulkan lane admitted a row whose SELECT arms hold two types and failed to emit it:\n"
                        + String.join("\n", defects));

        long narrowAdmitted = vulkan.stream().filter(cell -> cell.admitted() && !WIDE_STORAGE.equals(cell.dtype)).count();
        Assumptions.assumeTrue(narrowAdmitted > 0,
                "the Vulkan device profile admits " + MIXED_ARM_ROWS + " at no storage narrower than 64-bit, so no "
                        + "emission read two decided arm types");
    }

    // ── Source lint ─────────────────────────────────────────────────────────────

    private static String source(String relative) throws Exception {
        return Files.readString(INCLUDE.resolve(relative));
    }

    private static List<Path> graphSources() throws Exception {
        try (Stream<Path> files = Files.walk(INCLUDE.resolve("graph"))) {
            return files.filter(Files::isRegularFile)
                    .filter(p -> {
                        String name = p.getFileName().toString();
                        return name.endsWith(".h") || name.endsWith(".cpp") || name.endsWith(".cu");
                    })
                    .collect(Collectors.toList());
        }
    }

    /**
     * A lane reads the type a value holds from what produced it ({@code exprValueType}), never from a
     * second accessor of its own that guessed it ({@code exprHeldType}, {@code kexprHeldType}), and
     * no lane's walk exempts one op from the plan's conversions ({@code bitsOnly}).
     */
    @Tag("source-lint")
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"exprHeldType", "kexprHeldType", "bitsOnly"})
    public void retiredTypeShadowsAreGone(String identifier) throws Exception {
        Pattern word = Pattern.compile("\\b" + identifier + "\\b");
        List<String> hits = new ArrayList<>();
        for (Path path : graphSources()) {
            if (word.matcher(Files.readString(path)).find()) {
                hits.add(INCLUDE.relativize(path).toString());
            }
        }
        assertEquals(List.of(), hits, identifier + " is still named by");
    }

    /**
     * Every SIMT lane tells the walk the type its value holds: the cross-check of the typed plan
     * (KernelExprEmitter.h's {@code LaneHeldValueTypes}) is silent for a lane without the accessor.
     */
    @Tag("source-lint")
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"graph/kernelspec/SpirvSimtLane.h", "graph/gpu/JitSimtLane.h",
            "graph/gpu/NvrtcKernelExprLane.h", "graph/gpu/PtxKernelExprLane.h"})
    public void simtLaneTellsTheTypeItsValueHolds(String header) throws Exception {
        assertTrue(Pattern.compile("\\bexprValueType\\s*\\(").matcher(source(header)).find(),
                header + " does not declare exprValueType");
    }

    /**
     * BITCAST is the lane's op mapping and nothing else: its operand is read in the type it holds
     * and its result is held in {@code kspecBitcastResultType} of that type, so no node policy of the
     * three SIMT lanes names the op to skip a conversion. Only the {@code lane.map(ExprOp::BITCAST,
     * ...)} registration may spell it in code; a comment may.
     */
    @Tag("source-lint")
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"graph/kernelspec/SpirvSimtLane.h", "graph/gpu/NvrtcKernelExprLane.h",
            "graph/gpu/PtxKernelExprLane.h"})
    public void bitcastIsMappedNeverExemptedByANodePolicy(String header) throws Exception {
        List<String> exempting = new ArrayList<>();
        for (String line : source(header).split("\\R")) {
            String code = line.replaceFirst("//.*$", "");
            if (code.contains("ExprOp::BITCAST") && !code.contains("map(ExprOp::BITCAST,")) {
                exempting.add(line.trim());
            }
        }
        assertEquals(List.of(), exempting, header + " names ExprOp::BITCAST outside its op mapping");
    }
}
