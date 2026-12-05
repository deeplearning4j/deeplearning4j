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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The tensor lanes -- StableHLO ({@code StableHloKernelExprEmitter.cpp}) and OpenVINO
 * ({@code OpenVinoKernelExprLane.cpp}) -- realize the typed plan of the KernelExpr walk (ADR-0161): a node's
 * operand reaches its statement in the type the plan reads it in, converted exactly where the child holds
 * another, and the statement returns the plan's held type. Each lane tells the walk the type its own value
 * holds ({@code exprValueType}), which is what the one post-emission cross-check of {@code emitExpr} compares
 * against the plan. A lane value of another type than the plan's is a row the lane admitted and then failed to
 * emit -- an {@code EMISSION_DEFECT} decline whose reason reads "... but the typed plan holds it as ...".
 *
 * <p>The cases read the row-sweep census ({@code NativeOps#kernelSpecRowSweepReport}), whose cells are dry-run
 * emissions of each row's whole body through the lane, so they state that the cross-check ran and held. Each
 * names the rows it sweeps and the dtypes it reads, and has two parts:
 * <ul>
 *   <li>no cell of the lane at those dtypes is an {@code EMISSION_DEFECT} or reads the cross-check's message;</li>
 *   <li>at least one cell is a {@code CENTRAL_TYPED_ADMISSION}. A native supply or a decline never reaches the
 *       walk, so a case without one is skipped, not passed, and its message names the cells it read.</li>
 * </ul>
 * The scenarios:
 * <ul>
 *   <li>{@link #stableHloEmitsNarrowFloatRowsWithoutATypedPlanDisagreement} and
 *       {@link #openVinoEmitsNarrowFloatRowsWithoutATypedPlanDisagreement}: HALF and BFLOAT16 rows, whose
 *       storage is narrower than the FLOAT32 compute a lane without a native unit for the type computes them
 *       in. The plan holds the interior nodes in the compute type and the row's operands and stored result in
 *       the storage type, so a lane that answered the storage type for a converted value would disagree with it;
 *       </li>
 *   <li>{@link #openVinoEmitsSixteenBitIntegerRowsWithoutATypedPlanDisagreement}: INT16 and UINT16 rows. The
 *       OpenVINO lane holds a narrow integer in an i32 carrier, so the element type of the value says INT32
 *       where the plan holds INT16 or UINT16, and the lane answers the type of the carried lane
 *       ({@code OpenVinoExprLane::exprValueType}).</li>
 * </ul>
 * StableHLO's tables register on a TPU artifact only, so its case is skipped on any other artifact.
 *
 * <p>The same lanes on execution, through existing selectors (the lane-ran proof of each is in the test):
 * <ul>
 *   <li>{@code KernelSpecLaneRowParityTest#spatialTransformAclNnapiParity} with
 *       {@code -Dtest.cases.match='^OPENVINO/(affine_grid|grid_sample)/HALF'}: HALF rows through OpenVINO
 *       against native;</li>
 *   <li>{@code KernelSpecLaneRowParityTest#laneRowParity*} with
 *       {@code -Dkernelspec.rowParity.rows=axpy,lgamma,digamma,igamma,igammac} and
 *       {@code -Dtest.cases.match='^OPENVINO/[a-z_]+/(HALF|BFLOAT16)/'}: every narrow float cell of the
 *       NARROW_FLOAT_ROWS below on OpenVINO that the lane's vendor op list takes (its {@code lgamma},
 *       {@code digamma}, {@code igamma} and {@code igammac} cells are declined with the list's reason, the
 *       opset having no such op, and the parity case states that decline instead of running the row);</li>
 *   <li>{@code VendorLanePrecisionParityTest#binaryElementwisePrecisionParity},
 *       {@code #reducePrecisionParity} and {@code #matmulPrecisionParity} with
 *       {@code -Dtest.cases.match='^OPENVINO '}: HALF and BFLOAT16 storage against FLOAT32 on a host whose ISA
 *       computes the type;</li>
 *   <li>{@code DspOpenVinoIntegerPrecisionTest#testInt16OverflowThenCompare}: an INT16 add and compare that
 *       OpenVINO takes onto its vendor op list ({@code assertRanInOpenVino});</li>
 *   <li>{@code OpenVinoIntegerBoolReductionParityTest#testInt16MaxMinFullRangeAdmitted} and
 *       {@code #testUint16SumSmallCountAdmitted}: INT16 and UINT16 reductions OpenVINO takes onto its vendor
 *       op list.</li>
 * </ul>
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class TensorTypedPlanLaneTest {

    private static final Path INCLUDE = Path.of("..", "libnd4j", "include");

    /** Rows whose HALF and BFLOAT16 cells state a narrow storage over a wider compute. */
    private static final List<String> NARROW_FLOAT_ROWS =
            List.of("axpy", "affine_grid", "grid_sample", "lgamma", "digamma", "igamma", "igammac");

    /** The census spellings ({@code kernelDTypeBitNames()}) of HALF and BFLOAT16. */
    private static final List<String> NARROW_FLOAT_DTYPES = List.of("F16", "BF16");

    /** Reductions whose INT16 and UINT16 cells OpenVINO takes ({@code OpenVinoIntegerBoolReductionParityTest}). */
    private static final List<String> SIXTEEN_BIT_INTEGER_ROWS = List.of("reduce_sum", "reduce_max", "reduce_min");

    /** The census spellings of INT16 and UINT16. */
    private static final List<String> SIXTEEN_BIT_INTEGER_DTYPES = List.of("I16", "U16");

    /** The cross-check's own message ({@code requireHeldValueType}, KernelExprEmitter.h). */
    private static final String CROSS_CHECK_MESSAGE = "but the typed plan holds it as";

    // formatKernelLaneCoverageReport's cell line: COVERAGE <engine> <row> <dtype> <verdict> [<cause> [<detail>]].
    private static final Pattern COVERAGE_CELL = Pattern.compile(
            "^COVERAGE (\\S+) (\\S+) (\\S+) (CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)"
                    + "(?: (\\S+)(?: (.*))?)?$");

    /** {@code RouteCause::EMISSION_DEFECT}'s census spelling ({@code EMISSION_DEFECT:<row>}). */
    private static final String EMISSION_DEFECT_CAUSE = "EMISSION_DEFECT";

    private static final class Cell {
        final String line;
        final String row;
        final String dtype;
        final String verdict;
        final String cause;

        Cell(String line, Matcher match) {
            this.line = line;
            this.row = match.group(2);
            this.dtype = match.group(3);
            this.verdict = match.group(4);
            this.cause = match.group(5) == null ? "" : match.group(5);
        }

        /** The lane's emission took the row: the walk, and the cross-check at its end, ran. */
        boolean emitted() {
            return "CENTRAL_TYPED_ADMISSION".equals(verdict);
        }

        /** The lane's admission took the call and its emission then failed, or the cross-check named the defect. */
        boolean defective() {
            boolean emissionDefect = "DECLINE".equals(verdict) && cause.startsWith(EMISSION_DEFECT_CAUSE);
            return emissionDefect || line.contains(CROSS_CHECK_MESSAGE);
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
     * The cells of {@code engine} for {@code rows} at {@code dtypes}: none may be a defect, and one must be an
     * emission, or the case is skipped.
     */
    private static void assertTheCrossCheckRanAndHeld(String engine, List<String> rows, List<String> dtypes) {
        String names = String.join(",", rows);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(names);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "the row sweep of " + names + ": " + report);

        List<Cell> laneCells = cellsOf(report, engine);
        Assumptions.assumeFalse(laneCells.isEmpty(), "this artifact registers no " + engine + " lane");

        List<Cell> swept = new ArrayList<>();
        for (Cell cell : laneCells) {
            if (dtypes.contains(cell.dtype)) {
                swept.add(cell);
            }
        }
        List<String> defects = new ArrayList<>();
        for (Cell cell : swept) {
            if (cell.defective()) {
                defects.add(cell.line);
            }
        }
        assertEquals(0, defects.size(),
                "the " + engine + " lane admitted a row at " + dtypes + " and failed to emit it, or held a type "
                        + "other than the typed plan's:\n" + String.join("\n", defects));

        long emitted = swept.stream().filter(Cell::emitted).count();
        List<String> read = new ArrayList<>();
        for (Cell cell : swept) {
            read.add(cell.row + "/" + cell.dtype + "=" + cell.verdict);
        }
        Assumptions.assumeTrue(emitted > 0,
                "no cell of " + rows + " at " + dtypes + " is a central admission on " + engine
                        + ", so no emission reached the typed plan's cross-check (cells read: " + read + ")");
    }

    @Test
    public void stableHloEmitsNarrowFloatRowsWithoutATypedPlanDisagreement() {
        assertTheCrossCheckRanAndHeld(LaneUnderTest.TPU.coverageEngineName, NARROW_FLOAT_ROWS, NARROW_FLOAT_DTYPES);
    }

    @Test
    public void openVinoEmitsNarrowFloatRowsWithoutATypedPlanDisagreement() {
        assertTheCrossCheckRanAndHeld(LaneUnderTest.OPENVINO.coverageEngineName, NARROW_FLOAT_ROWS, NARROW_FLOAT_DTYPES);
    }

    @Test
    public void openVinoEmitsSixteenBitIntegerRowsWithoutATypedPlanDisagreement() {
        assertTheCrossCheckRanAndHeld(LaneUnderTest.OPENVINO.coverageEngineName, SIXTEEN_BIT_INTEGER_ROWS,
                SIXTEEN_BIT_INTEGER_DTYPES);
    }

    // ── Source lint ─────────────────────────────────────────────────────────────

    /**
     * Each tensor lane tells the walk the type its value holds: the cross-check of the typed plan
     * (KernelExprEmitter.h's {@code LaneHeldValueTypes}) is silent for a lane without the accessor, so the lane
     * asserts at compile time that it answers.
     */
    @Tag("source-lint")
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"graph/tpu/StableHloKernelExprEmitter.cpp", "graph/cpu/OpenVinoKernelExprLane.cpp"})
    public void tensorLaneTellsTheTypeItsValueHolds(String source) throws Exception {
        String text = Files.readString(INCLUDE.resolve(source));
        assertTrue(Pattern.compile("\\bexprValueType\\s*\\(").matcher(text).find(),
                source + " does not declare exprValueType");
        assertTrue(Pattern.compile("static_assert\\(\\s*kernelspec::detail::LaneHeldValueTypes<").matcher(text).find(),
                source + " does not assert that its lane answers exprValueType");
    }
}
