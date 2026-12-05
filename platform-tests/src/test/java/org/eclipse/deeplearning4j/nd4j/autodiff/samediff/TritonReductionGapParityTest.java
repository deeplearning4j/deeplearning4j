/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.indexaccum.FirstIndex;
import org.nd4j.linalg.api.ops.impl.indexaccum.LastIndex;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.impl.loss.AbsoluteDifferenceLoss;
import org.nd4j.linalg.api.ops.impl.loss.HingeLoss;
import org.nd4j.linalg.api.ops.impl.loss.HuberLoss;
import org.nd4j.linalg.api.ops.impl.loss.LogLoss;
import org.nd4j.linalg.api.ops.impl.loss.MeanSquaredErrorLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.AbsoluteDifferenceLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HingeLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.HuberLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.LogLossBp;
import org.nd4j.linalg.api.ops.impl.loss.bp.MeanSquaredErrorLossBp;
import org.nd4j.linalg.api.ops.impl.reduce.bool.All;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.MatchCondition;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.CosineSimilarity;
import org.nd4j.linalg.api.ops.impl.reduce3.Dot;
import org.nd4j.linalg.api.ops.impl.reduce3.EqualsWithEps;
import org.nd4j.linalg.api.ops.impl.reduce3.EuclideanDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.HammingDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.JaccardDistance;
import org.nd4j.linalg.api.ops.impl.reduce3.ManhattanDistance;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Conditions;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The REDUCTION rows the central reduce template now serves on every lane that binds its hooks
 * (ADR-0141: probe == admission == build):
 * <ul>
 *   <li>REDUCE3 folds both data operands as coequal streams;</li>
 *   <li>REDUCE_BOOL folds a boolean accumulator and finalizes it through SELECT/FILL;</li>
 *   <li>REDUCE_BOOL/REDUCE_LONG map every element in its INPUT type before the fold (native's
 *       op_logic tests each X, so 0.5 is non-zero and NaN is NaN), never in the accumulator type;</li>
 *   <li>FirstIndex/LastIndex/MatchCondition bind all four of their row scalars;</li>
 *   <li>the row-authored loss programs are probed and admitted with the graphs they build, and a
 *       broadcast-weights dLdw is stored in the weights operand's own index space.</li>
 * </ul>
 *
 * <p>Every emitted case runs when the lane takes the call (a call it does not take runs the native
 * op and is skipped): the graph runs eagerly (DSP off) and with the lane selected for the plan,
 * and the lane's first proven in-lane call and every later post-freeze call are compared with
 * eager. Cases with literal {@code nativeValues} also hold the eager (native) result to those
 * values, so a lane cannot agree with a wrong native. Coverage is asserted per row, never per
 * dtype, and no decline is required of any lane.</p>
 */
class TritonReductionGapParityTest {
    /** Calls after the lane's first proven in-lane call; each must match eager. */
    private static final int POST_FREEZE_CALLS = 3;

    private static final LaneUnderTest[] LANES = {LaneUnderTest.TRITON, LaneUnderTest.CPU_MLIR};

    /** The REDUCTION rows Triton declined before the central fix, by gap. */
    private static final String[] TRITON_GAP_ROWS = {
            "reduce3/CosineDistance", "reduce3/CosineSimilarity", "reduce3/Dot", "reduce3/EqualsWithEps",
            "reduce3/EuclideanDistance", "reduce3/JaccardDistance", "reduce3/ManhattanDistance",
            "reduce3/SimpleHammingDistance",
            "reduce_bool/All", "reduce_bool/Any", "reduce_bool/IsFinite", "reduce_bool/IsInf",
            "reduce_bool/IsInfOrNan", "reduce_bool/IsNan", "reduce_bool/IsNegative", "reduce_bool/IsPositive",
            "indexreduce/FirstIndex", "indexreduce/LastIndex", "reduce_long/MatchCondition",
            "absolute_difference_loss", "absolute_difference_loss_grad", "hinge_loss", "hinge_loss_grad",
            "huber_loss", "huber_loss_grad", "log_loss", "log_loss_grad", "mean_sqerr_loss",
            "mean_sqerr_loss_grad"};

    /** The rows whose element map moves from the accumulator type to the input type. */
    private static final String[] MAPPED_ELEMENT_ROWS = {
            "reduce_bool/All", "reduce_bool/Any", "reduce_bool/IsFinite", "reduce_bool/IsInf",
            "reduce_bool/IsInfOrNan", "reduce_bool/IsNan", "reduce_bool/IsNegative", "reduce_bool/IsPositive",
            "reduce_long/CountNonZero", "reduce_long/CountZero", "reduce_long/MatchCondition"};

    // ------------------------------------------------------------------
    // Coverage is row-level (ADR-0168, "Acceptance and coverage"): the lane covers a row when a
    // kernel spec implementation exists for it there, i.e. some call compiles. Which dtypes it
    // takes is not asserted; a call it does not take runs the native op.
    // ------------------------------------------------------------------

    /** The dtype cells of {@code row} this lane compiles, of the floating types the gap rows run in. */
    private static List<DataType> compiledFloatTypes(LaneUnderTest lane, String row) {
        List<DataType> compiled = new ArrayList<>();
        for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.DOUBLE}) {
            if (KernelSpecContract.admits(row, lane.coverageEngineName, dtype)) compiled.add(dtype);
        }
        return compiled;
    }

    static Stream<String> tritonGapRows() {
        return Arrays.stream(TRITON_GAP_ROWS);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("tritonGapRows")
    void tritonImplementsGapRow(String row) {
        assumeLane(LaneUnderTest.TRITON);
        assertFalse(compiledFloatTypes(LaneUnderTest.TRITON, row).isEmpty(),
                "Triton compiles no call of " + row + ": " + LaneUnderTest.TRITON.coverageCause(row, DataType.FLOAT));
    }

    static Stream<Arguments> mappedElementRows() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : MAPPED_ELEMENT_ROWS) cases.add(Arguments.of(lane, row));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("mappedElementRows")
    void laneImplementsMappedElementRow(LaneUnderTest lane, String row) {
        assumeLane(lane);
        assertFalse(compiledFloatTypes(lane, row).isEmpty(),
                lane + " compiles no call of " + row + ": " + lane.coverageCause(row, DataType.FLOAT));
    }

    // ------------------------------------------------------------------
    // REDUCE3: two coequal data streams.
    // ------------------------------------------------------------------

    private static final long[] REDUCE3_SHAPE = {4, 37};

    static Stream<Arguments> reduce3Cases() {
        String[] rows = {"reduce3/CosineDistance", "reduce3/CosineSimilarity", "reduce3/Dot",
                "reduce3/EqualsWithEps", "reduce3/EuclideanDistance", "reduce3/JaccardDistance",
                "reduce3/ManhattanDistance", "reduce3/SimpleHammingDistance"};
        long[][] dims = {{1}, {0}, {0, 1}};
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : rows) {
                for (long[] d : dims) {
                    for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
                        cases.add(Arguments.of(lane, row, dtype, d));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} dims={3}")
    @MethodSource("reduce3Cases")
    void reduce3IsEmittedAndMatchesEager(LaneUnderTest lane, String row, DataType dtype, long[] dims) {
        Map<String, INDArray> feed = new HashMap<>();
        INDArray x = random(dtype, REDUCE3_SHAPE, 29L);
        INDArray y = random(dtype, REDUCE3_SHAPE, 31L);
        if (row.endsWith("JaccardDistance")) {
            Transforms.abs(x, false);
            Transforms.abs(y, false);
        } else if (row.endsWith("SimpleHammingDistance") || row.endsWith("EqualsWithEps")) {
            // Every third element equal, the rest differing: both counts are non-trivial.
            for (long i = 0; i < x.length(); i += 3) y.putScalar(i, x.getDouble(i));
        }
        feed.put("x", x);
        feed.put("y", y);
        runEmitted(lane, row, dtype, 0.0, null, feed, sd -> {
            SDVariable a = sd.placeHolder("x", dtype, REDUCE3_SHAPE);
            SDVariable b = sd.placeHolder("y", dtype, REDUCE3_SHAPE);
            SDVariable out = reduce3(sd, row, a, b, dims);
            return new Built(out, out);
        }, row + " " + dtype + " dims=" + Arrays.toString(dims));
    }

    private static SDVariable reduce3(SameDiff sd, String row, SDVariable x, SDVariable y, long[] dims) {
        switch (row) {
            case "reduce3/CosineDistance": return new CosineDistance(sd, x, y, dims).outputVariable();
            case "reduce3/CosineSimilarity": return new CosineSimilarity(sd, x, y, dims).outputVariable();
            case "reduce3/Dot": return new Dot(sd, x, y, dims).outputVariable();
            case "reduce3/EqualsWithEps": return new EqualsWithEps(sd, x, y, dims, 1e-5).outputVariable();
            case "reduce3/EuclideanDistance": return new EuclideanDistance(sd, x, y, dims).outputVariable();
            case "reduce3/JaccardDistance": return new JaccardDistance(sd, x, y, dims).outputVariable();
            case "reduce3/ManhattanDistance": return new ManhattanDistance(sd, x, y, dims).outputVariable();
            case "reduce3/SimpleHammingDistance": return new HammingDistance(sd, x, y, dims).outputVariable();
            default: throw new IllegalArgumentException(row);
        }
    }

    // ------------------------------------------------------------------
    // REDUCE_LONG over floating input: native counts in X, so 0.5 and -0.25 are non-zero.
    // ------------------------------------------------------------------

    private static final long[] COUNT_SHAPE = {2, 3};
    private static final float[] COUNT_VALUES = {0.5f, -0.25f, 0f, 0f, 3f, -0f};

    static Stream<Arguments> countCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : new String[] {"reduce_long/CountNonZero", "reduce_long/CountZero"}) {
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.DOUBLE}) {
                    for (boolean full : new boolean[] {false, true}) {
                        cases.add(Arguments.of(lane, row, dtype, full));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} full={3}")
    @MethodSource("countCases")
    void countOverFractionalValuesMatchesNative(LaneUnderTest lane, String row, DataType dtype, boolean full) {
        boolean nonZero = row.endsWith("CountNonZero");
        // Row 0 holds {0.5, -0.25, 0}, row 1 holds {0, 3, -0}: -0 is zero, the fractions are not.
        double[] expected = full ? new double[] {3} : nonZero ? new double[] {2, 1} : new double[] {1, 2};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(COUNT_VALUES, COUNT_SHAPE, dtype));
        runEmitted(lane, row, dtype, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", dtype, COUNT_SHAPE);
            SDVariable out;
            if (nonZero) {
                out = full ? new CountNonZero(sd, x, false).outputVariable()
                        : new CountNonZero(sd, x, new long[] {1}, false).outputVariable();
            } else {
                out = full ? new CountZero(sd, x, false).outputVariable()
                        : new CountZero(sd, x, new long[] {1}, false).outputVariable();
            }
            return new Built(out, out);
        }, row + " " + dtype + " full=" + full);
    }

    // ------------------------------------------------------------------
    // REDUCE_BOOL: the element test runs in X and the boolean accumulator finalizes to BOOL.
    // ------------------------------------------------------------------

    static Stream<Arguments> boolCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : new String[] {"reduce_bool/IsNan", "reduce_bool/IsInf", "reduce_bool/Any",
                    "reduce_bool/All"}) {
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.DOUBLE}) {
                    for (boolean full : new boolean[] {false, true}) {
                        cases.add(Arguments.of(lane, row, dtype, full));
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} full={3}")
    @MethodSource("boolCases")
    void booleanReductionMatchesNative(LaneUnderTest lane, String row, DataType dtype, boolean full) {
        long[] shape = {2, 3};
        float[] values;
        double[] expected;
        switch (row) {
            case "reduce_bool/IsNan":
                values = new float[] {1f, Float.NaN, 2f, 3f, 4f, 5f};
                expected = full ? new double[] {1} : new double[] {1, 0};
                break;
            case "reduce_bool/IsInf":
                values = new float[] {1f, Float.POSITIVE_INFINITY, 2f, 3f, 4f, -0f};
                expected = full ? new double[] {1} : new double[] {1, 0};
                break;
            case "reduce_bool/Any":
                // 0.5 is true in X; folded in the bool accumulator first it would truncate to false.
                values = new float[] {0f, 0f, 0.5f, 0f, 0f, 0f};
                expected = full ? new double[] {1} : new double[] {1, 0};
                break;
            case "reduce_bool/All":
                values = new float[] {1f, -2f, 0.5f, 1f, 0f, 3f};
                expected = full ? new double[] {0} : new double[] {1, 0};
                break;
            default:
                throw new IllegalArgumentException(row);
        }
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(values, shape, dtype));
        runEmitted(lane, row, dtype, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", dtype, shape);
            SDVariable out = booleanReduction(sd, row, x, full);
            return new Built(out, out);
        }, row + " " + dtype + " full=" + full);
    }

    private static SDVariable booleanReduction(SameDiff sd, String row, SDVariable x, boolean full) {
        long[] dims = {1};
        switch (row) {
            case "reduce_bool/IsNan":
                return (full ? new IsNaN(sd, x, false) : new IsNaN(sd, x, dims, false)).outputVariable();
            case "reduce_bool/IsInf":
                return (full ? new IsInf(sd, x, false) : new IsInf(sd, x, dims, false)).outputVariable();
            case "reduce_bool/Any":
                return (full ? new Any(sd, x, false) : new Any(sd, x, dims, false)).outputVariable();
            case "reduce_bool/All":
                return (full ? new All(sd, x, false) : new All(sd, x, dims, false)).outputVariable();
            default:
                throw new IllegalArgumentException(row);
        }
    }

    // ------------------------------------------------------------------
    // FirstIndex/LastIndex/MatchCondition: four row scalars (compare, eps, mode, bound presence).
    // ------------------------------------------------------------------

    static Stream<Arguments> conditionCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) {
            for (String row : new String[] {"indexreduce/FirstIndex", "indexreduce/LastIndex",
                    "reduce_long/MatchCondition"}) {
                for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.DOUBLE}) {
                    cases.add(Arguments.of(lane, row, dtype));
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("conditionCases")
    void conditionReductionMatchesNative(LaneUnderTest lane, String row, DataType dtype) {
        long[] shape = {3, 4};
        float[] values = {-1f, 0.5f, 2f, 0f, 0f, 0f, 0f, 0.25f, -1f, -2f, 0f, 0f};
        double[] expected;
        switch (row) {
            case "indexreduce/FirstIndex": expected = new double[] {1, 3, -1}; break;
            case "indexreduce/LastIndex": expected = new double[] {2, 3, -1}; break;
            case "reduce_long/MatchCondition": expected = new double[] {2, 1, 0}; break;
            default: throw new IllegalArgumentException(row);
        }
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(values, shape, dtype));
        runEmitted(lane, row, dtype, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", dtype, shape);
            SDVariable out;
            switch (row) {
                case "indexreduce/FirstIndex":
                    out = new FirstIndex(sd, x, Conditions.greaterThan(0.0), false, 1).outputVariable();
                    break;
                case "indexreduce/LastIndex":
                    out = new LastIndex(sd, x, Conditions.greaterThan(0.0), false, 1).outputVariable();
                    break;
                default:
                    // Above 0.2: {0.5, 2} in row 0, {0.25} in row 1, nothing in row 2.
                    out = new MatchCondition(sd, x, Conditions.greaterThan(0.2), false, 1).outputVariable();
                    break;
            }
            return new Built(out, out);
        }, row + " " + dtype);
    }

    // ------------------------------------------------------------------
    // FIRST_MATCH/LAST_MATCH central expansion (ReduceContract.cpp's matchPositionProgram): the
    // monoid is now a plain MIN/MAX fold of select(cond, REDUCE_POSITION, sentinel), so every lane
    // that already admits MIN/MAX REDUCE admits this row too, not just the two sibling-tested
    // above. Ties (several qualifying positions in one slice -- FIRST must take the smallest, LAST
    // the largest), no-match (no qualifying position at all -- finalize to -1), and a genuinely
    // empty slice (zero elements to fold, not merely zero matches -- BaseReduceOp's own convention,
    // "empty dimensions means reduce all", folded over Nd4j.create(FLOAT, 0)) are the three shapes
    // matchPositionProgram's finalize map must resolve correctly, on every lane whose declined
    // FIRST_MATCH/LAST_MATCH supplyMonoid this central fix removed (MLX, OpenVINO, ARM ACL, Android
    // NNAPI) alongside the two already covered above.
    // ------------------------------------------------------------------

    private static final LaneUnderTest[] MATCH_POSITION_LANES = {LaneUnderTest.TRITON, LaneUnderTest.CPU_MLIR,
            LaneUnderTest.OPENVINO, LaneUnderTest.ARM_ACL, LaneUnderTest.ANDROID_NNAPI, LaneUnderTest.MLX};

    static Stream<Arguments> matchPositionRowCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : MATCH_POSITION_LANES) {
            for (String row : new String[] {"indexreduce/FirstIndex", "indexreduce/LastIndex"}) {
                cases.add(Arguments.of(lane, row));
            }
        }
        return cases.stream();
    }

    /** Row 0 qualifies (&gt;0) at columns {0, 2, 3, 5}: four ties: FIRST must take 0, LAST 5. Row 1
     *  qualifies nowhere, exercising the no-match branch alongside the tie branch in one case. */
    @ParameterizedTest(name = "{0} {1} ties")
    @MethodSource("matchPositionRowCases")
    void matchPositionTiesPickSmallestOrLargestQualifyingPosition(LaneUnderTest lane, String row) {
        long[] shape = {2, 6};
        float[] values = {1f, -1f, 2f, 3f, -2f, 4f, -1f, -2f, -3f, -4f, -5f, -6f};
        double[] expected = row.endsWith("FirstIndex") ? new double[] {0, -1} : new double[] {5, -1};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(values, shape, DataType.FLOAT));
        runEmitted(lane, row, DataType.FLOAT, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            SDVariable out = matchPositionOp(sd, row, x, 1);
            return new Built(out, out);
        }, row + " ties");
    }

    /** Every element in the single row fails the condition: both FIRST and LAST finalize to -1 with
     *  a non-empty slice (contrast with the empty-slice case below, which has no element at all). */
    @ParameterizedTest(name = "{0} {1} no-match")
    @MethodSource("matchPositionRowCases")
    void matchPositionNoMatchFinalizesToNegativeOne(LaneUnderTest lane, String row) {
        long[] shape = {1, 5};
        float[] values = {-1f, -2f, -0.5f, 0f, -3f};
        double[] expected = {-1};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(values, shape, DataType.FLOAT));
        runEmitted(lane, row, DataType.FLOAT, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            SDVariable out = matchPositionOp(sd, row, x, 1);
            return new Built(out, out);
        }, row + " no-match");
    }

    /** A zero-element full reduction (no dimensions -- BaseReduceOp.java: "empty dimensions means
     *  reduce all", matched by the shape itself carrying zero elements): matchPositionProgram's
     *  MIN/MAX pass never folds a single element, so the result must come entirely from the
     *  pass's own start/identity finalized to -1, the same contract RowDispatch.cpp's
     *  boundedOutputRejection bounds at first=-1. */
    @ParameterizedTest(name = "{0} {1} empty-slice")
    @MethodSource("matchPositionRowCases")
    void matchPositionEmptySliceFinalizesToNegativeOne(LaneUnderTest lane, String row) {
        double[] expected = {-1};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", Nd4j.create(DataType.FLOAT, 0));
        runEmitted(lane, row, DataType.FLOAT, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 0);
            SDVariable out = matchPositionOp(sd, row, x);
            return new Built(out, out);
        }, row + " empty-slice");
    }

    private static SDVariable matchPositionOp(SameDiff sd, String row, SDVariable x, long... dims) {
        return row.endsWith("FirstIndex") ? new FirstIndex(sd, x, Conditions.greaterThan(0.0), false, dims).outputVariable()
                : new LastIndex(sd, x, Conditions.greaterThan(0.0), false, dims).outputVariable();
    }

    // ------------------------------------------------------------------
    // reduce_long counts across every probed floating dtype on cpu_mlir: countCases() above sweeps
    // only {FLOAT, HALF, DOUBLE} (shared with Triton); BFLOAT16 is outside that sweep and probed
    // nowhere else for this row, on either lane.
    // ------------------------------------------------------------------

    static Stream<Arguments> cpuMlirCountFloatingDtypeCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String row : new String[] {"reduce_long/CountNonZero", "reduce_long/CountZero"}) {
            for (DataType dtype : new DataType[] {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
                cases.add(Arguments.of(row, dtype));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} cpu_mlir")
    @MethodSource("cpuMlirCountFloatingDtypeCases")
    void cpuMlirCountCoversEveryFloatingDtype(String row, DataType dtype) {
        boolean nonZero = row.endsWith("CountNonZero");
        // Same COUNT_VALUES as countOverFractionalValuesMatchesNative above: {2,1} nonzero per row,
        // {1,2} zero per row; 0.5/-0.25/3/0/-0 are all exact in every probed floating dtype.
        double[] expected = nonZero ? new double[] {2, 1} : new double[] {1, 2};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(COUNT_VALUES, COUNT_SHAPE, dtype));
        runEmitted(LaneUnderTest.CPU_MLIR, row, dtype, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", dtype, COUNT_SHAPE);
            SDVariable out = nonZero ? new CountNonZero(sd, x, new long[] {1}, false).outputVariable()
                    : new CountZero(sd, x, new long[] {1}, false).outputVariable();
            return new Built(out, out);
        }, row + " " + dtype + " cpu_mlir");
    }

    // ------------------------------------------------------------------
    // reduce_long count on OpenVINO: proves the row's own accumulator/output bound
    // (RowDispatch.cpp's boundedOutputRejection SUM+zeroOneIndicator branch) holds on a lane neither
    // countCases() nor mappedElementCells() above exercises (both are TRITON/CPU_MLIR-only).
    // ------------------------------------------------------------------

    static Stream<Arguments> openVinoCountBoundCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String row : new String[] {"reduce_long/CountNonZero", "reduce_long/CountZero"}) {
            for (boolean full : new boolean[] {false, true}) cases.add(Arguments.of(row, full));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} full={1} openvino")
    @MethodSource("openVinoCountBoundCases")
    void openVinoCountRespectsItsOwnBound(String row, boolean full) {
        boolean nonZero = row.endsWith("CountNonZero");
        double[] expected = full ? new double[] {3} : nonZero ? new double[] {2, 1} : new double[] {1, 2};
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", literal(COUNT_VALUES, COUNT_SHAPE, DataType.FLOAT));
        runEmitted(LaneUnderTest.OPENVINO, row, DataType.FLOAT, 0.0, new double[][] {expected}, feed, sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, COUNT_SHAPE);
            SDVariable out;
            if (nonZero) {
                out = full ? new CountNonZero(sd, x, false).outputVariable()
                        : new CountNonZero(sd, x, new long[] {1}, false).outputVariable();
            } else {
                out = full ? new CountZero(sd, x, false).outputVariable()
                        : new CountZero(sd, x, new long[] {1}, false).outputVariable();
            }
            return new Built(out, out);
        }, row + " openvino full=" + full);
    }

    // ------------------------------------------------------------------
    // Loss rows: forward and _grad, every reduction mode, same-shape and broadcast weights.
    // ------------------------------------------------------------------

    private static final String[] LOSS_ROWS = {"absolute_difference_loss", "hinge_loss", "huber_loss", "log_loss",
            "mean_sqerr_loss"};

    /**
     * {32,31} holds 992 losses, more than one block folds: the whole-tensor passes split into
     * per-block publish stages plus a merge stage that stores the finished pass values every output
     * stage reads. {4,3} folds in one block and never splits.
     */
    static Stream<Arguments> lossForwardCases() {
        long[][] weights = {{4, 3}, {4, 1}, {1, 3}};
        long[][] gridWeights = {{32, 31}, {32, 1}, {1, 1}};
        List<Arguments> cases = new ArrayList<>();
        for (String row : LOSS_ROWS) {
            for (LossReduce reduce : LossReduce.values()) {
                for (long[] w : weights) {
                    cases.add(Arguments.of(row, DataType.FLOAT, reduce, new long[] {4, 3}, w));
                }
                for (long[] w : gridWeights) {
                    cases.add(Arguments.of(row, DataType.FLOAT, reduce, new long[] {32, 31}, w));
                }
            }
            cases.add(Arguments.of(row, DataType.DOUBLE, LossReduce.SUM, new long[] {4, 3}, new long[] {4, 3}));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} data={3} weights={4}")
    @MethodSource("lossForwardCases")
    void lossForwardIsEmittedAndMatchesEager(String row, DataType dtype, LossReduce reduce, long[] dataShape,
                                             long[] weightsShape) {
        Map<String, INDArray> feed = lossFeed(row, dtype, dataShape, weightsShape);
        runEmitted(LaneUnderTest.TRITON, row, dtype, 0.0, null, feed, sd -> {
            SDVariable out = lossForward(sd, row, reduce, dtype, dataShape, weightsShape);
            return new Built(out, out);
        }, row + " " + dtype + " " + reduce + " weights=" + Arrays.toString(weightsShape));
    }

    /**
     * dLdw under broadcast weights is folded per weights segment and stored at that segment's own
     * flat index in the weights operand ({4,1} over {4,3}: segment s at s, never at its first data
     * offset 3s). {8,1} over {8,16} spreads a data-space store far past the 8-element dLdw buffer,
     * into whatever the plan placed next; dLdp and dLdl are compared exactly alongside it.
     * A one-element weights operand ({1,1}) is one weight shared by every loss: dLdw is then the
     * whole-tensor fold of the per-loss gradient, in native's own association. {8,15} divides by a
     * count that is no power of two, where sum(E) / count and sum(E / count) round apart. {32,31}
     * folds over more than one block, so its passes run as publish stages plus a merge stage.
     */
    static Stream<Arguments> lossGradCases() {
        long[][][] shapes = {{{4, 3}, {4, 3}}, {{4, 3}, {4, 1}}, {{4, 3}, {1, 3}}, {{8, 16}, {8, 1}},
                {{4, 3}, {1, 1}}, {{8, 16}, {1, 1}}, {{8, 15}, {1, 1}}, {{8, 15}, {8, 1}},
                {{7, 9}, {1, 1}}, {{16, 15}, {1, 1}}, {{32, 31}, {1, 1}}, {{32, 31}, {32, 31}},
                {{32, 31}, {32, 1}}};
        List<Arguments> cases = new ArrayList<>();
        for (String row : LOSS_ROWS) {
            for (LossReduce reduce : new LossReduce[] {LossReduce.SUM, LossReduce.MEAN_BY_WEIGHT,
                    LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT}) {
                for (long[][] s : shapes) {
                    cases.add(Arguments.of(row + "_grad", DataType.FLOAT, reduce, s[0], s[1]));
                }
            }
            cases.add(Arguments.of(row + "_grad", DataType.DOUBLE, LossReduce.SUM, new long[] {4, 3},
                    new long[] {4, 1}));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} data={3} weights={4}")
    @MethodSource("lossGradCases")
    void lossGradIsEmittedAndMatchesEager(String row, DataType dtype, LossReduce reduce, long[] dataShape,
                                          long[] weightsShape) {
        String forwardRow = row.substring(0, row.length() - "_grad".length());
        Map<String, INDArray> feed = lossFeed(forwardRow, dtype, dataShape, weightsShape);
        runEmitted(LaneUnderTest.TRITON, row, dtype, 0.0, null, feed, sd -> {
            SDVariable[] grads = lossGrad(sd, forwardRow, reduce, dtype, dataShape, weightsShape);
            return new Built(grads[0], grads);
        }, row + " " + dtype + " " + reduce + " data=" + Arrays.toString(dataShape)
                + " weights=" + Arrays.toString(weightsShape));
    }

    private static final long[] BROADCAST_DATA_SHAPE = {4, 3};
    /** Prediction minus label per element (labels are zero for the squared-error and Huber rows). */
    private static final float[] BROADCAST_DIFF = {0.5f, 1f, 2f, 0f, 0.5f, 0.5f, 1f, 1f, 1f, 2f, 0f, 0.5f};
    private static final float[] BROADCAST_LOG_P = {0.25f, 0.5f, 0.75f, 0.5f, 0.125f, 0.875f, 0.25f, 0.25f, 0.5f,
            0.75f, 0.5f, 0.625f};
    private static final float[] BROADCAST_LOG_L = {1f, 0f, 1f, 0f, 1f, 1f, 0f, 0f, 1f, 1f, 1f, 0f};

    static Stream<Arguments> broadcastWeightsCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String row : new String[] {"huber_loss", "log_loss", "mean_sqerr_loss"}) {
            for (long[] w : new long[][] {{4, 1}, {1, 3}}) cases.add(Arguments.of(row, w));
        }
        return cases.stream();
    }

    /**
     * Under SUM, dLdw is the per-element loss summed over the axes the weights broadcast along, one
     * value per weights element at that element's own flat index. The squared-error and Huber inputs
     * are dyadic, so every value (dLdw, dLdp, dLdl) is exact; log loss is held to a host reference
     * computed from the same inputs.
     */
    @ParameterizedTest(name = "{0}_grad weights={1}")
    @MethodSource("broadcastWeightsCases")
    void broadcastWeightsGradientIsStoredAtTheWeightsIndex(String row, long[] weightsShape) {
        boolean log = row.equals("log_loss");
        boolean perRow = weightsShape[0] == BROADCAST_DATA_SHAPE[0];
        float[] p = log ? BROADCAST_LOG_P : BROADCAST_DIFF;
        float[] l = log ? BROADCAST_LOG_L : new float[BROADCAST_DIFF.length];
        float[] w = perRow ? new float[] {1f, 0.5f, 2f, 0.25f} : new float[] {0.5f, 1f, 2f};
        int columns = (int) BROADCAST_DATA_SHAPE[1];
        double[] dLdw = new double[w.length];
        for (int i = 0; i < p.length; i++) {
            dLdw[perRow ? i / columns : i % columns] += lossElement(row, p[i], l[i]);
        }
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("p", literal(p, BROADCAST_DATA_SHAPE, DataType.FLOAT));
        feed.put("l", literal(l, BROADCAST_DATA_SHAPE, DataType.FLOAT));
        feed.put("w", literal(w, weightsShape, DataType.FLOAT));
        runEmitted(LaneUnderTest.TRITON, row + "_grad", DataType.FLOAT, log ? 1e-6 : 0.0, new double[][] {dLdw},
                feed, sd -> {
                    SDVariable[] grads = lossGrad(sd, row, LossReduce.SUM, DataType.FLOAT, BROADCAST_DATA_SHAPE,
                            weightsShape);
                    return new Built(grads[1], grads[1], grads[0], grads[2]);
                }, row + "_grad weights=" + Arrays.toString(weightsShape));
    }

    /** The row's loss of one prediction against one label, as the native row computes it. */
    private static double lossElement(String row, float p, float l) {
        double d = (double) p - l;
        switch (row) {
            case "mean_sqerr_loss":
                return d * d;
            case "huber_loss": {
                // delta = 1: min(|d|, delta) is the quadratic part, the rest is linear.
                double quadratic = Math.min(Math.abs(d), 1.0);
                return 0.5 * quadratic * quadratic + (Math.abs(d) - quadratic);
            }
            case "log_loss": {
                // -l * log(p + eps) - (1 - l) * log1p(eps - p), the native row's two terms.
                double eps = (float) 1e-7;
                return -l * Math.log(p + eps) - (1.0 - l) * Math.log1p(eps - p);
            }
            default:
                throw new IllegalArgumentException(row);
        }
    }

    /** A loss call the Triton lane does not take runs the native op, and matches eager exactly with
     *  the plan frozen around it. HALF is the loss dtype the lane does not take today; when it does,
     *  that call is an emitted case like any other and this one has nothing to check. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("lossRows")
    void halfLossTheLaneDoesNotTakeMatchesEager(String row) {
        assumeLane(LaneUnderTest.TRITON);
        String verdict = LaneUnderTest.TRITON.coverageVerdict(row, DataType.HALF);
        String cell = LaneUnderTest.TRITON.coverageContext(row + " HALF", row, DataType.HALF, verdict);
        assumeTrue(!KernelSpecContract.admits(row, LaneUnderTest.TRITON.coverageEngineName, DataType.HALF),
                cell + ": the lane takes this call");
        long[] shape = {4, 3};
        Map<String, INDArray> feed = lossFeed(row, DataType.HALF, shape, shape);
        runDeclinedOnTriton(feed, sd -> {
            SDVariable loss = lossForward(sd, row, LossReduce.SUM, DataType.HALF, shape, shape);
            return new Built(loss, loss.mul(2.0));
        }, cell);
    }

    static Stream<String> lossRows() {
        return Arrays.stream(LOSS_ROWS);
    }

    private static SDVariable lossForward(SameDiff sd, String row, LossReduce reduce, DataType dtype,
                                          long[] dataShape, long[] weightsShape) {
        SDVariable p = sd.placeHolder("p", dtype, dataShape);
        SDVariable w = sd.placeHolder("w", dtype, weightsShape);
        SDVariable l = sd.placeHolder("l", dtype, dataShape);
        switch (row) {
            case "absolute_difference_loss": return new AbsoluteDifferenceLoss(sd, reduce, p, w, l).outputVariable();
            case "hinge_loss": return new HingeLoss(sd, reduce, p, w, l).outputVariable();
            case "huber_loss": return new HuberLoss(sd, reduce, p, w, l, 1.0).outputVariable();
            case "log_loss": return new LogLoss(sd, reduce, p, w, l, 1e-7).outputVariable();
            case "mean_sqerr_loss": return new MeanSquaredErrorLoss(sd, reduce, p, w, l).outputVariable();
            default: throw new IllegalArgumentException(row);
        }
    }

    /** {dLdp, dLdw, dLdl}. */
    private static SDVariable[] lossGrad(SameDiff sd, String row, LossReduce reduce, DataType dtype,
                                         long[] dataShape, long[] weightsShape) {
        SDVariable p = sd.placeHolder("p", dtype, dataShape);
        SDVariable w = sd.placeHolder("w", dtype, weightsShape);
        SDVariable l = sd.placeHolder("l", dtype, dataShape);
        switch (row) {
            case "absolute_difference_loss": return new AbsoluteDifferenceLossBp(sd, reduce, p, w, l).outputVariables();
            case "hinge_loss": return new HingeLossBp(sd, reduce, p, w, l).outputVariables();
            case "huber_loss": return new HuberLossBp(sd, reduce, p, w, l, 1.0).outputVariables();
            case "log_loss": return new LogLossBp(sd, reduce, p, w, l, 1e-7).outputVariables();
            case "mean_sqerr_loss": return new MeanSquaredErrorLossBp(sd, reduce, p, w, l).outputVariables();
            default: throw new IllegalArgumentException(row);
        }
    }

    /** Predictions, labels and weights for {@code row}: log loss reads probabilities against 0/1
     *  labels, hinge loss 0/1 labels; one weight is zero so MEAN_BY_NONZERO_WEIGHT_COUNT counts. */
    private static Map<String, INDArray> lossFeed(String row, DataType dtype, long[] dataShape, long[] weightsShape) {
        Map<String, INDArray> feed = new HashMap<>();
        INDArray p = random(DataType.DOUBLE, dataShape, 37L);
        INDArray l = random(DataType.DOUBLE, dataShape, 41L);
        if (row.equals("log_loss")) {
            Transforms.sigmoid(p, false);
            Transforms.step(l, false);
        } else if (row.equals("hinge_loss")) {
            Transforms.step(l, false);
        }
        INDArray w = random(DataType.DOUBLE, weightsShape, 43L);
        Transforms.abs(w, false).addi(0.25);
        w.putScalar(0, 0.0);
        feed.put("p", inType(p, dtype));
        feed.put("l", inType(l, dtype));
        feed.put("w", inType(w, dtype));
        return feed;
    }

    // ------------------------------------------------------------------
    // Harness.
    // ------------------------------------------------------------------

    /** A graph under test: the variable naming the op under test, and the outputs compared. */
    private static final class Built {
        final SDVariable op;
        final SDVariable[] outputs;

        Built(SDVariable op, SDVariable... outputs) {
            this.op = op;
            this.outputs = outputs;
        }
    }

    private static void assumeLane(LaneUnderTest lane) {
        lane.requireRunnable();
        if (lane == LaneUnderTest.TRITON) {
            assumeTrue(NativeOpsHolder.getInstance().getDeviceNativeOps().isTritonAvailable(),
                    "Requires lane TRITON: the CUDA backend reports Triton unavailable");
        }
    }

    /**
     * Holds {@code row}'s live coverage cell on {@code lane} at {@code dtype} to EMIT, runs
     * {@code graph} eagerly (and against {@code nativeValues} when given, output by output), then
     * with the lane selected for the plan: the lane's first proven in-lane call and every
     * post-freeze call after it must equal eager's bits (or stay within the bound the catalog declares
     * for {@code row} on the lane), and the op must be compiled into the lane. The literal
     * {@code nativeValues} are a host oracle of the native result itself, held within
     * {@code oracleTolerance} (0.0 where the oracle is exact); no lane comparison takes it.
     */
    private static void runEmitted(LaneUnderTest lane, String row, DataType dtype, double oracleTolerance,
                                   double[][] nativeValues, Map<String, INDArray> feed,
                                   Function<SameDiff, Built> graph, String context) {
        assumeLane(lane);
        String verdict = lane.coverageVerdict(row, dtype);
        String cell = lane.coverageContext(lane + " " + context, row, dtype, verdict);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = () -> { };
        INDArray[] expected = null;
        try {
            // A call the lane does not take runs the native op: there is nothing to prove in-lane.
            assumeTrue(KernelSpecContract.admits(row, lane.coverageEngineName, dtype),
                    cell + ": the lane does not take this call, the native op runs it");
            expected = eager(feed, graph);
            if (nativeValues != null) {
                for (int i = 0; i < nativeValues.length; i++) {
                    assertValues(cell + " native output " + i, oracleTolerance, nativeValues[i], expected[i]);
                }
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            restoreEnvironment = lane.applyEnvironment();
            try (SameDiff sd = SameDiff.create();
                 DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                         DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
                DspDiagnostics.clear();
                DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
                Built built = graph.apply(sd);
                String[] names = names(built.outputs);
                String opName = sd.getVariableOutputOp(built.op.name()).opName();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                Map<String, INDArray> inLane = lane.executeInLane(sd, () -> sd.output(feed, names), cell);
                assertOutputs(lane, row, cell + " in-lane call", expected, names, inLane);
                for (int call = 1; call <= POST_FREEZE_CALLS; call++) {
                    assertOutputs(lane, row, cell + " post-freeze call " + call, expected, names, sd.output(feed, names));
                }
                lane.assertEmittedInLane(sd.dsp(), opName, DspDiagnostics.getJsonReport(), cell);
            }
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            closeAll(expected);
            feed.values().forEach(INDArray::close);
        }
    }

    /** A DECLINE case on the forced Triton lane: the plan freezes and replays with the op outside
     *  every Triton kernel, and every call matches eager exactly (the op runs natively on both sides). */
    private static void runDeclinedOnTriton(Map<String, INDArray> feed, Function<SameDiff, Built> graph,
                                            String context) {
        LaneUnderTest lane = LaneUnderTest.TRITON;
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = () -> { };
        INDArray[] expected = null;
        try {
            expected = eager(feed, graph);
            InferenceSession.setDynamicShapePlanEnabled(true);
            restoreEnvironment = lane.applyEnvironment();
            try (SameDiff sd = SameDiff.create()) {
                Built built = graph.apply(sd);
                String[] names = names(built.outputs);
                String opName = sd.getVariableOutputOp(built.op.name()).opName();
                sd.setGraphExecutionMode(lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                for (int call = 0; call <= POST_FREEZE_CALLS; call++) {
                    assertBitExactOutputs(context + " call " + call, expected, names, sd.output(feed, names));
                }
                DspHandle handle = sd.dsp();
                lane.assertNotCompiledInLane(handle, opName, context);
            }
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            closeAll(expected);
            feed.values().forEach(INDArray::close);
        }
    }

    /** {@code graph}'s outputs over {@code feed} with the DSP off, as dense C-order copies. */
    private static INDArray[] eager(Map<String, INDArray> feed, Function<SameDiff, Built> graph) {
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff eager = SameDiff.create()) {
            String[] names = names(graph.apply(eager).outputs);
            Map<String, INDArray> out = eager.output(feed, names);
            INDArray[] expected = new INDArray[names.length];
            for (int i = 0; i < names.length; i++) expected[i] = out.get(names[i]).dup('c');
            return expected;
        }
    }

    private static String[] names(SDVariable[] outputs) {
        String[] names = new String[outputs.length];
        for (int i = 0; i < outputs.length; i++) names[i] = outputs[i].name();
        return names;
    }

    /** Each output of {@code lane} against eager's: the same bits, or the bound the catalog declares for
     *  {@code row} on {@code lane}. */
    private static void assertOutputs(LaneUnderTest lane, String row, String what, INDArray[] expected,
                                      String[] names, Map<String, INDArray> actual) {
        for (int i = 0; i < names.length; i++) {
            KernelCatalogComparison.assertLaneMatchesNative(lane, List.of(row), what + " output " + names[i],
                    expected[i], actual.get(names[i]));
        }
    }

    /** Each output against eager's, bit for bit: the op ran natively on both sides. */
    private static void assertBitExactOutputs(String what, INDArray[] expected, String[] names,
                                              Map<String, INDArray> actual) {
        for (int i = 0; i < names.length; i++) {
            KernelCatalogComparison.assertBitExact(what + " output " + names[i], expected[i], actual.get(names[i]));
        }
    }

    /** Holds {@code actual} (dense) to the host oracle's native values {@code expected}: equal doubles
     *  (signed zeros distinct, NaN equal to NaN), or within {@code oracleTolerance} when the oracle is a
     *  double-precision closed form of a float result. */
    private static void assertValues(String what, double oracleTolerance, double[] expected, INDArray actual) {
        double[] a = actual.data().asDouble();
        assertEquals(expected.length, a.length, what + " length");
        for (int i = 0; i < expected.length; i++) {
            if (Double.compare(expected[i], a[i]) == 0) continue;
            if (oracleTolerance > 0.0
                    && Math.abs(expected[i] - a[i]) <= oracleTolerance * Math.max(1.0, Math.abs(expected[i]))) continue;
            fail(what + ": first mismatch at element " + i + " of " + Arrays.toString(actual.shape())
                    + ": expected " + expected[i] + ", actual " + a[i]);
        }
    }

    private static void closeAll(INDArray[] arrays) {
        if (arrays == null) return;
        for (INDArray array : arrays) {
            if (array != null) array.close();
        }
    }

    private static INDArray literal(float[] values, long[] shape, DataType dtype) {
        return inType(Nd4j.createFromArray(values).reshape(shape), dtype);
    }

    private static INDArray random(DataType dtype, long[] shape, long seed) {
        Nd4j.getRandom().setSeed(seed);
        return inType(Nd4j.randn(DataType.DOUBLE, shape), dtype);
    }

    /** {@code values} in {@code dtype}; a converted copy replaces (and closes) the original. */
    private static INDArray inType(INDArray values, DataType dtype) {
        INDArray converted = values.castTo(dtype);
        if (converted != values) values.close();
        return converted;
    }
}
