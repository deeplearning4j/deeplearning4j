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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ColumnParallelLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.QuantizedMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RowParallelLinear;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The fixed-GEMM rows ({@code column_parallel_linear}, {@code row_parallel_linear},
 * {@code vlm_vision_projection} and {@code quantized_matmul}) are native
 * {@code MmulHelper::mmul(A, B, C, 1, 0)}: the op reads no transpose, alpha, beta or arithmetic argument.
 * What integer arguments they carry mean something else (the parallel linears' are tp size, tp rank and
 * gather-or-reduce, which the Java ops always add as {@code {1, 0, 1}}; the Java ops of the other two add
 * none), and the KernelSpec matmul contract decodes the row as an untransposed product with alpha 1, beta 0
 * and legacy arithmetic.
 *
 * <p>Batched-GEMM grouping ({@code detectBatchedGemmGroups}) and the beta pre-zero
 * ({@code matmulReadsOutputBuffer}) have to take a slot's GEMM flags from that contract, not from raw
 * argument positions. Read positionally as a generic matmul's {@code (transA, transB, transZ)}, the
 * parallel linears' default {@code {1, 0, 1}} transposes A: a square input then groups under the wrong
 * layout, and CUDA's batched call, which uses only the group's own transpose flags, multiplies
 * {@code A^T} by {@code B}; any other input fails the layout check and silently drops out of grouping. A
 * non-zero fourth integer argument read as the serial-FMA selector ungroups the slot, and a non-zero
 * second float argument read as beta clears the slot's FULLY_WRITING trait, so every execute pre-zeroes
 * an output the op overwrites in full, and gives the group a beta its members never apply.
 *
 * <p>Every case below is observable on every backend:
 * <ul>
 *   <li>the plan reports exactly one batched-GEMM group of two members whose real dimensions and flags are
 *       the untransposed product ({@code transA=0 transB=0}), square input or not;</li>
 *   <li>each output equals the native op bit for bit on every execution from warmup through replay. Every
 *       operand element is -2, -1, 1 or 2, so each product and partial sum is an integer of magnitude at
 *       most 32 and exact in FLOAT and DOUBLE: no accumulation order, grouped or not, can change a bit, and
 *       an exact cancellation is +0 on every path (no product is a signed zero);</li>
 *   <li>the slot is never pre-zeroed ({@code PREZERO_SEGMENT} reports zero targets), because the row is
 *       FULLY_WRITING whatever its argument vector holds. A plain matmul with beta != 0 does read its
 *       output, and a control case shows the same report does count its pre-zero.</li>
 * </ul>
 * Arguments are given per branch, so a branch carrying matmul-looking arguments is grouped with a branch
 * carrying none: both decode to the same real flags.
 *
 * <p>The same decision point ({@code kernelspec::matmulGemmFlags}) also keeps rows whose integer arguments
 * are not GEMM flags out of grouping, and the report's {@code detectBatchedGemmGroups} counters pin it:
 * <ul>
 *   <li>{@code quantized_matmul} over an integer weight (the packed-code operand) is still read as a fixed
 *       GEMM, so both slots are counted as matmul slots whatever arguments they carry, and only the element
 *       type keeps the pair out of a group; it is never pre-zeroed;</li>
 *   <li>{@code tensormmul}'s integer arguments are the contracted axes
 *       {@code [axe0_size, axes_0..., axe1_size, axes_1...]}. Read positionally on a square pair, the
 *       axes {@code [1, 1, 1, 0]} are {@code transA=1 transB=1}, a layout that passes every check, so the
 *       slots must not be counted as matmul slots at all;</li>
 *   <li>a matmul with a transposed result stores {@code (A @ B)^T}, which a group has no field for: on a
 *       square result the layout checks pass and a group would store the untransposed product.</li>
 * </ul>
 * The last two run next to a plain matmul pair over the same operands that does form one untransposed
 * group, so counters that never reported a group could not satisfy them.
 *
 * <p>{@code setDspNativeAutoCompileEnabled(false)} keeps the plan on the native per-slot and
 * functional-replay path where grouping lives, instead of letting a whole-segment compiled backend claim
 * the segment; {@link GraphExecutionMode#AUTO} manages its own warmup, freeze and replay lifecycle.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP batched-GEMM grouping and pre-zero decode fixed-GEMM rows through their own matmul contract")
public class DspFixedGemmBatchedGroupingTest extends BaseNd4jTestWithBackends {

    private static final String COLUMN_PARALLEL = "column_parallel_linear";
    private static final String ROW_PARALLEL = "row_parallel_linear";
    private static final String VISION_PROJECTION = "vlm_vision_projection";
    private static final String QUANTIZED_MATMUL = "quantized_matmul";
    private static final String TENSORMMUL = "tensormmul";
    private static final List<String> ROWS =
            Arrays.asList(COLUMN_PARALLEL, ROW_PARALLEL, VISION_PROJECTION, QUANTIZED_MATMUL);

    private static final int[] ELEMENT_VALUES = {-2, -1, 1, 2};
    /** The contraction depth: every product and partial sum is an integer of magnitude at most 4 * K = 32. */
    private static final long K = 8;
    /** The output width, unequal to K so the weight is never square. */
    private static final long WIDTH = 6;
    private static final int BRANCHES = 2;
    /** Covers warmup, shape freeze and several replays of the frozen plan, each with fresh input values. */
    private static final int EXECUTIONS = 8;

    private static final Pattern DETECTION = Pattern.compile("detectBatchedGemmGroups: found (\\d+) groups");
    /** The same pass line with its counters: groups, segments, then how many slots each stage kept or refused. */
    private static final Pattern DETECTION_COUNTERS = Pattern.compile("detectBatchedGemmGroups: found (\\d+) groups "
            + "from (\\d+) segments \\(totalMatmuls=(\\d+) resolved=(\\d+) dimFail=(\\d+) depRejected=(\\d+) "
            + "inputRejected=(\\d+) typeRejected=(\\d+) layoutRejected=(\\d+)");
    private static final Pattern GROUP = Pattern.compile("batched GEMM group (\\d+): (\\d+) matmuls, slots "
            + "\\[(\\d+)\\.\\.(\\d+)\\] M=(\\d+) N=(\\d+) K=(\\d+) transA=(\\d+) transB=(\\d+)");
    private static final Pattern PREZERO =
            Pattern.compile("PREZERO_SEGMENT: segStart=(\\d+) segEnd=(\\d+) zeroCount=(\\d+)");

    /** Arguments a fixed-GEMM row ignores and a generic matmul decodes as its GEMM flags. */
    enum Extra {
        /**
         * The row's production arguments: tp size 1, tp rank 0 and gather-or-reduce 1 on the parallel linears
         * (carried by their Java ops), none on {@code vlm_vision_projection} and {@code quantized_matmul}.
         */
        DEFAULTS(new long[0], new double[0]),
        /** iArgs[3] != 0: a generic matmul's serial-FMA arithmetic selector. */
        ARITHMETIC_SELECTOR(new long[] {1, 0, 1, 1}, new double[0]),
        /** tArgs[1] != 0: a generic matmul's beta, which makes it read, and so pre-zero, its output. */
        BETA(new long[0], new double[] {1.0, 0.5}),
        /** tArgs[0] != 1: a generic matmul's alpha. */
        ALPHA(new long[0], new double[] {2.0, 0.0}),
        /** All of them at once. */
        EVERYTHING(new long[] {1, 0, 1, 1}, new double[] {2.0, 0.5});

        final long[] iArgs;
        final double[] tArgs;

        Extra(long[] iArgs, double[] tArgs) {
            this.iArgs = iArgs;
            this.tArgs = tArgs;
        }
    }

    /** The input's leading extent. */
    enum Layout {
        /**
         * x is [K, K]: a decoded transpose of x is still a valid operand, so a wrong decode computes another
         * product instead of failing a layout check.
         */
        SQUARE(K),
        /** x is [4, K]: a decoded transpose of x contradicts the weight's rows and ungroups the slot. */
        RECTANGULAR(4);

        final long rows;

        Layout(long rows) {
            this.rows = rows;
        }
    }

    /** One graph: the row, the dtype, the input layout and the arguments of each of the two branches. */
    static final class Case {
        final String row;
        final DataType dtype;
        final Layout layout;
        final Extra first;
        final Extra second;

        Case(String row, DataType dtype, Layout layout, Extra first, Extra second) {
            this.row = row;
            this.dtype = dtype;
            this.layout = layout;
            this.first = first;
            this.second = second;
        }

        Extra extraOf(int branch) {
            return branch == 0 ? first : second;
        }

        @Override
        public String toString() {
            return row + "/" + dtype + "/" + layout + "/" + first + (first == second ? "" : "+" + second);
        }
    }

    private boolean previousDsp;

    @Override
    public char ordering() {
        return 'c';
    }

    @BeforeEach
    void enableDspDiagnostics() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.initialize();
    }

    @AfterEach
    void restoreDsp() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /** Every row, dtype and layout with the row's production arguments on both branches. */
    static Stream<Arguments> defaultArgumentCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(configured -> {
            Nd4jBackend backend = (Nd4jBackend) configured.get()[0];
            List<Arguments> cases = new ArrayList<>();
            for (String row : ROWS)
                for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE))
                    for (Layout layout : Layout.values())
                        cases.add(argumentsOf(new Case(row, dtype, layout, Extra.DEFAULTS, Extra.DEFAULTS), backend));
            return cases.stream();
        });
    }

    /**
     * Every row with each matmul-looking argument vector on both branches, and on the first branch only (the
     * second keeps its production arguments). The square layout makes every transposed decode of x a valid
     * product, so a wrong decode changes the values and not only the group count.
     */
    static Stream<Arguments> extraArgumentCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(configured -> {
            Nd4jBackend backend = (Nd4jBackend) configured.get()[0];
            List<Arguments> cases = new ArrayList<>();
            for (String row : ROWS)
                for (Extra extra : Extra.values()) {
                    if (extra == Extra.DEFAULTS) continue;
                    cases.add(argumentsOf(new Case(row, DataType.FLOAT, Layout.SQUARE, extra, extra), backend));
                    cases.add(argumentsOf(new Case(row, DataType.FLOAT, Layout.SQUARE, extra, Extra.DEFAULTS),
                            backend));
                }
            return cases.stream();
        });
    }

    private static Arguments argumentsOf(Case c, Nd4jBackend backend) {
        return Arguments.of(Named.of(c + "/" + backend.getClass().getSimpleName(), c), backend);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("defaultArgumentCases")
    @DisplayName("two same-shape fixed-GEMM slots form one untransposed group and equal native bit for bit")
    void twoSameShapeFixedGemmSlotsGroupAndMatchNative(Case c, Nd4jBackend backend) throws Exception {
        runCase(c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("extraArgumentCases")
    @DisplayName("fixed-GEMM slots carrying matmul-looking arguments stay grouped, FULLY_WRITING and exact")
    void fixedGemmSlotsKeepTheirContractUnderMatmulLookingArguments(Case c, Nd4jBackend backend) throws Exception {
        runCase(c);
    }

    private void runCase(Case c) throws Exception {
        long[] xShape = {c.layout.rows, K};
        long[] wShape = {K, WIDTH};
        long[] outShape = {c.layout.rows, WIDTH};
        String[] outNames = {"out0", "out1"};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.EXECUTE | DspDiagnostics.MEMORY);
             SameDiff sd = SameDiff.create()) {
            for (int b = 0; b < BRANCHES; b++) {
                SDVariable x = sd.placeHolder("x" + b, c.dtype, xShape);
                SDVariable w = sd.placeHolder("w" + b, c.dtype, wShape);
                fixedGemm(sd, c.row, x, w, c.dtype, c.extraOf(b)).rename(outNames[b]);
            }
            configureDsp(sd, outNames);

            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray[] xVal = new INDArray[BRANCHES];
                INDArray[] wVal = new INDArray[BRANCHES];
                for (int b = 0; b < BRANCHES; b++) {
                    xVal[b] = exactValues(c.dtype, 4 * iteration + 2 * b, xShape);
                    wVal[b] = exactValues(c.dtype, 4 * iteration + 2 * b + 1, wShape);
                    inputs.put("x" + b, xVal[b]);
                    inputs.put("w" + b, wVal[b]);
                }

                Map<String, INDArray> actual = sd.output(inputs, outNames);

                for (int b = 0; b < BRANCHES; b++) {
                    Extra extra = c.extraOf(b);
                    INDArray expected = nativeResult(c.row, xVal[b], wVal[b], iArgsOf(c.row, extra), extra.tArgs,
                            outShape);
                    INDArray actualBranch = actual.get(outNames[b]);
                    assertNotNull(actualBranch, c + " branch " + b + " iteration " + iteration + ": no output");
                    assertSameBits(expected, actualBranch, c + " branch " + b + " iteration " + iteration);
                }
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                    "DspFixedGemmBatchedGroupingTest[" + c + "]");

            String report = DspDiagnostics.getJsonReport();
            assertOneRealFlagGroup(report, c);
            assertNeverPrezeroed(report, c);
        }
    }

    /**
     * A matmul with beta != 0 reads its output, so DSP pre-zeroes it. This is the contract the fixed-GEMM
     * rows are measured against above, and the proof that the report used there counts a pre-zero at all: a
     * report that never named one would make every "never pre-zeroed" assertion vacuous.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("a plain matmul with beta != 0 is pre-zeroed, and the report counts it")
    void aMatmulReadingItsOutputIsPrezeroed(Nd4jBackend backend) {
        long[] xShape = {K, K};
        long[] yShape = {K, WIDTH};
        String[] outNames = {"out0", "out1"};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.EXECUTE | DspDiagnostics.MEMORY);
             SameDiff sd = SameDiff.create()) {
            for (int b = 0; b < BRANCHES; b++) {
                SDVariable x = sd.placeHolder("x" + b, DataType.FLOAT, xShape);
                SDVariable y = sd.placeHolder("w" + b, DataType.FLOAT, yShape);
                new Mmul(sd, x, y, 1.0, 0.5, false, false).outputVariable().rename(outNames[b]);
            }
            configureDsp(sd, outNames);

            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                for (int b = 0; b < BRANCHES; b++) {
                    inputs.put("x" + b, exactValues(DataType.FLOAT, 4 * iteration + 2 * b, xShape));
                    inputs.put("w" + b, exactValues(DataType.FLOAT, 4 * iteration + 2 * b + 1, yShape));
                }
                sd.output(inputs, outNames);
            }

            String report = DspDiagnostics.getJsonReport();
            assertNotNull(report, "no DSP diagnostics report was captured");
            assertTrue(maxPrezeroCount(report) > 0,
                    "a matmul with beta 0.5 reads its output and must be pre-zeroed; the MEMORY report names no "
                            + "pre-zero target" + excerpt(report));
        }
    }

    /**
     * A fixed-GEMM slot decodes to beta 0 and a matmul with beta 0.5 to beta 0.5: they are different group
     * signatures, so the pair must not be merged even though their shapes and dtypes are equal. The fixed GEMM
     * keeps its own bits.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("a fixed-GEMM slot does not group with a same-shape matmul whose beta differs")
    void aFixedGemmDoesNotJoinAMatmulWithADifferentBeta(Nd4jBackend backend) throws Exception {
        long[] xShape = {K, K};
        long[] wShape = {K, WIDTH};
        long[] outShape = {K, WIDTH};
        String[] outNames = {"out0", "out1"};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.EXECUTE | DspDiagnostics.MEMORY);
             SameDiff sd = SameDiff.create()) {
            SDVariable fixedX = sd.placeHolder("x0", DataType.FLOAT, xShape);
            SDVariable fixedW = sd.placeHolder("w0", DataType.FLOAT, wShape);
            fixedGemm(sd, COLUMN_PARALLEL, fixedX, fixedW, DataType.FLOAT, Extra.DEFAULTS).rename(outNames[0]);
            SDVariable matmulX = sd.placeHolder("x1", DataType.FLOAT, xShape);
            SDVariable matmulW = sd.placeHolder("w1", DataType.FLOAT, wShape);
            new Mmul(sd, matmulX, matmulW, 1.0, 0.5, false, false).outputVariable().rename(outNames[1]);
            configureDsp(sd, outNames);

            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray x = exactValues(DataType.FLOAT, 4 * iteration, xShape);
                INDArray w = exactValues(DataType.FLOAT, 4 * iteration + 1, wShape);
                inputs.put("x0", x);
                inputs.put("w0", w);
                inputs.put("x1", exactValues(DataType.FLOAT, 4 * iteration + 2, xShape));
                inputs.put("w1", exactValues(DataType.FLOAT, 4 * iteration + 3, wShape));

                Map<String, INDArray> actual = sd.output(inputs, outNames);

                INDArray expected = nativeResult(COLUMN_PARALLEL, x, w, iArgsOf(COLUMN_PARALLEL, Extra.DEFAULTS),
                        Extra.DEFAULTS.tArgs, outShape);
                assertNotNull(actual.get(outNames[0]), "iteration " + iteration + ": no fixed-GEMM output");
                assertSameBits(expected, actual.get(outNames[0]), "fixed GEMM, iteration " + iteration);
            }

            String report = DspDiagnostics.getJsonReport();
            assertNotNull(report, "no DSP diagnostics report was captured");
            int groups = lastDetectedGroups(report);
            assertTrue(groups >= 0, "no detectBatchedGemmGroups pass was reported" + excerpt(report));
            assertEquals(0, groups, "a fixed-GEMM slot (beta 0) and a matmul with beta 0.5 have different group "
                    + "signatures and must not be merged" + excerpt(report));
        }
    }

    /** Every backend with each argument vector a fixed-GEMM row ignores, over FLOAT activations and INT8 weights. */
    static Stream<Arguments> integerWeightCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(configured -> {
            Nd4jBackend backend = (Nd4jBackend) configured.get()[0];
            List<Arguments> cases = new ArrayList<>();
            for (Extra extra : Arrays.asList(Extra.DEFAULTS, Extra.ARITHMETIC_SELECTOR, Extra.BETA,
                    Extra.EVERYTHING))
                cases.add(Arguments.of(Named.of(QUANTIZED_MATMUL + "/FLOAT x INT8/" + extra + "/"
                        + backend.getClass().getSimpleName(), extra), backend));
            return cases.stream();
        });
    }

    /** Every backend with each floating dtype tensormmul takes. */
    static Stream<Arguments> floatingTypeCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(configured -> {
            Nd4jBackend backend = (Nd4jBackend) configured.get()[0];
            List<Arguments> cases = new ArrayList<>();
            for (DataType type : Arrays.asList(DataType.FLOAT, DataType.DOUBLE))
                cases.add(Arguments.of(Named.of(type + "/" + backend.getClass().getSimpleName(), type), backend));
            return cases.stream();
        });
    }

    /**
     * {@code quantized_matmul} multiplies FLOAT activations by an integer weight (its packed-code operand) in
     * native {@code mmul(A, B, C, 1, 0)} with FLOAT output. The slot is a fixed GEMM exactly like the float
     * ones, so whatever arguments it carries both slots are counted as matmul slots, and the integer weight is
     * the only reason the pair does not group ({@code typeRejected}). The arguments are not read, so an
     * arithmetic selector must not ungroup the slot before that count and a beta must not pre-zero its output.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("integerWeightCases")
    @DisplayName("quantized_matmul over integer weights is read as a fixed GEMM and refused only by element type")
    void integerWeightQuantizedMatmulIsRefusedOnlyByElementType(Extra extra, Nd4jBackend backend) throws Exception {
        String context = QUANTIZED_MATMUL + " FLOAT x INT8 " + extra;
        PairRun run = runPair(context, DataType.FLOAT, DataType.INT8, new long[] {K, K}, new long[] {K, WIDTH},
                new long[] {K, WIDTH}, (sd, x, w) -> fixedGemm(sd, QUANTIZED_MATMUL, x, w, DataType.FLOAT, extra),
                QUANTIZED_MATMUL, iArgsOf(QUANTIZED_MATMUL, extra), extra.tArgs);

        Detection pass = lastDetection(run.report);
        assertNotNull(pass, context + ": no detectBatchedGemmGroups pass was reported" + excerpt(run.report));
        assertEquals(BRANCHES, pass.totalMatmuls, context + ": both slots are fixed GEMMs whatever arguments they "
                + "carry, so both are counted as matmul slots" + excerpt(run.report));
        assertEquals(BRANCHES, pass.typeRejected, context + ": the integer weight is what must keep the pair out "
                + "of a group" + excerpt(run.report));
        assertEquals(0, pass.groups, context + ": a batched GEMM holds no integer operand" + excerpt(run.report));
        assertNeverPrezeroed(run.report, context);
    }

    /**
     * tensormmul's integer arguments are {@code [axe0_size, axes_0..., axe1_size, axes_1...]}. For the plain
     * product of two square operands they are {@code [1, 1, 1, 0]}: read as GEMM flags that is
     * {@code transA=1 transB=1}, which passes every layout check on a square pair, so two such slots would
     * form a group that stores {@code A^T @ B^T}. They are not GEMM slots, so the pass counts none and forms
     * no group, and each output stays equal to native. The float arguments are no GEMM argument either: a
     * second one is not a beta, so the output is never pre-zeroed. A plain matmul pair over the same operands
     * forms one untransposed group in the same harness.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("floatingTypeCases")
    @DisplayName("tensormmul's contracted axes are not GEMM flags: no matmul slot is counted and no group forms")
    void tensormmulAxesAreNotReadAsTransposes(DataType dtype, Nd4jBackend backend) throws Exception {
        long[] square = {K, K};
        long[] axes = {1, 1, 1, 0};
        String context = TENSORMMUL + " " + dtype;
        PairRun contraction = runPair(context, dtype, dtype, square, square, square,
                (sd, x, y) -> rowOp(sd, TENSORMMUL, new SDVariable[] {x, y}, dtype, axes, new double[0]),
                TENSORMMUL, axes, new double[0]);

        Detection pass = lastDetection(contraction.report);
        assertNotNull(pass, context + ": no detectBatchedGemmGroups pass was reported" + excerpt(contraction.report));
        assertEquals(0, pass.totalMatmuls, context + ": its integer arguments are contracted axes, so its slots "
                + "are not GEMM slots" + excerpt(contraction.report));
        assertEquals(0, pass.groups, context + ": no group may form" + excerpt(contraction.report));
        assertFalse(GROUP.matcher(contraction.report).find(), context + ": no group line may be reported"
                + excerpt(contraction.report));
        assertNeverPrezeroed(contraction.report, context);

        // Its native op reads no float argument, so a second one is not a beta: the output is overwritten whole
        // and is never pre-zeroed, whatever the call carries.
        double[] floats = {1.0, 0.5};
        String withFloats = context + " carrying float arguments " + Arrays.toString(floats);
        PairRun floating = runPair(withFloats, dtype, dtype, square, square, square,
                (sd, x, y) -> rowOp(sd, TENSORMMUL, new SDVariable[] {x, y}, dtype, axes, floats),
                TENSORMMUL, axes, floats);
        assertNeverPrezeroed(floating.report, withFloats);

        String control = "plain matmul over the tensormmul operands " + dtype;
        PairRun plain = runPair(control, dtype, dtype, square, square, square,
                (sd, x, y) -> new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable(), "matmul",
                new long[] {0, 0, 0}, new double[] {1.0, 0.0});
        assertOneUntransposedGroup(plain.report, control, K, K, K);
    }

    /**
     * A matmul with a transposed result stores {@code (A @ B)^T}; a batched GEMM group has transpose fields for
     * A and B only. With a square result ({@code x [4, K] @ y [K, 4]}) a group would pass every layout check and
     * store the untransposed product, so the slot must not be a group member. The native results are checked
     * to differ from their own transposes, which is what makes an untransposed store visible. The same
     * operands without the result transpose form one untransposed group.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("a matmul with a transposed result has no group field: it is no group member and stays exact")
    void aTransposedResultMatmulIsNeverGrouped(Nd4jBackend backend) throws Exception {
        long rows = 4;
        long[] xShape = {rows, K};
        long[] yShape = {K, rows};
        long[] result = {rows, rows};
        String context = "matmul with a transposed result";
        PairRun transposed = runPair(context, DataType.FLOAT, DataType.FLOAT, xShape, yShape, result,
                (sd, x, y) -> new Mmul(sd, x, y, false, false, true).outputVariable(), "matmul",
                new long[] {0, 0, 1}, new double[] {1.0, 0.0});

        assertTrue(transposed.oracles.stream().anyMatch(oracle -> !isSymmetric(oracle)),
                context + ": every native result equals its own transpose, so a store without the transpose "
                        + "could not be told from the right one");
        Detection pass = lastDetection(transposed.report);
        assertNotNull(pass, context + ": no detectBatchedGemmGroups pass was reported"
                + excerpt(transposed.report));
        assertEquals(0, pass.totalMatmuls, context + ": a transposed result is no GEMM slot of a group"
                + excerpt(transposed.report));
        assertEquals(0, pass.groups, context + ": no group may form" + excerpt(transposed.report));
        assertFalse(GROUP.matcher(transposed.report).find(), context + ": no group line may be reported"
                + excerpt(transposed.report));
        assertNeverPrezeroed(transposed.report, context);

        String control = "matmul without the result transpose";
        PairRun plain = runPair(control, DataType.FLOAT, DataType.FLOAT, xShape, yShape, result,
                (sd, x, y) -> new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable(), "matmul",
                new long[] {0, 0, 0}, new double[] {1.0, 0.0});
        assertOneUntransposedGroup(plain.report, control, rows, rows, K);
    }

    /**
     * Two same-shape branches of one op in one graph, run through warmup, freeze and replay. Every output of
     * every execution must equal the native op ({@code nativeRow} with helpers off and the given arguments)
     * bit for bit: the operand elements are {@link #ELEMENT_VALUES}, so every product and partial sum is an
     * exact integer in any accumulation order.
     */
    private PairRun runPair(String context, DataType xType, DataType yType, long[] xShape, long[] yShape,
                            long[] outShape, BranchOp op, String nativeRow, long[] nativeIArgs,
                            double[] nativeTArgs) throws Exception {
        String[] outNames = {"out0", "out1"};
        List<INDArray> oracles = new ArrayList<>();

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(DspDiagnostics.EXECUTE | DspDiagnostics.MEMORY);
             SameDiff sd = SameDiff.create()) {
            for (int b = 0; b < BRANCHES; b++) {
                SDVariable x = sd.placeHolder("x" + b, xType, xShape);
                SDVariable y = sd.placeHolder("w" + b, yType, yShape);
                op.build(sd, x, y).rename(outNames[b]);
            }
            configureDsp(sd, outNames);

            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray[] xVal = new INDArray[BRANCHES];
                INDArray[] yVal = new INDArray[BRANCHES];
                for (int b = 0; b < BRANCHES; b++) {
                    xVal[b] = exactValues(xType, 4 * iteration + 2 * b, xShape);
                    yVal[b] = exactValues(yType, 4 * iteration + 2 * b + 1, yShape);
                    inputs.put("x" + b, xVal[b]);
                    inputs.put("w" + b, yVal[b]);
                }

                Map<String, INDArray> actual = sd.output(inputs, outNames);

                for (int b = 0; b < BRANCHES; b++) {
                    INDArray expected = nativeResult(nativeRow, xVal[b], yVal[b], nativeIArgs, nativeTArgs, outShape);
                    INDArray actualBranch = actual.get(outNames[b]);
                    String where = context + " branch " + b + " iteration " + iteration;
                    assertNotNull(actualBranch, where + ": no output");
                    assertSameBits(expected, actualBranch, where);
                    oracles.add(expected);
                }
            }

            String report = DspDiagnostics.getJsonReport();
            assertNotNull(report, context + ": no DSP diagnostics report was captured");
            return new PairRun(report, oracles);
        }
    }

    /** What one two-branch run produced: the DSP diagnostics report and every native result its outputs matched. */
    private static final class PairRun {
        final String report;
        final List<INDArray> oracles;

        PairRun(String report, List<INDArray> oracles) {
            this.report = report;
            this.oracles = oracles;
        }
    }

    /** Builds one branch's op over its two placeholders. */
    private interface BranchOp {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
    }

    /** The counters of one {@code detectBatchedGemmGroups} pass. */
    private static final class Detection {
        final int groups;
        final int totalMatmuls;
        final int typeRejected;

        Detection(int groups, int totalMatmuls, int typeRejected) {
            this.groups = groups;
            this.totalMatmuls = totalMatmuls;
            this.typeRejected = typeRejected;
        }
    }

    /** The last detection pass in the report, or null when none was reported. */
    private static Detection lastDetection(String report) {
        Matcher found = DETECTION_COUNTERS.matcher(report);
        Detection last = null;
        while (found.find())
            last = new Detection(Integer.parseInt(found.group(1)), Integer.parseInt(found.group(3)),
                    Integer.parseInt(found.group(8)));
        return last;
    }

    /**
     * The last detection pass counted both slots as matmul slots and formed exactly one group of both, and
     * every reported group line is the untransposed product of the given dimensions.
     */
    private static void assertOneUntransposedGroup(String report, String context, long m, long n, long k) {
        Detection pass = lastDetection(report);
        assertNotNull(pass, context + ": no detectBatchedGemmGroups pass was reported" + excerpt(report));
        assertEquals(BRANCHES, pass.totalMatmuls, context + ": both slots must be counted as matmul slots"
                + excerpt(report));
        assertEquals(1, pass.groups, context + ": two same-shape plain matmuls must form exactly one group"
                + excerpt(report));

        Matcher group = GROUP.matcher(report);
        int lines = 0;
        while (group.find()) {
            lines++;
            String line = context + ": group line '" + group.group() + "'";
            assertEquals(BRANCHES, Integer.parseInt(group.group(2)), line + " member count");
            assertEquals(m, Long.parseLong(group.group(5)), line + " M");
            assertEquals(n, Long.parseLong(group.group(6)), line + " N");
            assertEquals(k, Long.parseLong(group.group(7)), line + " K");
            assertEquals(0, Integer.parseInt(group.group(8)), line + " transA");
            assertEquals(0, Integer.parseInt(group.group(9)), line + " transB");
        }
        assertTrue(lines > 0, context + ": the detection pass reported a group but no group line" + excerpt(report));
    }

    /** True when the square FLOAT array equals its own transpose element for element. */
    private static boolean isSymmetric(INDArray square) {
        int n = (int) square.size(0);
        float[] values = square.dup('c').data().asFloat();
        for (int row = 0; row < n; row++)
            for (int col = row + 1; col < n; col++)
                if (values[row * n + col] != values[col * n + row]) return false;
        return true;
    }

    private static void configureDsp(SameDiff sd, String[] outNames) {
        sd.setOutputs(outNames);
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(false);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
    }

    /**
     * One fixed-GEMM slot. The rows with a Java op ({@code column_parallel_linear} and
     * {@code row_parallel_linear}, which add tp size 1, tp rank 0, gather-or-reduce 1, and
     * {@code quantized_matmul}, which adds no argument) are built through it under their production
     * arguments; every other combination is a generic op that carries exactly the given arguments.
     */
    private static SDVariable fixedGemm(SameDiff sd, String row, SDVariable x, SDVariable w, DataType dtype,
                                        Extra extra) {
        if (extra == Extra.DEFAULTS && row.equals(COLUMN_PARALLEL)) {
            return new ColumnParallelLinear(sd, x, w).outputVariable();
        }
        if (extra == Extra.DEFAULTS && row.equals(ROW_PARALLEL)) {
            return new RowParallelLinear(sd, x, w).outputVariable();
        }
        if (extra == Extra.DEFAULTS && row.equals(QUANTIZED_MATMUL)) {
            return new QuantizedMatmul(sd, x, w).outputVariable();
        }
        return rowOp(sd, row, new SDVariable[] {x, w}, dtype, iArgsOf(row, extra), extra.tArgs);
    }

    /** A generic op of {@code row} over {@code inputs} that carries exactly the given arguments. */
    private static SDVariable rowOp(SameDiff sd, String row, SDVariable[] inputs, DataType outputType, long[] iArgs,
                                    double[] tArgs) {
        DynamicCustomOp op = new DynamicCustomOp(row, sd, inputs, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(outputType);
            }
        };
        op.addIArgument(iArgs);
        op.addTArgument(tArgs);
        return op.outputVariable();
    }

    /** The integer arguments the graph op of {@code row} carries under {@code extra}. */
    private static long[] iArgsOf(String row, Extra extra) {
        if (extra != Extra.DEFAULTS) return extra.iArgs;
        return row.equals(COLUMN_PARALLEL) || row.equals(ROW_PARALLEL) ? new long[] {1, 0, 1} : new long[0];
    }

    /** The native op with helpers off, run with the given arguments: the oracle every output is held to. */
    private static INDArray nativeResult(String row, INDArray x, INDArray w, long[] iArgs, double[] tArgs,
                                         long[] outShape) throws Exception {
        INDArray[] inputs = {x, w};
        INDArray result = Nd4j.create(x.dataType(), outShape);
        DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).build();
        op.addIArgument(iArgs);
        op.addTArgument(tArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(result);
            ctx.setIArguments(iArgs);
            ctx.setTArguments(tArgs);
            Nd4j.exec(op, ctx);
        }
        return result;
    }

    /** Deterministic elements of {@link #ELEMENT_VALUES}, a different pattern for each seed, stored in {@code dtype}. */
    private static INDArray exactValues(DataType dtype, int seed, long... shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        double[] values = new double[(int) length];
        long state = 0x2545F4914F6CDD1DL * (seed + 1);
        for (int i = 0; i < values.length; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            values[i] = ELEMENT_VALUES[(int) ((state >>> 33) & 3)];
        }
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(dtype);
    }

    /** Raw-bit equality: a +0 / -0 difference is a different value here, never within rounding. */
    private static void assertSameBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (expected.dataType() == DataType.DOUBLE) {
            double[] e = expected.dup().data().asDouble();
            double[] a = actual.dup().data().asDouble();
            for (int i = 0; i < e.length; i++)
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                        context + ": element " + i + " native " + e[i] + " vs DSP " + a[i]);
        } else {
            float[] e = expected.dup().data().asFloat();
            float[] a = actual.dup().data().asFloat();
            for (int i = 0; i < e.length; i++)
                assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                        context + ": element " + i + " native " + e[i] + " vs DSP " + a[i]);
        }
    }

    /**
     * The last detection pass reported exactly one group of two members, and every reported group line is the
     * untransposed product of the real operand dimensions.
     */
    private static void assertOneRealFlagGroup(String report, Case c) {
        assertTrue(report != null && !report.isEmpty(), c + ": no DSP diagnostics report was captured");
        int groups = lastDetectedGroups(report);
        assertTrue(groups >= 0, c + ": no detectBatchedGemmGroups pass was reported" + excerpt(report));
        assertEquals(1, groups, c + ": two same-shape fixed-GEMM slots with equal real flags must form exactly one "
                + "group" + excerpt(report));

        Matcher group = GROUP.matcher(report);
        int lines = 0;
        while (group.find()) {
            lines++;
            String line = c + ": group line '" + group.group() + "'";
            assertEquals(BRANCHES, Integer.parseInt(group.group(2)), line + " member count");
            assertEquals(c.layout.rows, Long.parseLong(group.group(5)), line + " M");
            assertEquals(WIDTH, Long.parseLong(group.group(6)), line + " N");
            assertEquals(K, Long.parseLong(group.group(7)), line + " K");
            assertEquals(0, Integer.parseInt(group.group(8)), line + " transA: a fixed GEMM never transposes A");
            assertEquals(0, Integer.parseInt(group.group(9)), line + " transB: a fixed GEMM never transposes B");
        }
        assertTrue(lines > 0, c + ": the detection pass reported a group but no group line" + excerpt(report));
    }

    /** No pre-zero pass named a target: the rows are FULLY_WRITING whatever their argument vectors hold. */
    private static void assertNeverPrezeroed(String report, Case c) {
        assertNeverPrezeroed(report, c.toString());
    }

    /** The same check for the graph {@code context} describes: none of its slots reads its own output. */
    private static void assertNeverPrezeroed(String report, String context) {
        Matcher prezero = PREZERO.matcher(report);
        while (prezero.find()) {
            assertEquals(0, Integer.parseInt(prezero.group(3)), context + ": slots [" + prezero.group(1) + ".."
                    + prezero.group(2) + "] were pre-zeroed, but no slot of this graph reads its own output"
                    + excerpt(report));
        }
    }

    /** The group count of the last detection pass in the report, or -1 when no pass was reported. */
    private static int lastDetectedGroups(String report) {
        Matcher found = DETECTION.matcher(report);
        int groups = -1;
        while (found.find()) groups = Integer.parseInt(found.group(1));
        return groups;
    }

    /** The largest pre-zero target count any pre-zero pass in the report named, 0 when it named none. */
    private static int maxPrezeroCount(String report) {
        Matcher prezero = PREZERO.matcher(report);
        int max = 0;
        while (prezero.find()) max = Math.max(max, Integer.parseInt(prezero.group(3)));
        return max;
    }

    /** The detection, group and pre-zero lines of the report, for an assertion message. */
    private static String excerpt(String report) {
        StringBuilder lines = new StringBuilder("\nreported:");
        for (Pattern pattern : new Pattern[] {DETECTION_COUNTERS, GROUP, PREZERO}) {
            Matcher match = pattern.matcher(report);
            while (match.find()) lines.append("\n  ").append(match.group());
        }
        return lines.toString();
    }
}
