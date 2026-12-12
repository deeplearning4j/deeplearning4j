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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A GEMM row's fourth integer argument selects its arithmetic only on the plain matmul row: 0 is the legacy
 * recurrence, 1 is SERIAL_FMA, an ordered K recurrence that no vendor GEMM keeps.
 * {@code dsp::hasNonLegacyMatmulArithmetic} reads it through the row's matmul contract
 * ({@code kernelspec::matmulGemmFlags}), never off the raw integer arguments, and the consumer visible from
 * Java is Triton's default compile scope: a MATMUL section is outside it ({@code "section category MATMUL is
 * not compiled by default (tritonCompileAll=false)"}), except a serial-FMA matmul, which has no vendor GEMM to
 * fall back on and so is compiled.
 *
 * <p>{@code xw_plus_b} (operands [x, w, bias]) and {@code batched_gemm} (operands [alpha, beta, A, B]) share
 * the GEMM expansion but keep their own argument conventions: {@code xw_plus_b} reads at most three
 * transposes, {@code batched_gemm} reads two transposes and, in the BLAS-style vector, its dimensions after
 * them. A non-zero value at iArgs[3] is no arithmetic selector on either, so the scope floor stays in force
 * and the plan runs the slot natively, exactly as it does without that value.
 *
 * <p>The observable is the plan's own per-slot compilation audit ({@link DspDebugger#findOpLowering}) under
 * {@link GraphExecutionMode#TRITON}, which places every segment on the Triton lane. A multiply feeds each row
 * so the segment has a compiled range, and every output of every execution equals the native op (helpers off)
 * bit for bit: the operand elements are {@code -2, -1, 1, 2}, so every product and partial sum is an exact
 * integer in any accumulation order. A case is held to what the lane does with the same slot when the scope is
 * widened ({@code tritonCompileAll}): when the lane does not compile the slot even then, the integer argument
 * has no observable effect on it and the case is skipped with the lane's own reason.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("A GEMM row's fourth integer argument lifts Triton's default compile scope only where it selects arithmetic")
public class DspGemmArithmeticSelectorScopeTest extends BaseNd4jTestWithBackends {

    /** The reason text of Triton's default-scope floor (TritonCompileScope.cpp), without its category prefix. */
    private static final String SCOPE_FLOOR = "is not compiled by default (tritonCompileAll=false)";
    private static final String MATMUL = "matmul";
    private static final String XW_PLUS_B = "xw_plus_b";
    private static final String BATCHED_GEMM = "batched_gemm";

    private static final long ROWS = 3;
    private static final long K = 5;
    private static final long N = 4;
    private static final int[] ELEMENT_VALUES = {-2, -1, 1, 2};
    /** Covers warmup, shape freeze and the compiled replay of the frozen plan. */
    private static final int EXECUTIONS = 20;
    /** A matmul's integer arguments with the serial-FMA arithmetic selected: no transposes, selector 1. */
    private static final long[] SERIAL_FMA = {0, 0, 0, 1};

    /** A GEMM-expansion row with its own argument convention, and the call that puts a non-zero value at iArgs[3]. */
    enum Row {
        /** Operands [x, w, bias]; its integer arguments are transposes, none in the plain call. */
        XW_PLUS_B_ROW(XW_PLUS_B, new long[0], new long[] {0, 0, 0, 1}),
        /** Operands [alpha, beta, A, B]; two transposes, and the BLAS-style vector adds the dimensions after them. */
        BATCHED_GEMM_ROW(BATCHED_GEMM, new long[] {0, 0}, new long[] {0, 0, ROWS, N, K, K, N, N});

        final String row;
        final long[] plain;
        final long[] withFourthArgument;

        Row(String row, long[] plain, long[] withFourthArgument) {
            this.row = row;
            this.plain = plain;
            this.withFourthArgument = withFourthArgument;
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }

    /** Every backend with each row and each floating dtype the Triton lanes compile. */
    static Stream<Arguments> rowCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(configured -> {
            Nd4jBackend backend = (Nd4jBackend) configured.get()[0];
            List<Arguments> cases = new ArrayList<>();
            for (Row row : Row.values())
                for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE))
                    cases.add(Arguments.of(Named.of(row.row + "/" + dtype + "/" + backend.getClass().getSimpleName(),
                            row), dtype, backend));
            return cases.stream();
        });
    }

    /** Every backend with each floating dtype the Triton lanes compile. */
    static Stream<Arguments> dtypeCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(configured -> {
            Nd4jBackend backend = (Nd4jBackend) configured.get()[0];
            List<Arguments> cases = new ArrayList<>();
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE))
                cases.add(Arguments.of(Named.of(MATMUL + "/" + dtype + "/" + backend.getClass().getSimpleName(),
                        dtype), backend));
            return cases.stream();
        });
    }

    /**
     * With the scope as configured by default, the row stays native whether or not iArgs[3] holds a value: the
     * plain call shows the floor applies to the row at all, and the call with the fourth value must show the
     * same floor. The scope is then widened over a different row count, so no compiled program of the first two
     * runs can be shared with it, to show that the lane compiles this exact slot when the floor is lifted.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("rowCases")
    @DisplayName("a non-zero fourth integer argument on a row with its own argument convention keeps the scope floor")
    void aFourthIntegerArgumentKeepsTheScopeFloor(Row row, DataType dtype, Nd4jBackend backend) throws Exception {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        assumeFalse(backend.getClass().getSimpleName().toLowerCase().contains("vulkan"),
                "Triton GEMM default-scope floor applies to Triton CPU/CUDA lanes, not Vulkan");
        String context = row.row + " " + dtype;
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDebugger.OpLoweringInfo plain;
        DspDebugger.OpLoweringInfo withFourth;
        DspDebugger.OpLoweringInfo widened;
        try {
            environment.setTritonCompileAll(false);
            plain = lowering(row.row, dtype, row.plain, ROWS);
            withFourth = lowering(row.row, dtype, row.withFourthArgument, ROWS);
            environment.setTritonCompileAll(true);
            widened = lowering(row.row, dtype, row.plain, ROWS + 1);
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            InferenceSession.setDynamicShapePlanEnabled(dspBefore);
        }

        assumeTrue(widened.wasCompiled, context + ": the lane does not compile this slot even with the scope "
                + "widened, so the arithmetic decode cannot show in the scope: " + describe(widened));
        assertTrue(widened.lane.contains("Triton"), context + ": the widened slot ran on '" + widened.lane
                + "', not on a Triton lane: " + describe(widened));
        assertScopeFloor(plain, context + " without a fourth argument");
        assertScopeFloor(withFourth, context + " with the fourth argument " + row.withFourthArgument[3]);
    }

    /**
     * The lift that the cases above must not trigger: a matmul with the serial-FMA selector has no vendor GEMM to
     * fall back on, so the default scope floor does not apply to it and the lane compiles it. This is the control
     * that shows the audit tells a lifted slot from a floored one.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("dtypeCases")
    @DisplayName("a serial-FMA matmul is outside the scope floor and is compiled by the Triton lane")
    void aSerialFmaMatmulLiftsTheScopeFloor(DataType dtype, Nd4jBackend backend) throws Exception {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        assumeFalse(backend.getClass().getSimpleName().toLowerCase().contains("vulkan"),
                "Triton GEMM default-scope floor applies to Triton CPU/CUDA lanes, not Vulkan");
        String context = "serial-FMA " + MATMUL + " " + dtype;
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDebugger.OpLoweringInfo info;
        try {
            environment.setTritonCompileAll(false);
            info = lowering(MATMUL, dtype, SERIAL_FMA, ROWS);
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            InferenceSession.setDynamicShapePlanEnabled(dspBefore);
        }

        assertFalse(info.reason.contains(SCOPE_FLOOR), context + ": the scope floor applied to a slot that has no "
                + "vendor GEMM to fall back on: " + describe(info));
        assumeTrue(info.wasCompiled, context + ": the lane declines the slot for its own reason, so the lift is "
                + "not observable: " + describe(info));
        assertTrue(info.lane.contains("Triton"), context + ": compiled on '" + info.lane
                + "', not on a Triton lane: " + describe(info));
    }

    /** The slot stays native for the default-scope floor itself, not for any other reason. */
    private static void assertScopeFloor(DspDebugger.OpLoweringInfo info, String context) {
        assertFalse(info.wasCompiled, context + ": the lane compiled the slot in the default scope: "
                + describe(info));
        assertTrue(info.isNativeHandled, context + ": the slot is not recorded as run natively by the lane: "
                + describe(info));
        assertTrue(info.reason.contains(SCOPE_FLOOR), context + ": the slot stays native for a reason other than "
                + "the default-scope floor: " + describe(info));
    }

    private static String describe(DspDebugger.OpLoweringInfo info) {
        return "slot " + info.slotIndex + " " + info.opName + " lane=" + info.lane + " wasCompiled="
                + info.wasCompiled + " nativeHandled=" + info.isNativeHandled + " reason='" + info.reason + "'";
    }

    /**
     * Builds the row's graph over {@code rows} activation rows, runs it through warmup, freeze and replay with
     * every output held to the native op bit for bit, and returns the plan's audit entry of the row's slot.
     */
    private static DspDebugger.OpLoweringInfo lowering(String row, DataType dtype, long[] iArgs, long rows)
            throws Exception {
        try (SameDiff sd = graph(row, dtype, iArgs, rows)) {
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                INDArray a = exactValues(dtype, 4 * iteration, rows, K);
                INDArray b = exactValues(dtype, 4 * iteration + 1, rows, K);
                INDArray weights = exactValues(dtype, 4 * iteration + 2, K, N);
                INDArray bias = exactValues(dtype, 4 * iteration + 3, N);
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("a", a);
                feeds.put("b", b);
                feeds.put("w", weights);
                if (row.equals(XW_PLUS_B)) feeds.put("bias", bias);

                INDArray actual = sd.output(feeds, "out").get("out");

                String context = row + " " + dtype + " iteration " + iteration;
                assertNotNull(actual, context + ": no output");
                assertSameBits(expected(row, dtype, iArgs, a.mul(b), weights, bias, rows), actual, context);
            }
            List<DspDebugger.OpLoweringInfo> lowerings = DspDebugger.attach(sd).findOpLowering(row);
            assertEquals(1, lowerings.size(), row + " " + dtype + ": the plan must hold exactly one '" + row
                    + "' slot, found " + lowerings.size());
            return lowerings.get(0);
        }
    }

    /**
     * A multiply feeding the row under test. xw_plus_b and batched_gemm carry the given integer arguments
     * exactly; the matmul row is the serial-FMA matmul.
     */
    private static SameDiff graph(String row, DataType dtype, long[] iArgs, long rows) {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", dtype, rows, K);
        SDVariable b = sd.placeHolder("b", dtype, rows, K);
        SDVariable weights = sd.placeHolder("w", dtype, K, N);
        SDVariable product = a.mul(b);
        SDVariable out;
        if (row.equals(XW_PLUS_B)) {
            SDVariable bias = sd.placeHolder("bias", dtype, N);
            out = rowOp(sd, row, new SDVariable[] {product, weights, bias}, dtype, iArgs);
        } else if (row.equals(BATCHED_GEMM)) {
            SDVariable alpha = sd.constant(Nd4j.scalar(dtype, 1.0));
            SDVariable beta = sd.constant(Nd4j.scalar(dtype, 0.0));
            out = rowOp(sd, row, new SDVariable[] {alpha, beta, product, weights}, dtype, iArgs);
        } else {
            out = new Mmul(sd, product, weights, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA)
                    .outputVariable();
        }
        out.rename("out");
        sd.setOutputs("out");
        sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
        return sd;
    }

    /** A generic op of {@code row} over {@code inputs} that carries exactly the given integer arguments. */
    private static SDVariable rowOp(SameDiff sd, String row, SDVariable[] inputs, DataType outputType, long[] iArgs) {
        DynamicCustomOp op = new DynamicCustomOp(row, sd, inputs, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(outputType);
            }

            // batched_gemm declares a variable output count (one per A/B pair, as BatchMmul derives from its
            // inputs), so its descriptor cannot supply it; every row here produces exactly one output.
            @Override
            public int getNumOutputs() {
                return 1;
            }
        };
        op.addIArgument(iArgs);
        return op.outputVariable();
    }

    /** The native op (helpers off) over the row's inputs: the oracle every output is held to. */
    private static INDArray expected(String row, DataType dtype, long[] iArgs, INDArray product, INDArray weights,
                                     INDArray bias, long rows) throws Exception {
        long[] outShape = {rows, N};
        if (row.equals(XW_PLUS_B))
            return nativeResult(row, new INDArray[] {product, weights, bias}, iArgs, new double[0], dtype, outShape);
        if (row.equals(BATCHED_GEMM))
            return nativeResult(row, new INDArray[] {Nd4j.scalar(dtype, 1.0), Nd4j.scalar(dtype, 0.0), product,
                    weights}, iArgs, new double[0], dtype, outShape);
        return nativeResult(MATMUL, new INDArray[] {product, weights}, SERIAL_FMA, new double[] {1.0, 0.0}, dtype,
                outShape);
    }

    private static INDArray nativeResult(String row, INDArray[] inputs, long[] iArgs, double[] tArgs, DataType dtype,
                                         long[] outShape) throws Exception {
        INDArray result = Nd4j.create(dtype, outShape);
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
}
