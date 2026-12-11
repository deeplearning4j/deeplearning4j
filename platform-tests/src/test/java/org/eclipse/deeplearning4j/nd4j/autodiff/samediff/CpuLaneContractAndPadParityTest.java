/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The CPU-MLIR lane's contraction and padding, held to native (ADR-0184: parity is bit-exact including fold order;
 * a tolerance only where the target cannot keep a contraction unfused, ADR-0141's {@link MatmulContractionBound}).
 *
 * <p>The CPU tables EXPAND TensorOp::CONTRACT (CpuKernelExprMetadata.h): the shared streamed contraction template
 * ({@code KernelTemplates.h}'s {@code admitStreamedContract} / {@code emitStreamedContract}) folds every K position from
 * the lane's own CHUNK / LOOP / FILL / WIDEN tokens and its scalar MUL / ADD / FMA statements, in native's ascending
 * order, so
 * <ul>
 *   <li>a {@code SERIAL_FMA} matmul (Mmul iArg 3: native's ascending per-step fma recurrence is the contract) matches
 *       native bit for bit on random data;</li>
 *   <li>a {@code LEGACY} matmul or einsum over integer-valued operands is bit-exact whatever association native's GEMM
 *       uses, every partial sum being exactly representable;</li>
 *   <li>a {@code LEGACY} matmul or einsum over random data is within the shared forward-error bound.</li>
 * </ul>
 * K = 37 is odd and larger than the central contract tile cap (32), so the K loop runs several rounds; M and N are not
 * powers of two. Both an untransposed and a transposed-B operand layout run.
 *
 * <p>The last group runs {@code sum} over last-axis extents that are not powers of two. The lane expands REDUCE there
 * and asks for the padding statement ({@code kexprPad}: the operand's positions past its width take the monoid
 * identity, so 6 elements fold as 8); integer-valued data keeps the comparison exact under every association, so a
 * wrong padding constant or a dropped position is the only way to differ.
 *
 * <p>Every case pins the matmul / einsum / sum slot to the lane after the plan's first, compiling call, repeats until
 * the lane's own compiled artifact executed ({@link LaneUnderTest#executeInLane}), and asserts the op was emitted in
 * the lane ({@link LaneUnderTest#assertEmittedInLane}). The census side (PAD EMIT on cpu_mlir and hexagon, CONTRACT
 * COMPOSED) is {@link KernelSpecLaneTableCoherenceTest}.
 */
@Tag("dsp")
class CpuLaneContractAndPadParityTest {

    private static final LaneUnderTest LANE = LaneUnderTest.CPU_MLIR;
    private static final int M = 5;
    private static final int K = 37;
    private static final int N = 7;
    /** Calls after the lane's first proven in-lane call; each must match native too. */
    private static final int POST_FREEZE_CALLS = 3;

    enum Values { RANDOM, INTEGER }

    // ------------------------------------------------------------------------------------------
    // matmul
    // ------------------------------------------------------------------------------------------

    static Stream<Arguments> matmulCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean transposeB : new boolean[]{false, true}) {
                cases.add(Arguments.of(dtype, Mmul.Arithmetic.SERIAL_FMA, Values.RANDOM, transposeB));
                cases.add(Arguments.of(dtype, Mmul.Arithmetic.LEGACY, Values.INTEGER, transposeB));
                cases.add(Arguments.of(dtype, Mmul.Arithmetic.LEGACY, Values.RANDOM, transposeB));
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0} {1} {2} transposeB={3}")
    @MethodSource("matmulCases")
    void matmulContractionMatchesNativeOnTheCpuLane(DataType dtype, Mmul.Arithmetic arithmetic, Values values,
                                                    boolean transposeB) {
        LANE.requireRunnable();
        String ctx = LANE + ":matmul:" + dtype + ":" + arithmetic + ":" + values + ":transposeB=" + transposeB;

        long[] xShape = {M, K};
        long[] yShape = transposeB ? new long[]{N, K} : new long[]{K, N};
        long[] outShape = {M, N};

        Nd4j.getRandom().setSeed(2026111800L + (ctx.hashCode() & 0x7fffffffL));
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", operand(values, dtype, xShape));
        inputs.put("y", operand(values, dtype, yShape));
        boolean bitExact = arithmetic == Mmul.Arithmetic.SERIAL_FMA || values == Values.INTEGER;
        INDArray bound = bitExact ? null
                : MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), false, transposeB, false, 1.0,
                        MatmulContractionBound.unitRoundoff(dtype));

        enableDiagnostics();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = LANE.applyEnvironment();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected;
            try (SameDiff reference = matmulGraph(dtype, arithmetic, transposeB, xShape, yShape)) {
                expected = reference.output(inputs, "out").get("out").dup();
            }
            assertArrayEquals(outShape, expected.shape(), ctx + ": native output shape");

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = matmulGraph(dtype, arithmetic, transposeB, xShape, yShape)) {
                sd.setGraphExecutionMode(LANE.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                INDArray actual = LANE.executeInLane(sd, () -> sd.output(inputs, "out").get("out").dup(), ctx);
                assertMatchesNative(ctx + " lane call", expected, actual, bitExact, bound);
                for (int call = 0; call < POST_FREEZE_CALLS; call++) {
                    actual = sd.output(inputs, "out").get("out").dup();
                    assertMatchesNative(ctx + " post-freeze call " + call, expected, actual, bitExact, bound);
                }
                DspHandle handle = sd.dsp();
                LANE.assertEmittedInLane(handle, sd.getVariableOutputOp("out").opName(),
                        DspDiagnostics.getJsonReport(), ctx);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ------------------------------------------------------------------------------------------
    // einsum
    // ------------------------------------------------------------------------------------------

    static Stream<Arguments> einsumCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (Values values : Values.values()) {
                cases.add(Arguments.of(dtype, values));
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("einsumCases")
    void einsumContractionMatchesNativeOnTheCpuLane(DataType dtype, Values values) {
        LANE.requireRunnable();
        String ctx = LANE + ":einsum:ij,jk->ik:" + dtype + ":" + values;

        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};

        Nd4j.getRandom().setSeed(2026111801L + (ctx.hashCode() & 0x7fffffffL));
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", operand(values, dtype, xShape));
        inputs.put("y", operand(values, dtype, yShape));
        boolean bitExact = values == Values.INTEGER;
        INDArray bound = bitExact ? null
                : MatmulContractionBound.bound(inputs.get("x"), inputs.get("y"), false, false, false, 1.0,
                        MatmulContractionBound.unitRoundoff(dtype));
        INDArray expected = Nd4j.linalg().einsum(new INDArray[]{inputs.get("x"), inputs.get("y")}, "ij,jk->ik");
        assertArrayEquals(outShape, expected.shape(), ctx + ": native output shape");

        enableDiagnostics();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = LANE.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", dtype, xShape);
            SDVariable y = sd.placeHolder("y", dtype, yShape);
            sd.linalg().einsum("out", new SDVariable[]{x, y}, "ij,jk->ik");
            sd.setOutputs("out");
            sd.setGraphExecutionMode(LANE.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray actual = LANE.executeInLane(sd, () -> sd.output(inputs, "out").get("out").dup(), ctx);
            assertMatchesNative(ctx + " lane call", expected, actual, bitExact, bound);
            for (int call = 0; call < POST_FREEZE_CALLS; call++) {
                actual = sd.output(inputs, "out").get("out").dup();
                assertMatchesNative(ctx + " post-freeze call " + call, expected, actual, bitExact, bound);
            }
            DspHandle handle = sd.dsp();
            LANE.assertEmittedInLane(handle, sd.getVariableOutputOp("out").opName(), DspDiagnostics.getJsonReport(), ctx);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ------------------------------------------------------------------------------------------
    // PAD: a sum over a last-axis extent that is not a power of two
    // ------------------------------------------------------------------------------------------

    static Stream<Arguments> paddedExtentCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        // 8 and 32 are powers of two (no padding), the others pad up to the next power of two.
        for (int extent : new int[]{5, 6, 7, 8, 13, 32, 37}) {
            for (boolean rank1 : new boolean[]{true, false}) {
                cases.add(Arguments.of(extent, rank1));
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "extent={0} rank1={1}")
    @MethodSource("paddedExtentCases")
    void sumOverALastAxisExtentRunsOnTheCpuLane(int extent, boolean rank1) {
        LANE.requireRunnable();
        String ctx = LANE + ":sum:extent=" + extent + ":" + (rank1 ? "rank1" : "rank2");

        int rows = rank1 ? 1 : 3;
        long[] shape = rank1 ? new long[]{extent} : new long[]{rows, extent};
        int axis = rank1 ? 0 : 1;
        // Small integers: every partial sum is exact in FLOAT under any association, so the lane's fold order and its
        // padding are the only things that can change the result.
        float[] data = new float[rows * extent];
        float[] expected = new float[rows];
        for (int r = 0; r < rows; r++) {
            int sum = 0;
            for (int c = 0; c < extent; c++) {
                int value = ((r * 31 + c * 17) % 23) - 11;
                data[r * extent + c] = value;
                sum += value;
            }
            expected[r] = sum;
        }

        enableDiagnostics();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = LANE.applyEnvironment();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create();
             INDArray input = Nd4j.createFromArray(data).reshape(shape)) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            x.sum("out", false, axis);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(LANE.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", input);
            INDArray actual = LANE.executeInLane(sd, () -> sd.output(inputs, "out").get("out").dup(), ctx);
            assertArrayEquals(expected, actual.dup('c').data().asFloat(), ctx + ": lane call");
            for (int call = 0; call < POST_FREEZE_CALLS; call++) {
                actual = sd.output(inputs, "out").get("out").dup();
                assertArrayEquals(expected, actual.dup('c').data().asFloat(), ctx + ": post-freeze call " + call);
            }
            DspHandle handle = sd.dsp();
            LANE.assertEmittedInLane(handle, sd.getVariableOutputOp("out").opName(), DspDiagnostics.getJsonReport(), ctx);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnvironment.run();
        }
    }

    // ------------------------------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------------------------------

    private static void enableDiagnostics() {
        DspDiagnostics.enableCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();
    }

    private static INDArray operand(Values values, DataType dtype, long[] shape) {
        if (values == Values.INTEGER) {
            // Integers in [-4, 4]: with K = 37 every product and partial sum stays far below 2^24, so any
            // summation order is exact in FLOAT and DOUBLE alike.
            return Transforms.floor(Nd4j.rand(DataType.FLOAT, shape).muli(9.0), false).castTo(dtype).subi(4);
        }
        return Nd4j.rand(dtype, shape).subi(0.5);
    }

    private static SameDiff matmulGraph(DataType dtype, Mmul.Arithmetic arithmetic, boolean transposeB, long[] xShape,
                                        long[] yShape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, xShape);
        SDVariable y = sd.placeHolder("y", dtype, yShape);
        MMulTranspose transpose = MMulTranspose.builder().transposeA(false).transposeB(transposeB)
                .transposeResult(false).build();
        new Mmul(sd, x, y, transpose, arithmetic).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    private static void assertMatchesNative(String context, INDArray expected, INDArray actual, boolean bitExact,
                                            INDArray bound) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (bitExact) {
            assertBitExact(context, expected, actual);
        } else {
            MatmulContractionBound.assertWithin(context, expected, actual, bound);
        }
    }

    private static void assertBitExact(String context, INDArray expected, INDArray actual) {
        double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        assertEquals(e.length, a.length, context + ": length");
        for (int i = 0; i < e.length; i++) {
            assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                    context + ": element " + i + " expected=" + e[i] + " actual=" + a[i] + " (bit-exact mismatch)");
        }
    }
}
