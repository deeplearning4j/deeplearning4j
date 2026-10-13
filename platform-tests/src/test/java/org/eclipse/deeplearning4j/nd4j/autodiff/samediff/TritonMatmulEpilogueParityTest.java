/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Triton lowers matmul through a per-element K-loop that projects each output coordinate through every operand's
 * own strides (transposes, transZ, batch axes, F-order operands) and scales by alpha. Section fusion absorbs the
 * elementwise ops that follow a matmul or a normalization into the producer's section, where they run in the
 * producer output's row-major lanes and must broadcast their other operands into those lanes.
 *
 * <p>Native execution is the reference. Every compiled output must keep native's raw bits through warmup,
 * freeze and replay, and every segment must really compile with Triton. Small integer matmul operands keep each
 * product and partial sum exact, so native results are also checked against a plain-Java reference.</p>
 */
@Tag("dsp")
class TritonMatmulEpilogueParityTest {
    private static final int TRITON_STEPS = 20;
    private static final int M = 3;
    private static final int K = 5;
    private static final int N = 4;
    private static final int BATCH = 2;

    enum Epilogue {
        /** relu(mm + bias[last axis]): exact, checked against the Java reference too. */
        BIAS_RELU,
        /** sigmoid(mm * 0.5) with a rank-0 constant scale. */
        SCALE_SIGMOID
    }

    /** Which operands carry a leading batch axis of {@link #BATCH}. */
    enum Batch {
        NONE(false, false), A_ONLY(true, false), BOTH(true, true), B_ONLY(false, true);

        final boolean a;
        final boolean b;

        Batch(boolean a, boolean b) {
            this.a = a;
            this.b = b;
        }
    }

    static Stream<Arguments> matmulCases() {
        List<MatmulCase> cases = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (int t = 0; t < 4; t++) {
                for (Epilogue epilogue : Epilogue.values()) {
                    cases.add(new MatmulCase(type, (t & 1) != 0, (t & 2) != 0, false, 1.0, 'c', 'c',
                            Batch.NONE, epilogue));
                }
            }
        }
        for (Epilogue epilogue : Epilogue.values()) {
            cases.add(new MatmulCase(DataType.FLOAT, false, false, true, 1.0, 'c', 'c', Batch.NONE, epilogue));
            cases.add(new MatmulCase(DataType.FLOAT, true, false, true, 1.0, 'c', 'c', Batch.NONE, epilogue));
        }
        cases.add(new MatmulCase(DataType.FLOAT, false, false, false, 2.0, 'c', 'c', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.FLOAT, true, true, false, -1.5, 'c', 'c', Batch.NONE, Epilogue.SCALE_SIGMOID));
        cases.add(new MatmulCase(DataType.DOUBLE, true, false, false, 2.0, 'c', 'c', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.FLOAT, false, false, false, 1.0, 'f', 'c', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.FLOAT, true, false, false, 1.0, 'f', 'f', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.DOUBLE, false, true, false, 1.0, 'c', 'f', Batch.NONE, Epilogue.SCALE_SIGMOID));
        for (Batch batch : new Batch[]{Batch.A_ONLY, Batch.BOTH, Batch.B_ONLY}) {
            cases.add(new MatmulCase(DataType.FLOAT, false, false, false, 1.0, 'c', 'c', batch, Epilogue.BIAS_RELU));
        }
        cases.add(new MatmulCase(DataType.FLOAT, true, true, false, 1.0, 'c', 'c', Batch.BOTH, Epilogue.SCALE_SIGMOID));
        return cases.stream().map(c -> Arguments.of(Named.of(c.toString(), c)));
    }

    static Stream<Arguments> normCases() {
        List<NormCase> cases = new ArrayList<>();
        cases.add(new NormCase(new long[]{4, 8}, true, false));
        cases.add(new NormCase(new long[]{4, 12}, false, true));
        cases.add(new NormCase(new long[]{BATCH, 4, 12}, true, true));
        cases.add(new NormCase(new long[]{BATCH, 3, 16}, true, false));
        return cases.stream().map(c -> Arguments.of(Named.of(c.toString(), c)));
    }

    @ParameterizedTest
    @MethodSource("matmulCases")
    void matmulEpilogueKeepsNativeRawBits(MatmulCase c) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Map<String, INDArray> placeholders = c.placeholders();
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        boolean sectionFusionBefore = environment.tritonSectionFusion();
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = c.graph()) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }
            assertArrayEquals(c.outputShape(), reference.shape(), c + ": native output shape");
            if (c.epilogue == Epilogue.BIAS_RELU) {
                double[] expected = c.expectedBiasRelu();
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(expected[i], reference.getDouble(i), 0.0, c + ": native element " + i);
                }
            }

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL,ELEMENTWISE");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = c.graph()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, c + " TRITON step " + step);
                }
                String context = c + " TRITON matmul";
                DspPlanAssertions.assertOpCompiled(tritonGraph, "matmul", context);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, "Triton GPU", context);
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + TRITON_STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            environment.setTritonSectionFusion(sectionFusionBefore);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    @ParameterizedTest
    @MethodSource("normCases")
    void rmsNormEpilogueKeepsNativeRawBits(NormCase c) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Map<String, INDArray> placeholders = c.placeholders();
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        boolean sectionFusionBefore = environment.tritonSectionFusion();
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = c.graph()) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }
            assertArrayEquals(c.shape, reference.shape(), c + ": native output shape");

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("NORMALIZATION,REDUCTION,ELEMENTWISE");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = c.graph()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, c + " TRITON step " + step);
                }
                String context = c + " TRITON rms_norm";
                DspPlanAssertions.assertOpCompiled(tritonGraph, "rms_norm", context);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, "Triton GPU", context);
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + TRITON_STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            environment.setTritonSectionFusion(sectionFusionBefore);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    /** Every mismatching element, so the pattern (lane, row, column) shows which projection is wrong. */
    private static void assertRawBitsEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": output type");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": output shape");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (int i = 0; i < expected.length(); i++) {
            long expectedBits = Double.doubleToRawLongBits(expected.getDouble(i));
            long actualBits = Double.doubleToRawLongBits(actual.getDouble(i));
            if (expectedBits != actualBits) {
                if (count < 12) {
                    mismatches.append(" [").append(i).append("] native=").append(expected.getDouble(i))
                            .append(" triton=").append(actual.getDouble(i));
                }
                count++;
            }
        }
        assertEquals(0, count, context + ": " + count + "/" + expected.length() + " elements differ:" + mismatches);
    }

    /** Small integers in [-2, 2]: every product and K-term partial sum is exact in FLOAT. */
    private static double[] integers(int length, int seed) {
        double[] values = new double[length];
        for (int i = 0; i < length; i++) {
            values[i] = ((i * 7 + seed * 3 + (i / 3) * seed) % 5) - 2;
        }
        return values;
    }

    private static INDArray array(DataType type, double[] values, long[] shape, char order) {
        INDArray c = Nd4j.createFromArray(values).castTo(type).reshape('c', shape);
        if (order == 'c') return c;
        INDArray f = c.dup('f');
        c.close();
        return f;
    }

    static final class MatmulCase {
        final DataType type;
        final boolean tx;
        final boolean ty;
        final boolean tz;
        final double alpha;
        final char aOrder;
        final char bOrder;
        final Batch batch;
        final Epilogue epilogue;

        MatmulCase(DataType type, boolean tx, boolean ty, boolean tz, double alpha, char aOrder, char bOrder,
                   Batch batch, Epilogue epilogue) {
            if (tz && alpha != 1.0) throw new IllegalArgumentException("transZ cases use the default alpha");
            this.type = type;
            this.tx = tx;
            this.ty = ty;
            this.tz = tz;
            this.alpha = alpha;
            this.aOrder = aOrder;
            this.bOrder = bOrder;
            this.batch = batch;
            this.epilogue = epilogue;
        }

        long[] aShape() {
            long[] matrix = tx ? new long[]{K, M} : new long[]{M, K};
            return batch.a ? new long[]{BATCH, matrix[0], matrix[1]} : matrix;
        }

        long[] bShape() {
            long[] matrix = ty ? new long[]{N, K} : new long[]{K, N};
            return batch.b ? new long[]{BATCH, matrix[0], matrix[1]} : matrix;
        }

        long[] outputShape() {
            long[] matrix = tz ? new long[]{N, M} : new long[]{M, N};
            return batch.a || batch.b ? new long[]{BATCH, matrix[0], matrix[1]} : matrix;
        }

        int lastAxis() {
            return tz ? M : N;
        }

        double[] aValues() {
            return integers((batch.a ? BATCH : 1) * M * K, 1);
        }

        double[] bValues() {
            return integers((batch.b ? BATCH : 1) * K * N, 4);
        }

        double[] biasValues() {
            double[] bias = new double[lastAxis()];
            for (int j = 0; j < bias.length; j++) bias[j] = (j % 3) - 1;
            return bias;
        }

        Map<String, INDArray> placeholders() {
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("a", array(type, aValues(), aShape(), aOrder));
            placeholders.put("b", array(type, bValues(), bShape(), bOrder));
            if (epilogue == Epilogue.BIAS_RELU) {
                placeholders.put("bias", array(type, biasValues(), new long[]{lastAxis()}, 'c'));
            }
            return placeholders;
        }

        SameDiff graph() {
            SameDiff sd = SameDiff.create();
            SDVariable a = sd.placeHolder("a", type, aShape());
            SDVariable b = sd.placeHolder("b", type, bShape());
            SDVariable mm = alpha != 1.0
                    ? new Mmul(sd, a, b, alpha, 0.0, tx, ty).outputVariable()
                    : sd.mmul("mm", a, b, tx, ty, tz);
            if (epilogue == Epilogue.BIAS_RELU) {
                SDVariable bias = sd.placeHolder("bias", type, lastAxis());
                sd.nn.relu("out", mm.add("biased", bias), 0.0);
            } else {
                SDVariable scale = sd.constant("scale", Nd4j.scalar(type, 0.5));
                sd.nn.sigmoid("out", mm.mul("scaled", scale));
            }
            return sd;
        }

        /** relu(alpha * op(A) op(B) (transposed when transZ) + bias), C-order over {@link #outputShape()}. */
        double[] expectedBiasRelu() {
            double[] a = aValues();
            double[] b = bValues();
            double[] bias = biasValues();
            int batches = batch.a || batch.b ? BATCH : 1;
            double[] out = new double[batches * M * N];
            for (int p = 0; p < batches; p++) {
                int aBase = batch.a ? p * M * K : 0;
                int bBase = batch.b ? p * K * N : 0;
                for (int i = 0; i < M; i++) {
                    for (int j = 0; j < N; j++) {
                        double sum = 0;
                        for (int k = 0; k < K; k++) {
                            double av = a[aBase + (tx ? k * M + i : i * K + k)];
                            double bv = b[bBase + (ty ? j * K + k : k * N + j)];
                            sum += av * bv;
                        }
                        int index = tz ? p * M * N + j * M + i : p * M * N + i * N + j;
                        double value = alpha * sum + bias[tz ? i : j];
                        out[index] = Math.max(value, 0.0);
                    }
                }
            }
            return out;
        }

        @Override
        public String toString() {
            return type + (tx ? " tX" : "") + (ty ? " tY" : "") + (tz ? " tZ" : "")
                    + (alpha != 1.0 ? " alpha=" + alpha : "")
                    + (aOrder == 'f' ? " A:f" : "") + (bOrder == 'f' ? " B:f" : "")
                    + (batch != Batch.NONE ? " batch=" + batch : "") + " " + epilogue;
        }
    }

    static final class NormCase {
        final long[] shape;
        final boolean bias;
        final boolean relu;

        NormCase(long[] shape, boolean bias, boolean relu) {
            this.shape = shape;
            this.bias = bias;
            this.relu = relu;
        }

        int width() {
            return (int) shape[shape.length - 1];
        }

        Map<String, INDArray> placeholders() {
            int length = 1;
            for (long d : shape) length *= (int) d;
            double[] input = new double[length];
            int state = 0x2545f491;
            for (int i = 0; i < length; i++) {
                state = state * 1664525 + 1013904223;
                float mantissa = 0.5f + ((state >>> 8) & 2047) / 2048.0f;
                float value = Math.scalb(mantissa, ((state >>> 21) & 7) - 4);
                input[i] = (state & 1) == 0 ? value : -value;
            }
            double[] gamma = new double[width()];
            double[] beta = new double[width()];
            for (int i = 0; i < gamma.length; i++) {
                gamma[i] = 0.5 + ((i * 7) & 15) / 16.0;
                beta[i] = ((i % 5) - 2) * 0.25;
            }
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("input", array(DataType.FLOAT, input, shape, 'c'));
            placeholders.put("gamma", array(DataType.FLOAT, gamma, new long[]{width()}, 'c'));
            if (bias) placeholders.put("bias", array(DataType.FLOAT, beta, new long[]{width()}, 'c'));
            return placeholders;
        }

        SameDiff graph() {
            SameDiff sd = SameDiff.create();
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, shape);
            SDVariable gamma = sd.placeHolder("gamma", DataType.FLOAT, width());
            SDVariable value = sd.nn.rmsNorm("rms_norm", input, gamma, 1e-6);
            if (bias) {
                value = value.add(relu ? "biased" : "out", sd.placeHolder("bias", DataType.FLOAT, width()));
            }
            if (relu) sd.nn.relu("out", value, 0.0);
            return sd;
        }

        @Override
        public String toString() {
            return "rms_norm" + Arrays.toString(shape) + (bias ? " +bias" : "") + (relu ? " relu" : "");
        }
    }
}
