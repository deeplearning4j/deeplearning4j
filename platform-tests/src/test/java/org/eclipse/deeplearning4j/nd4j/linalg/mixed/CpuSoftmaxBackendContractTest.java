/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.SoftmaxBp;
import org.nd4j.linalg.api.ops.impl.transforms.gradient.LogSoftMaxDerivative;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** The existing ND4J bounded-exp contract must not change with layout or helper selection. */
@Isolated("Changes helper and timing switches")
class CpuSoftmaxBackendContractTest {
    private static final int N = 32;

    static Stream<Arguments> cases() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)
                .flatMap(dtype -> Stream.of(false, true).flatMap(log ->
                        Stream.of("finite", "nanFirst", "nanLast", "positiveInf", "manyPositiveInf",
                                        "negativeInf", "allNegativeInf", "allNan")
                                .map(kind -> Arguments.of(dtype, log, kind))));
    }

    private static float[] values(String kind) {
        float[] x = new float[N];
        for (int i = 0; i < N; i++) x[i] = (i % 7) - 3;
        switch (kind) {
            case "nanFirst": x[0] = Float.NaN; break;
            case "nanLast": x[N - 1] = Float.NaN; break;
            case "positiveInf": x[3] = Float.POSITIVE_INFINITY; break;
            case "manyPositiveInf": for (int i = 0; i < 4; i++) x[i] = Float.POSITIVE_INFINITY; break;
            case "negativeInf": x[3] = Float.NEGATIVE_INFINITY; break;
            case "allNegativeInf": Arrays.fill(x, Float.NEGATIVE_INFINITY); break;
            case "allNan": Arrays.fill(x, Float.NaN); break;
            default: break;
        }
        return x;
    }

    private static double computeRound(double value, DataType storageType) {
        return storageType == DataType.DOUBLE ? value : (double) (float) value;
    }

    /**
     * Independent row arithmetic matching RowSoftmaxTemplates.h / OnlineSoftmaxTemplates.h
     * (softmaxWeightRule): DOUBLE accumulates in double, all other probed storage in float.
     */
    private static double[] reference(float[] x, boolean log, DataType dtype) {
        double max = Double.NEGATIVE_INFINITY;
        for (double v : x) {
            double candidate = (!log && Double.isNaN(v)) ? Double.NEGATIVE_INFINITY : v;
            max = max > candidate ? max : candidate;
        }
        if (log && max == Double.NEGATIVE_INFINITY) max = 0.0;
        double sum = 0.0;
        double[] weights = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            double v = x[i];
            double shift = computeRound(v - max, dtype);
            boolean vanishes = (v == Double.NEGATIVE_INFINITY) || (shift < -88.0);
            double w;
            if (vanishes) w = 0.0;
            else if (v == max) w = 1.0;
            else w = computeRound(Math.exp(shift), dtype);
            weights[i] = w;
            sum = computeRound(sum + w, dtype);
        }
        double floor = (double) 1e-6f;
        if (sum < floor) sum = floor; // NaN < floor is false, so NaN stays NaN
        double[] result = new double[x.length];
        if (log) {
            double logSum = computeRound(Math.log(sum), dtype);
            for (int i = 0; i < x.length; i++) {
                double v = x[i];
                result[i] = (v == max)
                        ? computeRound(0.0 - logSum, dtype)
                        : computeRound(computeRound(v - max, dtype) - logSum, dtype);
            }
        } else {
            for (int i = 0; i < x.length; i++) result[i] = computeRound(weights[i] / sum, dtype);
        }
        return result;
    }

    private static void exec(INDArray x, INDArray z, int axis, boolean log) {
        if (log) {
            LogSoftMax op = new LogSoftMax(x, z);
            op.addIArgument(axis);
            Nd4j.exec(op);
        } else Nd4j.exec(new SoftMax(x, z, axis));
    }

    private static void check(float[] expected, INDArray z, String context) {
        double[] values = new double[expected.length];
        for (int i = 0; i < expected.length; i++) values[i] = expected[i];
        check(values, z, context);
    }

    private static void check(double[] expected, INDArray z, String context) {
        try (INDArray rounded = Nd4j.createFromArray(expected).castTo(z.dataType());
             INDArray dense = z.dup('c')) {
            double[] storageExpected = rounded.toDoubleVector();
            double[] actual = dense.toDoubleVector();
            for (int i = 0; i < actual.length; i++) {
                double e = storageExpected[i % storageExpected.length];
                double a = actual[i];
                if (Double.isNaN(e)) assertTrue(Double.isNaN(a), context + " expected NaN at " + i + ", got " + a);
                else if (Double.isInfinite(e) || e == 0) assertEquals(e, a, context + " exceptional value at " + i);
                else assertEquals(e, a, 2e-5 * Math.abs(e) + 1e-7, context + " at " + i);
            }
        }
    }

    private static INDArray matrix(float[] row, DataType dtype, char order) {
        INDArray x = Nd4j.create(dtype, new long[]{4, N}, order);
        try (INDArray values = Nd4j.createFromArray(row).castTo(dtype)) {
            for (int r = 0; r < 4; r++) x.putRow(r, values);
        }
        return x;
    }

    @ParameterizedTest(name = "native dtype={0} log={1} input={2}")
    @MethodSource("cases")
    void nativeRowsAndViewsKeepVectorContract(DataType dtype, boolean log, String kind) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Environment env = Nd4j.getEnvironment();
        boolean old = env.helpersAllowed();
        env.allowHelpers(false);
        float[] row = values(kind);
        double[] expected = reference(row, log, dtype);
        try {
            for (char order : new char[]{'c', 'f'}) {
                try (INDArray x = matrix(row, dtype, order); INDArray z = Nd4j.create(dtype, new long[]{4, N}, order)) {
                    exec(x, z, -1, log);
                    check(expected, z, "native " + kind + " order=" + order);
                    exec(x, x, -1, log);
                    check(expected, x, "native inplace " + dtype + " " + kind + " order=" + order);
                }
            }
            try (INDArray parent = Nd4j.valueArrayOf(new long[]{4, 2 * N + 2}, 17, dtype);
                 INDArray out = Nd4j.valueArrayOf(new long[]{4, 2 * N + 2}, 19, dtype)) {
                INDArray x = parent.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 2 * N + 1));
                INDArray z = out.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 2 * N + 1));
                try (INDArray values = matrix(row, dtype, 'c')) { x.assign(values); }
                exec(x, z, 1, log);
                check(expected, z, "native " + kind + " stepped");
                for (int r = 0; r < 4; r++) for (int c = 0; c < 2 * N + 2; c += 2)
                    assertEquals(19, out.getFloat(r, c), "write outside output view");
            }
        } finally { env.allowHelpers(old); }
    }

    /**
     * Op timing columns: 0 OpName, 2 Calls, 8 HelperPct, LAST HelperEngines ('|'-joined engine names). A non-null
     * {@code engine} (a {@link HelperEngineTiming} constant) requires a helper on THAT engine to have run -- the CPU
     * helper order admits both oneDNN and MLIR, and an engine-blind HelperPct credited either one; a null
     * {@code engine} requires that no helper of any engine ran (the generic row contract).
     */
    private static void assertHelperUse(NativeOps ops, String opName, String engine) throws Exception {
        ops.flushOpTiming();
        Path csv = Files.createTempFile("cpu-softmax-helper-", ".csv");
        try {
            assertNotEquals(0, ops.exportOpTimingCSV(csv.toString()));
            List<String> lines = Files.readAllLines(csv);
            String[] header = lines.get(0).split(",", -1);
            int enginesColumn = header.length - 1;
            assertEquals("HelperEngines", header[enginesColumn], "op-timing CSV has no HelperEngines column");
            assertTrue(lines.stream().skip(1).anyMatch(line -> {
                String[] cols = line.split(",", -1);
                if (cols.length <= enginesColumn || !cols[0].equals(opName) || Long.parseLong(cols[2]) <= 0)
                    return false;
                boolean helper = Double.parseDouble(cols[8]) > 0;
                return engine == null ? !helper
                        : helper && Arrays.asList(cols[enginesColumn].split("\\|")).contains(engine);
            }), engine != null ? "The " + engine + " platform helper must actually execute for " + opName
                    : opName + " must run its generic row contract, not a platform helper");
        } finally { Files.deleteIfExists(csv); }
    }

    @ParameterizedTest(name = "helpers-enabled dtype={0} log={1} input={2}")
    @MethodSource("cases")
    void oneDnnKeepsBoundedExpAndSpecialValueContract(DataType dtype, boolean log, String kind) throws Exception {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Environment env = Nd4j.getEnvironment();
        NativeOps ops = Nd4j.getNativeOps();
        boolean old = env.helpersAllowed();
        env.allowHelpers(true);
        ops.resetOpTiming();
        ops.setOpTimingEnabled(1, 0);
        float[] row = values(kind);
        try (INDArray x = matrix(row, dtype, 'c'); INDArray z = Nd4j.create(dtype, 4, N)) {
            exec(x, z, 1, log);
            // These small FLOAT rows are below MLIR's threshold; a helper hit is oneDNN.
            // Other storage types run too, whether this host's oneDNN ISA admits them or not.
            // onednnOps.cpp registers both Softmax and LogSoftmax on oneDNN (with row fixup
            // to boundedRow for non-finite or below-edge rows).
            if (dtype == DataType.FLOAT)
                assertHelperUse(ops, log ? "log_softmax" : "softmax", HelperEngineTiming.ONEDNN);
            check(reference(row, log, dtype), z, "helpers-enabled " + dtype + " " + kind);
            exec(x, x, 1, log);
            check(reference(row, log, dtype), x, "helpers-enabled inplace " + dtype + " " + kind);
        } finally {
            ops.setOpTimingEnabled(0, 0);
            ops.resetOpTiming();
            env.allowHelpers(old);
        }
    }

    @Test
    void mlirDoubleVectorUsesFullWidthValuesAndActuallyExecutes() throws Exception {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        String disabled = System.getenv("SD_KERNEL_DISABLE_ENGINES");
        assertFalse(disabled != null && disabled.toLowerCase().contains("mlir"), "MLIR must remain enabled");
        Environment env = Nd4j.getEnvironment();
        NativeOps ops = Nd4j.getNativeOps();
        boolean old = env.helpersAllowed();
        env.allowHelpers(true);
        double[] data = new double[4096];
        data[0] = 1.e40; // Finite DOUBLE must never be classified through a narrowing FLOAT cast.
        try (INDArray x = Nd4j.createFromArray(data); INDArray z = Nd4j.create(DataType.DOUBLE, data.length)) {
            for (boolean log : new boolean[]{false, true}) {
                ops.resetOpTiming();
                ops.setOpTimingEnabled(1, 0);
                exec(x, z, 0, log);
                // oneDNN cannot admit DOUBLE; helper use proves the live MLIR vector lowering.
                assertHelperUse(ops, log ? "log_softmax" : "softmax", HelperEngineTiming.MLIR);
                assertEquals(log ? 0.0 : 1.0, z.getDouble(0), 0.0);
                // Under softmaxWeightRule (OnlineSoftmaxTemplates.h), shift -1e40 < -88 yields exact 0.0.
                assertEquals(log ? -1.e40 : 0.0, z.getDouble(1), 0.0);
            }
        } finally {
            ops.setOpTimingEnabled(0, 0);
            ops.resetOpTiming();
            env.allowHelpers(old);
        }
    }

    static Stream<Arguments> backwardCases() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)
                .flatMap(dtype -> Stream.of(false, true).map(log -> Arguments.of(dtype, log)));
    }

    @ParameterizedTest(name = "backward dtype={0} log={1}")
    @MethodSource("backwardCases")
    void backwardPreservesInputsAndUsesProvidedForwardResult(DataType dtype, boolean log) throws Exception {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Environment env = Nd4j.getEnvironment();
        NativeOps ops = Nd4j.getNativeOps();
        boolean old = env.helpersAllowed();
        float[] gradient = new float[N];
        for (int i = 0; i < N; i++) gradient[i] = (i % 3) - 1;
        try (INDArray logits = Nd4j.zeros(dtype, 4, N);
             INDArray dy = matrix(gradient, dtype, 'c');
             INDArray forward = Nd4j.valueArrayOf(new long[]{4, N}, log ? -Math.log(N) : 1.0 / N, dtype);
             INDArray before = forward.dup('c');
             INDArray nativeOut = Nd4j.create(dtype, 4, N);
             INDArray helperOut = Nd4j.create(dtype, 4, N)) {
            for (boolean helpers : new boolean[]{false, true}) {
                env.allowHelpers(helpers);
                ops.resetOpTiming();
                ops.setOpTimingEnabled(1, 0);
                INDArray out = helpers ? helperOut : nativeOut;
                if (log) {
                    LogSoftMaxDerivative op = new LogSoftMaxDerivative(logits, dy, out, forward);
                    op.addIArgument(1);
                    Nd4j.exec(op);
                } else Nd4j.exec(new SoftmaxBp(logits, dy, out, forward, 1));
                assertEquals(before, forward, "Backward must not overwrite its provided forward result");
                // onednnOps.cpp registers SoftmaxBackward on oneDNN; log_softmax_bp runs native on small FLOAT rows.
                if (helpers && dtype == DataType.FLOAT)
                    assertHelperUse(ops, log ? "log_softmax_bp" : "softmax_bp",
                            log ? null : HelperEngineTiming.ONEDNN);
            }
            assertTrue(nativeOut.equalsWithEps(helperOut, dtype == DataType.BFLOAT16 ? 0.008 :
                    dtype == DataType.HALF ? 0.001 : 1e-6), "Backward helper/native parity " + dtype + " log=" + log);
            if (!log) {
                float[] expected = new float[N];
                float mean = 0;
                for (float value : gradient) mean += value / N;
                for (int i = 0; i < N; i++) expected[i] = (gradient[i] - mean) / N;
                check(expected, helperOut, "Softmax backward independent oracle " + dtype);
            }
        } finally {
            ops.setOpTimingEnabled(0, 0);
            ops.resetOpTiming();
            env.allowHelpers(old);
        }
    }

    /**
     * softmax_bp's upstream gradient only has to broadcast to the softmax output: a non-scalar loss is seeded with
     * a scalar one. Every broadcast form must equal the same values materialized densely, with and without helpers.
     */
    @ParameterizedTest(name = "broadcast dy dtype={0}")
    @MethodSource("broadcastCases")
    void broadcastUpstreamGradientMatchesDenseGradient(DataType dtype) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Environment env = Nd4j.getEnvironment();
        boolean old = env.helpersAllowed();
        try (INDArray logits = Nd4j.linspace(-2.0, 2.0, 4 * N, DataType.DOUBLE).reshape(4, N).castTo(dtype);
             INDArray forward = Nd4j.exec(new SoftMax(logits, 1))[0]) {
            INDArray[] upstream = {
                    Nd4j.scalar(DataType.DOUBLE, 0.75).castTo(dtype),
                    Nd4j.createFromArray(1.0, -2.0, 0.5, 3.0).reshape(4, 1).castTo(dtype),
                    Nd4j.linspace(-1.0, 1.0, N, DataType.DOUBLE).reshape(1, N).castTo(dtype)};
            for (INDArray dy : upstream) {
                INDArray dense = dy.broadcast(4, N).dup('c');
                for (boolean helpers : new boolean[]{false, true}) {
                    env.allowHelpers(helpers);
                    INDArray expected = Nd4j.create(dtype, 4, N);
                    INDArray actual = Nd4j.create(dtype, 4, N);
                    Nd4j.exec(new SoftmaxBp(logits, dense, expected, forward, 1));
                    Nd4j.exec(new SoftmaxBp(logits, dy, actual, forward, 1));
                    // Dense dy takes the row kernel, broadcast dy the composite: same math, different fold order.
                    assertTrue(expected.equalsWithEps(actual, dtype == DataType.DOUBLE ? 1e-12 : 1e-6),
                            "softmax_bp with dy " + Arrays.toString(dy.shape()) + " must match the dense dy, helpers="
                                    + helpers + " dtype=" + dtype);
                }
            }
        } finally {
            env.allowHelpers(old);
        }
    }

    static Stream<Arguments> broadcastCases() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE).map(Arguments::of);
    }

    @Test
    void mixedForwardStorageCannotBeMisreadByTheBackwardLibraryBinding() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Environment env = Nd4j.getEnvironment();
        boolean old = env.helpersAllowed();
        float[] gradient = values("finite");
        try {
            for (DataType forwardType : new DataType[]{DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
                for (boolean log : new boolean[]{false, true}) {
                    try (INDArray x = Nd4j.zeros(DataType.FLOAT, 4, N);
                         INDArray dy = matrix(gradient, DataType.FLOAT, 'c');
                         INDArray forward = Nd4j.valueArrayOf(new long[]{4, N}, log ? -Math.log(N) : 1.0 / N, forwardType);
                         INDArray before = forward.dup('c');
                         INDArray nativeOut = Nd4j.create(DataType.FLOAT, 4, N);
                         INDArray helpersOut = Nd4j.create(DataType.FLOAT, 4, N)) {
                        for (boolean helpers : new boolean[]{false, true}) {
                            env.allowHelpers(helpers);
                            INDArray out = helpers ? helpersOut : nativeOut;
                            if (log) {
                                LogSoftMaxDerivative op = new LogSoftMaxDerivative(x, dy, out, forward);
                                op.addIArgument(1);
                                Nd4j.exec(op);
                            } else Nd4j.exec(new SoftmaxBp(x, dy, out, forward, 1));
                            assertEquals(before, forward, "Mixed storage must not be overwritten");
                        }
                        assertTrue(nativeOut.equalsWithEps(helpersOut, 1e-6),
                                "Backward must preserve native mixed-storage semantics " + forwardType + " log=" + log);
                    }
                }
            }
        } finally { env.allowHelpers(old); }
    }

    @Test
    void finiteTimingIsReportedWithoutWeakeningCorrectness() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Environment env = Nd4j.getEnvironment();
        boolean old = env.helpersAllowed();
        int timingRuns = Integer.getInteger("cpu.softmax.timingRuns", 9);
        assertTrue(timingRuns > 0 && timingRuns <= 10000, "Invalid timing sample count");
        try {
            for (int rows : new int[]{1, 64}) for (int cols : new int[]{32, 1024, 16384}) {
                try (INDArray x = Nd4j.rand(DataType.FLOAT, rows, cols); INDArray z = Nd4j.create(DataType.FLOAT, rows, cols)) {
                    for (boolean helpers : new boolean[]{false, true}) {
                        env.allowHelpers(helpers);
                        for (int warmup = 0; warmup < 3; warmup++) exec(x, z, 1, false);
                        long[] times = new long[timingRuns];
                        for (int i = 0; i < times.length; i++) {
                            long start = System.nanoTime();
                            exec(x, z, 1, false);
                            times[i] = System.nanoTime() - start;
                        }
                        Arrays.sort(times);
                        System.out.println("CPU_SOFTMAX_TIMING rows=" + rows + " cols=" + cols
                                + " helpers=" + helpers + " samples=" + timingRuns
                                + " medianUs=" + times[times.length / 2] / 1000.0);
                    }
                }
            }
        } finally { env.allowHelpers(old); }
    }
}
