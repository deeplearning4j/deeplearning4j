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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.controlflow.Where;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Max;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Min;
import org.nd4j.linalg.api.ops.impl.transforms.custom.NotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Pow;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SiLU;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.floating.RSqrt;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.DivOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SquaredDifferenceOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.SubOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.same.Ceil;
import org.nd4j.linalg.api.ops.impl.transforms.same.Negative;
import org.nd4j.linalg.api.ops.impl.transforms.same.Reciprocal;
import org.nd4j.linalg.api.ops.impl.transforms.same.Round;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cos;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity and A/B timing for the CPU MLIR platform helpers ({@code platform/mlir/*}) against the native op bodies.
 *
 * <p>Native ops are the reference: an admitted MLIR helper must reproduce the native result bit for bit (all NaNs are
 * treated as one value, signed zeros are distinguished), or its {@code PLATFORM_CHECK} must decline. Every case runs
 * twice -- {@code Environment.allowHelpers(false)} (native) and {@code allowHelpers(true)} -- over the dtypes the
 * helper admits plus dtypes it must decline, sizes below and above {@code MLIR_MIN_TENSOR_SIZE}, and a strided view
 * the flat kernels cannot bind. Inputs carry NaN, signed zeros, infinities, subnormals, round-half ties and zero
 * divisors.
 *
 * <p>Helper execution is proven from the native op-timing CSV, never assumed: a custom op's row reports
 * {@code HelperPct}, and a legacy transform helper that replaced the native loop records its own
 * {@code TRANSFORM_<FAMILY>_<Op>_ENGINE_<X>} row. When oneDNN is compiled in and enabled it outranks MLIR for the ops
 * it also registers, so a custom-op row cannot name the engine; those cases are checked for admission and exactness
 * only in an MLIR-only configuration ({@code -Dsd.kernel.disableEngines=onednn}, or a build without oneDNN).
 *
 * <p>Each admitted case is then timed with op timing off: median of {@link #TIMED_RUNS} interleaved helper-on and
 * helper-off calls, plus the first helper-on call (which compiles the kernel in {@code PLATFORM_CHECK}). Results are
 * printed as {@code MLIR_AB} lines; the parity lines are {@code MLIR_PARITY}.
 */
@Isolated("Toggles the process-wide helper switch and native op timing")
public class MlirHelperParityTest {

    private static final int MLIR_MIN_TENSOR_SIZE = 1024;
    private static final int[] SIZES = {512, 1024, 4096, 65536, 1 << 20};
    private static final int STRIDED_SIZE = 4096;
    private static final int WARMUP_RUNS = 3;
    private static final int TIMED_RUNS = 15;

    private static final List<DataType> ALL_SIX = List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
            DataType.BFLOAT16, DataType.INT, DataType.LONG);
    private static final List<DataType> FLOATS = List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
            DataType.BFLOAT16);
    private static final List<DataType> F32_F64 = List.of(DataType.FLOAT, DataType.DOUBLE);

    @FunctionalInterface
    private interface Kernel {
        void run(INDArray[] in, INDArray out);
    }

    private enum Inputs { UNARY, BINARY, WHERE }

    private static final class OpCase {
        final String name;
        /** Custom op name, or the legacy helper name prefix {@code TRANSFORM_<FAMILY>_<Op>}. */
        final String timingKey;
        final boolean legacy;
        final Inputs inputs;
        final boolean boolOutput;
        /**
         * Finite inputs only. The softmax family runs both ways: finite rows exercise the reductions, whose results
         * a single +-Inf/NaN would otherwise flatten, and a second case with the IEEE specials covers the Inf/NaN
         * handling.
         */
        final boolean finiteInputs;
        /** Timed over a positive domain (sqrt, rsqrt, pow bases) so the timing measures the real kernel. */
        final boolean positiveTimingDomain;
        /** oneDNN registers a helper for this op too, and outranks MLIR when enabled. */
        final boolean oneDnnCompetes;
        /** The dtypes the MLIR PLATFORM_CHECK admits. */
        final List<DataType> admitted;
        /** The dtypes exercised: the admitted ones plus dtypes the check must decline. */
        final List<DataType> probed;
        final Kernel kernel;

        OpCase(String name, String timingKey, boolean legacy, Inputs inputs, boolean boolOutput, boolean finiteInputs,
               boolean positiveTimingDomain, boolean oneDnnCompetes, List<DataType> admitted, List<DataType> probed,
               Kernel kernel) {
            this.name = name;
            this.timingKey = timingKey;
            this.legacy = legacy;
            this.inputs = inputs;
            this.boolOutput = boolOutput;
            this.finiteInputs = finiteInputs;
            this.positiveTimingDomain = positiveTimingDomain;
            this.oneDnnCompetes = oneDnnCompetes;
            this.admitted = admitted;
            this.probed = probed;
            this.kernel = kernel;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static OpCase binary(String opName, boolean oneDnn, List<DataType> admitted, List<DataType> probed,
                                 Kernel kernel) {
        return new OpCase(opName, opName, false, Inputs.BINARY, false, false, false, oneDnn, admitted, probed, kernel);
    }

    private static OpCase comparison(String opName, Kernel kernel) {
        return new OpCase(opName, opName, false, Inputs.BINARY, true, false, false, true, ALL_SIX, ALL_SIX, kernel);
    }

    private static OpCase activation(String opName, boolean finite, boolean oneDnn, Kernel kernel) {
        return new OpCase(opName, opName, false, Inputs.UNARY, false, finite, false, oneDnn, F32_F64, FLOATS, kernel);
    }

    private static OpCase legacy(String family, String opEnum, boolean positive, boolean oneDnn,
                                 List<DataType> admitted, List<DataType> probed, Kernel kernel) {
        return new OpCase(opEnum, "TRANSFORM_" + family + "_" + opEnum, true, Inputs.UNARY, false, false, positive,
                oneDnn, admitted, probed, kernel);
    }

    static Stream<Arguments> cases() {
        List<OpCase> cases = new ArrayList<>();
        cases.add(binary("add", false, ALL_SIX, ALL_SIX, (in, out) -> Nd4j.exec(new AddOp(in[0], in[1], out))));
        cases.add(binary("subtract", false, ALL_SIX, ALL_SIX, (in, out) -> Nd4j.exec(new SubOp(in[0], in[1], out))));
        cases.add(binary("multiply", false, ALL_SIX, ALL_SIX, (in, out) -> Nd4j.exec(new MulOp(in[0], in[1], out))));
        cases.add(binary("divide", false, FLOATS, FLOATS, (in, out) -> Nd4j.exec(new DivOp(in[0], in[1], out))));
        cases.add(binary("maximum", false, ALL_SIX, ALL_SIX, (in, out) -> Nd4j.exec(new Max(in[0], in[1], out))));
        cases.add(binary("minimum", false, ALL_SIX, ALL_SIX, (in, out) -> Nd4j.exec(new Min(in[0], in[1], out))));
        cases.add(new OpCase("Pow", "Pow", false, Inputs.BINARY, false, false, true, true, F32_F64, FLOATS,
                (in, out) -> {
                    Pow pow = new Pow(in[0], in[1]);
                    pow.addOutputArgument(out);
                    Nd4j.exec(pow);
                }));
        cases.add(binary("squaredsubtract", true, F32_F64, FLOATS,
                (in, out) -> Nd4j.exec(new SquaredDifferenceOp(in[0], in[1], out))));
        cases.add(comparison("equals", (in, out) -> Nd4j.exec(new EqualTo(in[0], in[1], out))));
        cases.add(comparison("not_equals", (in, out) -> Nd4j.exec(new NotEqualTo(in[0], in[1], out))));
        cases.add(comparison("greater", (in, out) -> Nd4j.exec(new GreaterThan(in[0], in[1], out))));
        cases.add(comparison("greater_equal", (in, out) -> Nd4j.exec(new GreaterThanOrEqual(in[0], in[1], out))));
        cases.add(comparison("less", (in, out) -> Nd4j.exec(new LessThan(in[0], in[1], out))));
        cases.add(comparison("less_equal", (in, out) -> Nd4j.exec(new LessThanOrEqual(in[0], in[1], out))));
        cases.add(new OpCase("Where", "Where", false, Inputs.WHERE, false, false, false, false, ALL_SIX, ALL_SIX,
                (in, out) -> Nd4j.exec(new Where(new INDArray[]{in[0], in[1], in[2]}, new INDArray[]{out}))));
        cases.add(activation("silu", false, false, (in, out) -> Nd4j.exec(new SiLU(in[0], out))));
        Kernel softmax = (in, out) -> Nd4j.exec(new SoftMax(in[0], out, 0));
        Kernel logSoftmax = (in, out) -> Nd4j.exec(new LogSoftMax(in[0], out));
        cases.add(activation("softmax", true, true, softmax));
        cases.add(new OpCase("softmax_ieee_specials", "softmax", false, Inputs.UNARY, false, false, false, true,
                F32_F64, FLOATS, softmax));
        cases.add(activation("log_softmax", true, true, logSoftmax));
        cases.add(new OpCase("log_softmax_ieee_specials", "log_softmax", false, Inputs.UNARY, false, false, false,
                true, F32_F64, FLOATS, logSoftmax));

        // Legacy transforms reach helpers as FLOAT/DOUBLE only (OpRegistrator::tryInvokeHelperLegacy).
        cases.add(legacy("FLOAT", "Sqrt", true, true, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new Sqrt(in[0], out))));
        cases.add(legacy("FLOAT", "RSqrt", true, true, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new RSqrt(in[0], out))));
        cases.add(legacy("SAME", "Abs", false, true, F32_F64, ALL_SIX,
                (in, out) -> Nd4j.getExecutioner().exec(new Abs(in[0], out))));
        cases.add(legacy("SAME", "Neg", false, true, F32_F64, ALL_SIX,
                (in, out) -> Nd4j.getExecutioner().exec(new Negative(in[0], out))));
        cases.add(legacy("SAME", "Reciprocal", false, true, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new Reciprocal(in[0], out))));
        cases.add(legacy("STRICT", "Sin", false, false, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new Sin(in[0], out))));
        cases.add(legacy("STRICT", "Cosine", false, false, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new Cos(in[0], out))));
        cases.add(legacy("SAME", "Ceiling", false, false, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new Ceil(in[0], out))));
        cases.add(legacy("SAME", "Round", false, false, F32_F64, FLOATS,
                (in, out) -> Nd4j.getExecutioner().exec(new Round(in[0], out))));
        return cases.stream().map(Arguments::of);
    }

    // ------------------------------------------------------------------------------------------------------------
    // Build facts and configuration
    // ------------------------------------------------------------------------------------------------------------

    private static boolean buildDeclares(String flag) {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), flag);
    }

    /** oneDNN is out of the dispatch order: not compiled in, or disabled through SD_KERNEL_DISABLE_ENGINES. */
    private static boolean mlirOnlyConfiguration() {
        if (!buildDeclares("HAVE_ONEDNN")) return true;
        String disabled = System.getenv("SD_KERNEL_DISABLE_ENGINES");
        if (disabled == null) return false;
        String lower = disabled.toLowerCase(Locale.ROOT);
        return lower.contains("onednn") || lower.contains("mkldnn");
    }

    private static void withHelpers(boolean helpers, Runnable body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            body.run();
        } finally {
            env.allowHelpers(previous);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // Deterministic inputs
    // ------------------------------------------------------------------------------------------------------------

    private static final class Lcg {
        private long state;

        Lcg(long seed) {
            state = seed;
        }

        double next() {
            state = state * 6364136223846793005L + 1442695040888963407L;
            return (state >>> 11) * 0x1.0p-53;
        }
    }

    private static boolean isFloating(DataType dtype) {
        return dtype == DataType.FLOAT || dtype == DataType.DOUBLE || dtype == DataType.HALF
                || dtype == DataType.BFLOAT16;
    }

    private static double subnormal(DataType dtype) {
        switch (dtype) {
            case DOUBLE: return 4.9e-322;
            case HALF: return 3.0e-7;
            case BFLOAT16: return 1.0e-39;
            default: return 1.0e-40;
        }
    }

    /**
     * Parity inputs: IEEE corner cases on a fixed cycle for floating dtypes (unless {@code finite}), random values
     * elsewhere. Integers stay within +-2^14 so products never overflow.
     */
    private static double[] parityValues(DataType dtype, int n, long seed, boolean finite) {
        Lcg lcg = new Lcg(seed);
        double tiny = subnormal(dtype);
        double[] specials = {Double.NaN, 0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, tiny, -tiny,
                0.5, -0.5, 1.5, 2.5, -2.5, 1.0, -1.0};
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            double u = lcg.next();
            if (!isFloating(dtype)) {
                out[i] = Math.floor(u * 32769.0) - 16384.0;
            } else if (finite) {
                out[i] = u * 20.0 - 10.0;
            } else if (i % 3 == 0) {
                out[i] = specials[(i / 3) % specials.length];
            } else {
                out[i] = u * 200.0 - 100.0;
            }
        }
        return out;
    }

    /** Timing inputs: ordinary values only, so subnormal/NaN penalties never dominate either side. */
    private static double[] timingValues(DataType dtype, int n, long seed, boolean positive) {
        Lcg lcg = new Lcg(seed);
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            double u = lcg.next();
            if (!isFloating(dtype)) out[i] = Math.floor(u * 32769.0) - 16384.0;
            else out[i] = positive ? 0.01 + u * 99.99 : u * 200.0 - 100.0;
        }
        return out;
    }

    /** A dense rank-1 array, or (strided) the even elements of a 2n backing array. */
    private static INDArray array(double[] values, DataType dtype, boolean strided) {
        if (!strided) return Nd4j.create(values, new long[]{values.length}, dtype);
        double[] backing = new double[values.length * 2];
        for (int i = 0; i < values.length; i++) {
            backing[2 * i] = values[i];
            backing[2 * i + 1] = -7.0;
        }
        return Nd4j.create(backing, new long[]{backing.length}, dtype)
                .get(NDArrayIndex.interval(0, 2, backing.length));
    }

    private static INDArray condition(int n, long seed, boolean strided) {
        Lcg lcg = new Lcg(seed);
        boolean[] values = new boolean[strided ? 2 * n : n];
        for (int i = 0; i < values.length; i++) values[i] = lcg.next() < 0.5;
        INDArray cond = Nd4j.createFromArray(values);
        return strided ? cond.get(NDArrayIndex.interval(0, 2, values.length)) : cond;
    }

    private static INDArray[] inputs(OpCase c, DataType dtype, int n, boolean strided, boolean timing) {
        boolean finite = c.finiteInputs;
        switch (c.inputs) {
            case UNARY: {
                double[] x = timing ? timingValues(dtype, n, 11, c.positiveTimingDomain)
                        : parityValues(dtype, n, 11, finite);
                return new INDArray[]{array(x, dtype, strided)};
            }
            case BINARY: {
                double[] x = timing ? timingValues(dtype, n, 11, c.positiveTimingDomain)
                        : parityValues(dtype, n, 11, finite);
                double[] y = timing ? timingValues(dtype, n, 29, false) : parityValues(dtype, n, 29, finite);
                if (!timing) {
                    // Equal pairs for the comparisons, and the special cycle offset against x.
                    for (int i = 0; i < n; i += 5) y[i] = x[i];
                }
                return new INDArray[]{array(x, dtype, strided), array(y, dtype, strided)};
            }
            case WHERE: {
                double[] x = timing ? timingValues(dtype, n, 11, false) : parityValues(dtype, n, 11, finite);
                double[] y = timing ? timingValues(dtype, n, 29, false) : parityValues(dtype, n, 29, finite);
                return new INDArray[]{condition(n, 47, strided), array(x, dtype, strided), array(y, dtype, strided)};
            }
            default:
                throw new IllegalStateException("Unhandled input kind " + c.inputs);
        }
    }

    private static INDArray output(OpCase c, DataType dtype, int n) {
        return Nd4j.create(c.boolOutput ? DataType.BOOL : dtype, n);
    }

    // ------------------------------------------------------------------------------------------------------------
    // Bit-exact comparison
    // ------------------------------------------------------------------------------------------------------------

    private static final class Diff {
        int mismatches;
        String first = "";
    }

    private static Diff compare(INDArray reference, INDArray actual, INDArray[] in) {
        double[] ref = reference.castTo(DataType.DOUBLE).toDoubleVector();
        double[] act = actual.castTo(DataType.DOUBLE).toDoubleVector();
        Diff diff = new Diff();
        for (int i = 0; i < ref.length; i++) {
            boolean bothNaN = Double.isNaN(ref[i]) && Double.isNaN(act[i]);
            if (bothNaN || Double.doubleToRawLongBits(ref[i]) == Double.doubleToRawLongBits(act[i])) continue;
            if (diff.mismatches++ == 0) {
                StringBuilder operands = new StringBuilder();
                for (INDArray arr : in) {
                    operands.append(operands.length() == 0 ? "" : ", ").append(arr.castTo(DataType.DOUBLE).getDouble(i));
                }
                diff.first = String.format(Locale.ROOT, "first at %d: inputs(%s) native=%s helper=%s", i, operands,
                        Double.toString(ref[i]), Double.toString(act[i]));
            }
        }
        return diff;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Helper-execution observation from the native op-timing CSV
    // ------------------------------------------------------------------------------------------------------------

    private static final class Observation {
        boolean recorded;
        boolean helperUsed;
        /** Engine named by a legacy helper row ("MLIR", "ONEDNN", ...); null for custom-op rows. */
        String legacyEngine;
        long firstCallNanos;
    }

    private static Observation observe(OpCase c, Runnable body) {
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        nativeOps.setOpTimingEnabled(0, 0);
        nativeOps.resetOpTiming();
        nativeOps.setOpTimingEnabled(1, 0);
        Observation obs = new Observation();
        try {
            long start = System.nanoTime();
            body.run();
            obs.firstCallNanos = System.nanoTime() - start;
        } finally {
            nativeOps.flushOpTiming();
        }
        try {
            Path csv = Files.createTempFile("mlir-helper-parity-" + c.name, ".csv");
            try {
                assertTrue(nativeOps.exportOpTimingCSV(csv.toString()) != 0,
                        "exportOpTimingCSV failed while observing " + c.name);
                List<String> lines = Files.readAllLines(csv);
                String legacyPrefix = c.timingKey + "_ENGINE_";
                for (int i = 1; i < lines.size(); i++) {
                    String line = lines.get(i);
                    if (line.isBlank()) continue;
                    String[] cols = line.split(",", -1);
                    long calls = Long.parseLong(cols[2]);
                    double helperPct = Double.parseDouble(cols[8]);
                    if (c.legacy) {
                        if (!cols[0].startsWith(legacyPrefix) || calls == 0) continue;
                        obs.recorded = true;
                        obs.helperUsed = true;
                        obs.legacyEngine = cols[0].substring(legacyPrefix.length());
                    } else if (cols[0].equals(c.timingKey)) {
                        obs.recorded = true;
                        if (calls > 0 && helperPct > 0.0) obs.helperUsed = true;
                    }
                }
            } finally {
                Files.deleteIfExists(csv);
            }
        } catch (IOException e) {
            fail("failed to read back the op-timing CSV while observing " + c.name, e);
        } finally {
            nativeOps.setOpTimingEnabled(0, 0);
            nativeOps.resetOpTiming();
        }
        return obs;
    }

    // ------------------------------------------------------------------------------------------------------------
    // Timing
    // ------------------------------------------------------------------------------------------------------------

    private static double medianMicros(long[] nanos) {
        long[] sorted = nanos.clone();
        Arrays.sort(sorted);
        return sorted[sorted.length / 2] / 1000.0;
    }

    private static double[] timeOnOff(OpCase c, DataType dtype, int n) {
        INDArray[] in = inputs(c, dtype, n, false, true);
        INDArray outOn = output(c, dtype, n);
        INDArray outOff = output(c, dtype, n);
        for (int i = 0; i < WARMUP_RUNS; i++) {
            withHelpers(true, () -> c.kernel.run(in, outOn));
            withHelpers(false, () -> c.kernel.run(in, outOff));
        }
        long[] on = new long[TIMED_RUNS];
        long[] off = new long[TIMED_RUNS];
        for (int i = 0; i < TIMED_RUNS; i++) {
            long start = System.nanoTime();
            withHelpers(true, () -> c.kernel.run(in, outOn));
            on[i] = System.nanoTime() - start;
            start = System.nanoTime();
            withHelpers(false, () -> c.kernel.run(in, outOff));
            off[i] = System.nanoTime() - start;
        }
        return new double[]{medianMicros(on), medianMicros(off)};
    }

    // ------------------------------------------------------------------------------------------------------------
    // The test
    // ------------------------------------------------------------------------------------------------------------

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void mlirHelperMatchesNative(OpCase c) {
        assumeTrue(Nd4j.getEnvironment().isCPU(), "The MLIR platform helpers are part of the CPU artifact");
        final boolean mlirBuilt = buildDeclares("HAVE_MLIR");
        final boolean mlirOnly = mlirOnlyConfiguration();
        // The engine behind a helper-used custom-op row is known to be MLIR only when nothing outranks it.
        final boolean engineCertain = !c.oneDnnCompetes || mlirOnly;
        List<String> failures = new ArrayList<>();

        for (DataType dtype : c.probed) {
            List<int[]> layouts = new ArrayList<>();
            for (int size : SIZES) layouts.add(new int[]{size, 0});
            layouts.add(new int[]{STRIDED_SIZE, 1});
            for (int[] layout : layouts) {
                final int n = layout[0];
                final boolean strided = layout[1] == 1;
                final boolean expectMlir = mlirBuilt && c.admitted.contains(dtype) && n >= MLIR_MIN_TENSOR_SIZE
                        && !strided;
                final String where = String.format(Locale.ROOT, "%s dtype=%s size=%d layout=%s", c.name, dtype, n,
                        strided ? "strided" : "dense");

                INDArray[] in = inputs(c, dtype, n, strided, false);
                INDArray reference = output(c, dtype, n);
                INDArray actual = output(c, dtype, n);
                withHelpers(false, () -> c.kernel.run(in, reference));
                Observation obs = observe(c, () -> withHelpers(true, () -> c.kernel.run(in, actual)));
                Diff diff = compare(reference, actual, in);

                if (!c.legacy && !obs.recorded) {
                    failures.add(where + ": the op-timing CSV never recorded '" + c.timingKey
                            + "' -- helper admission cannot be proven either way");
                    continue;
                }
                final String engine;
                final boolean mlirUsed;
                if (c.legacy) {
                    engine = obs.helperUsed ? obs.legacyEngine : "native";
                    mlirUsed = "MLIR".equals(obs.legacyEngine);
                } else {
                    engine = !obs.helperUsed ? "native" : engineCertain ? "MLIR" : "helper(MLIR|ONEDNN)";
                    mlirUsed = obs.helperUsed && engineCertain;
                }
                System.out.println(String.format(Locale.ROOT,
                        "MLIR_PARITY op=%s dtype=%s size=%d layout=%s expectMlir=%b engine=%s mismatches=%d %s",
                        c.name, dtype, n, strided ? "strided" : "dense", expectMlir, engine, diff.mismatches,
                        diff.mismatches == 0 ? "" : diff.first));

                if (mlirOnly && "ONEDNN".equals(obs.legacyEngine)) {
                    failures.add(where + ": a oneDNN legacy helper ran although SD_KERNEL_DISABLE_ENGINES disabled "
                            + "oneDNN");
                }
                if (mlirUsed && diff.mismatches != 0) {
                    failures.add(where + ": MLIR helper is not bit-exact with native (" + diff.mismatches
                            + " mismatches, " + diff.first + ")");
                }
                if (!obs.helperUsed && diff.mismatches != 0) {
                    failures.add(where + ": two native runs disagree (" + diff.mismatches + " mismatches, "
                            + diff.first + ")");
                }
                if (mlirUsed && !expectMlir) {
                    failures.add(where + ": MLIR helper executed for a contract its PLATFORM_CHECK must decline");
                }
                boolean admissionObservable = c.legacy ? engineCertain || mlirUsed : engineCertain;
                if (admissionObservable && expectMlir && !mlirUsed) {
                    failures.add(where + ": MLIR helper never executed for a contract its PLATFORM_CHECK admits "
                            + "(engine=" + engine + ")");
                }

                if (mlirUsed && !strided) {
                    double[] onOff = timeOnOff(c, dtype, n);
                    System.out.println(String.format(Locale.ROOT,
                            "MLIR_AB op=%s dtype=%s size=%d onUs=%.1f offUs=%.1f ratio=%.2f firstMs=%.1f",
                            c.name, dtype, n, onOff[0], onOff[1], onOff[0] / onOff[1], obs.firstCallNanos / 1.0e6));
                }
            }
        }
        assertTrue(failures.isEmpty(), c.name + " MLIR helper contract violations:\n" + String.join("\n", failures));
    }
}
