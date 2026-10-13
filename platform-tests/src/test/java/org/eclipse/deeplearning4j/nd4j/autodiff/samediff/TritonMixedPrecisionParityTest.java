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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LogSoftMax;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SoftMax;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity of Triton-compiled normalization, fused norm+matmul, and transcendental
 * lowerings against the eager native CUDA ops, which are the reference.
 *
 * <ul>
 *   <li>softmax / log_softmax: rows are padded to a power of two inside the kernel. The
 *       pad lanes must not take part in the row max or the exp-sum, so an all-negative
 *       row must still normalize to {@code 1/rowLen}. Partially and fully {@code -inf}
 *       rows (attention masks) must match native, NaN for NaN.</li>
 *   <li>rms_norm_linear: every output column must be computed and written, for N above,
 *       below, and not a multiple of the kernel's column block, and for the standalone,
 *       elementwise-prologue, and elementwise-epilogue segment shapes (the latter is
 *       routed through the 2D matmul module builder).</li>
 *   <li>Unary transcendentals follow the eager-parity contract and must be bit-exact.
 *       HALF exp/log/pow decline that contract by design and run natively, so only the
 *       float-once HALF ops are compiled here.</li>
 * </ul>
 *
 * <p>Inputs vary per iteration so a stale or partially written output from the previous
 * iteration cannot match the reference.
 */
class TritonMixedPrecisionParityTest {

    private static final int ITERATIONS = 8;
    private static final double RMS_EPSILON = 1e-6;
    private static final Pattern COMPILE_DECISION = Pattern.compile(
            "(TritonGraphBackend: (section|range|splitting)|IR build|SECTION\\[|TritonIRBuilder::buildModule)[^\"]*");
    /**
     * MATMUL sections stay native under graph capture unless explicitly included; the
     * LLM default list leaves MATMUL to cuBLAS. The fused norm+matmul cases opt in.
     */
    private static final String INCLUDE_MATMUL = "MATMUL";

    // ── Case definitions ────────────────────────────────────────────────────────

    enum NormOp { SOFTMAX, LOG_SOFTMAX }

    enum NormTopology {
        /** The normalization is the whole segment. */
        STANDALONE,
        /** {@code norm(2 * x)}: an exact elementwise producer in the same kernel. */
        SCALED
    }

    static final class NormCase {
        final NormOp op;
        final DataType dtype;
        final int rowLen;
        final NormTopology topology;

        NormCase(NormOp op, DataType dtype, int rowLen, NormTopology topology) {
            this.op = op;
            this.dtype = dtype;
            this.rowLen = rowLen;
            this.topology = topology;
        }

        @Override
        public String toString() {
            return op + "_" + dtype + "_row" + rowLen + "_" + topology;
        }
    }

    static Stream<NormCase> normCases() {
        List<NormCase> cases = new ArrayList<>();
        for (NormOp op : NormOp.values()) {
            for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF}) {
                // 100 and 1000 pad to 128 and 1024; 64 needs no pad lanes.
                for (int rowLen : new int[]{100, 1000, 64}) {
                    for (NormTopology topology : NormTopology.values()) {
                        cases.add(new NormCase(op, dtype, rowLen, topology));
                    }
                }
            }
        }
        return cases.stream();
    }

    enum RmsTopology {
        /** {@code rms_norm_linear(x, gamma, w)} alone. */
        STANDALONE,
        /** {@code rms_norm_linear(x + residual, gamma, w)}. */
        PROLOGUE,
        /** {@code rms_norm_linear(x, gamma, w) + addend}: a matmul epilogue segment. */
        EPILOGUE
    }

    static final class RmsCase {
        final DataType xType;
        final DataType gammaType;
        final DataType wType;
        final int m;
        final int k;
        final int n;
        final RmsTopology topology;

        RmsCase(DataType xType, DataType gammaType, DataType wType, int m, int k, int n, RmsTopology topology) {
            this.xType = xType;
            this.gammaType = gammaType;
            this.wType = wType;
            this.m = m;
            this.k = k;
            this.n = n;
            this.topology = topology;
        }

        @Override
        public String toString() {
            return "x" + xType + "_g" + gammaType + "_w" + wType + "_" + m + "x" + k + "x" + n + "_" + topology;
        }
    }

    static Stream<RmsCase> rmsCases() {
        // Same-dtype x/w only: a mixed f32 x f16 contraction is a separate open decision.
        DataType[][] dtypes = {
                {DataType.FLOAT, DataType.FLOAT, DataType.FLOAT},
                {DataType.HALF, DataType.HALF, DataType.HALF},
                {DataType.HALF, DataType.FLOAT, DataType.HALF},
        };
        int[][] shapes = {
                {1, 256, 320},   // N above one 128-column block, not a multiple of it
                {8, 256, 320},
                {1, 200, 96},    // N below one block; K not a multiple of the K block
                {8, 200, 96},
                {1, 1024, 1024}, // LFM2-350M width
        };
        List<RmsCase> cases = new ArrayList<>();
        for (DataType[] d : dtypes) {
            for (int[] s : shapes) {
                for (RmsTopology topology : RmsTopology.values()) {
                    cases.add(new RmsCase(d[0], d[1], d[2], s[0], s[1], s[2], topology));
                }
            }
        }
        return cases.stream();
    }

    enum UnaryOp { EXP, LOG, SIN, COS, POW_2_5, POW_3 }

    static final class UnaryCase {
        final UnaryOp op;
        final DataType dtype;

        UnaryCase(UnaryOp op, DataType dtype) {
            this.op = op;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return op + "_" + dtype;
        }
    }

    static Stream<UnaryCase> unaryCases() {
        return Stream.of(
                new UnaryCase(UnaryOp.EXP, DataType.FLOAT),
                new UnaryCase(UnaryOp.LOG, DataType.FLOAT),
                new UnaryCase(UnaryOp.SIN, DataType.FLOAT),
                new UnaryCase(UnaryOp.COS, DataType.FLOAT),
                new UnaryCase(UnaryOp.POW_2_5, DataType.FLOAT),
                new UnaryCase(UnaryOp.POW_3, DataType.FLOAT),
                new UnaryCase(UnaryOp.SIN, DataType.HALF),
                new UnaryCase(UnaryOp.COS, DataType.HALF));
    }

    // ── Tests ───────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("normCases")
    void normalizationMatchesNative(NormCase c) {
        final int rows = 4;
        final boolean log = c.op == NormOp.LOG_SOFTMAX;
        // FLOAT: libdevice exp matches native expf, the sum order differs, and the
        // divide is IEEE on both sides. HALF: native rounds each exp to half before the
        // divide; two half roundings stay within two ulps.
        final double atol;
        final double rtol;
        if (c.dtype == DataType.FLOAT) {
            atol = log ? 4e-6 : 1e-9;
            rtol = 1e-6;
        } else {
            // log_softmax's native HALF path rounds (x - max), exp, and log(sum) to half.
            atol = log ? 1.6e-2 : 1e-7;
            rtol = 2e-3;
        }

        runCompiled(c.toString(), log ? "log_softmax" : "softmax", null, sd -> {
            SDVariable x = sd.placeHolder("x", c.dtype, rows, c.rowLen);
            SDVariable in = c.topology == NormTopology.SCALED ? x.mul(2.0) : x;
            SDVariable out = log ? sd.nn().logSoftmax(in, 1) : sd.nn().softmax(in, 1);
            out.rename("out");
            return "out";
        }, (sd, iteration) -> {
            String context = c + " iteration=" + iteration;
            try (INDArray x = normInput(c.dtype, rows, c.rowLen, iteration)) {
                INDArray reference = c.topology == NormTopology.SCALED ? x.mul(2.0) : x.dup();
                INDArray expected = log
                        ? Nd4j.exec(new LogSoftMax(reference, 1))[0]
                        : Nd4j.exec(new SoftMax(reference, 1))[0];
                INDArray actual = sd.output(Map.of("x", x), "out").get("out");
                assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
                assertEquals(c.dtype, actual.dataType(), context + ": dtype");
                float[] e = expected.data().asFloat();
                float[] a = actual.data().asFloat();
                assertClose(e, a, c.rowLen, atol, rtol, context + ": compiled vs native");

                // Row 1 is constant, so the closed form is exact: 1/rowLen and -log(rowLen).
                double oracle = log ? -Math.log(c.rowLen) : 1.0 / c.rowLen;
                float[] oracleRow = new float[c.rowLen];
                float[] actualRow = new float[c.rowLen];
                for (int j = 0; j < c.rowLen; j++) {
                    oracleRow[j] = (float) oracle;
                    actualRow[j] = a[c.rowLen + j];
                }
                assertClose(oracleRow, actualRow, c.rowLen, atol, rtol,
                        context + ": all-negative constant row vs closed form (pad lanes leaked into max/sum)");
                expected.close();
                reference.close();
            }
        });
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rmsCases")
    void rmsNormLinearMatchesNative(RmsCase c) {
        // Error is bounded relative to sum_k |xn_k * gamma_k * w_kn| (plus |addend|):
        // reassociation in FLOAT, two half roundings plus half dot operands in HALF.
        final double rtol = c.xType == DataType.FLOAT ? 1e-5 : 2e-3;

        runCompiled(c.toString(), "rms_norm_linear", INCLUDE_MATMUL, sd -> {
            SDVariable x = sd.placeHolder("x", c.xType, c.m, c.k);
            SDVariable gamma = sd.placeHolder("gamma", c.gammaType, c.k);
            SDVariable w = sd.placeHolder("w", c.wType, c.k, c.n);
            SDVariable in = x;
            if (c.topology == RmsTopology.PROLOGUE) {
                in = x.add(sd.placeHolder("residual", c.xType, c.m, c.k));
            }
            SDVariable out = new RmsNormLinear(sd, in, gamma, w, RMS_EPSILON).outputVariable();
            if (c.topology == RmsTopology.EPILOGUE) {
                out = out.add(sd.placeHolder("addend", c.xType, c.m, c.n));
            }
            out.rename("out");
            return "out";
        }, (sd, iteration) -> {
            String context = c + " iteration=" + iteration;
            try (INDArray x = gridArray(c.xType, new long[]{c.m, c.k}, iteration, 31, 7, 65, 32, 1.0 / 16)
                         .muli(iteration % 2 == 0 ? 1.0 : -1.0);
                 INDArray gamma = gammaArray(c.gammaType, c.k, iteration);
                 INDArray w = weightArray(c.wType, c.k, c.n);
                 INDArray residual = gridArray(c.xType, new long[]{c.m, c.k}, iteration, 5, 3, 33, 16, 1.0 / 16);
                 INDArray addend = gridArray(c.xType, new long[]{c.m, c.n}, iteration, 3, 11, 17, 8, 1.0 / 8)) {
                Map<String, INDArray> feed = new LinkedHashMap<>();
                feed.put("x", x);
                feed.put("gamma", gamma);
                feed.put("w", w);
                INDArray normInput = x;
                if (c.topology == RmsTopology.PROLOGUE) {
                    feed.put("residual", residual);
                    normInput = x.add(residual);
                }
                if (c.topology == RmsTopology.EPILOGUE) {
                    feed.put("addend", addend);
                }

                INDArray expected = Nd4j.exec(new RmsNormLinear(normInput, gamma, w, RMS_EPSILON))[0];
                if (c.topology == RmsTopology.EPILOGUE) {
                    expected = expected.add(addend);
                }
                INDArray actual = sd.output(feed, "out").get("out");
                assertArrayEquals(new long[]{c.m, c.n}, actual.shape(), context + ": shape");
                assertEquals(c.xType, actual.dataType(), context + ": dtype");

                double[] bound = rmsErrorScale(normInput, gamma, w,
                        c.topology == RmsTopology.EPILOGUE ? addend : null, c.m, c.k, c.n);
                float[] e = expected.data().asFloat();
                float[] a = actual.data().asFloat();
                for (int i = 0; i < bound.length; i++) {
                    bound[i] *= rtol;
                }
                assertWithinBound(e, a, bound, c.n, context + ": compiled rms_norm_linear vs native");
                if (normInput != x) normInput.close();
                expected.close();
            }
        });
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("unaryCases")
    void transcendentalIsBitExact(UnaryCase c) {
        final int rows = 4;
        final int cols = 250;
        runCompiled(c.toString(), unaryOpName(c.op), null, sd -> {
            SDVariable x = sd.placeHolder("x", c.dtype, rows, cols);
            SDVariable out;
            switch (c.op) {
                case EXP: out = sd.math().exp(x); break;
                case LOG: out = sd.math().log(x); break;
                case SIN: out = sd.math().sin(x); break;
                case COS: out = sd.math().cos(x); break;
                case POW_2_5: out = sd.math().pow(x, 2.5); break;
                case POW_3: out = sd.math().pow(x, 3.0); break;
                default: throw new IllegalStateException(c.op.name());
            }
            out.rename("out");
            return "out";
        }, (sd, iteration) -> {
            String context = c + " iteration=" + iteration;
            try (INDArray x = unaryInput(c, rows, cols, iteration);
                 INDArray expected = nativeUnary(c.op, x)) {
                INDArray actual = sd.output(Map.of("x", x), "out").get("out");
                assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
                assertEquals(c.dtype, actual.dataType(), context + ": dtype");
                float[] e = expected.data().asFloat();
                float[] a = actual.data().asFloat();
                float[] in = x.data().asFloat();
                for (int i = 0; i < e.length; i++) {
                    if (Float.floatToIntBits(e[i]) != Float.floatToIntBits(a[i])) {
                        fail(context + ": compiled " + c.op + " is not bit-exact at " + i + " x=" + in[i]
                                + " native=" + e[i] + " (0x" + Integer.toHexString(Float.floatToRawIntBits(e[i]))
                                + ") compiled=" + a[i] + " (0x" + Integer.toHexString(Float.floatToRawIntBits(a[i]))
                                + ")");
                    }
                }
            }
        });
    }

    // ── Harness ─────────────────────────────────────────────────────────────────

    @FunctionalInterface
    interface IterationCheck {
        void run(SameDiff sd, int iteration);
    }

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.backends().isCudaAvailable() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    private static String unaryOpName(UnaryOp op) {
        switch (op) {
            case EXP: return "exp";
            case LOG: return "log";
            case SIN: return "sin";
            case COS: return "cos";
            case POW_2_5:
            case POW_3: return "pow";
            default: throw new IllegalStateException(op.name());
        }
    }

    /**
     * Builds the graph, runs it with DSP + Triton compile-all for every iteration, then
     * asserts that the op under test was itself compiled into a Triton kernel. Environment
     * state is restored.
     *
     * @param includeTypes section types to compile explicitly, or null for the default set
     */
    private static void runCompiled(String name, String opUnderTest, String includeTypes,
                                    Function<SameDiff, String> graph, IterationCheck check) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousTf32 = Nd4j.getEnvironment().tritonTf32Enabled();
        final String previousIncludeTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            if (includeTypes != null) {
                Nd4j.getEnvironment().setTritonIncludeTypes(includeTypes);
            }
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            // OPTIMAL LLM configuration: ranges are not split by fusion scoring.
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            // TF32 truncates FLOAT dot operands; native FLOAT GEMM does not.
            Nd4j.getEnvironment().setTritonTf32Enabled(false);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            String output = graph.apply(sd);
            sd.setOutputs(output);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                check.run(sd, iteration);
            }
            assertTritonExecution(sd.dsp(), name, opUnderTest, DspDiagnostics.getJsonReport());
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonIncludeTypes(previousIncludeTypes);
            Nd4j.getEnvironment().setTritonTf32Enabled(previousTf32);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * A Triton segment can still route individual sections to native ordered execution,
     * so the op under test must have a compiled entry in a Triton segment's audit and no
     * native-handled one.
     */
    private static void assertTritonExecution(DspHandle handle, String context, String opUnderTest,
                                              String diagnosticJson) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern auditEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":(true|false)");
        int compiledEntries = 0;
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            audits.add(audit);
            Matcher matcher = auditEntry.matcher(audit);
            while (matcher.find()) {
                assertTrue(handle.segmentCompiledBackend(i).contains("Triton")
                                && Boolean.parseBoolean(matcher.group(1)),
                        context + ": " + opUnderTest + " in segment " + i + " was not compiled by Triton. Audit: "
                                + audit + " Compile decisions: " + compileDecisions(diagnosticJson));
                compiledEntries++;
            }
        }
        assertTrue(compiledEntries > 0, context + ": " + opUnderTest
                + " has no Triton compilation audit entry. Audits: " + audits
                + " Compile decisions: " + compileDecisions(diagnosticJson));
    }

    private static List<String> compileDecisions(String diagnosticJson) {
        List<String> decisions = new ArrayList<>();
        if (diagnosticJson == null) return decisions;
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return decisions;
    }

    // ── Inputs ──────────────────────────────────────────────────────────────────

    /**
     * {@code ((i * a + j * b + iteration * 11) % levels - offset) * step}: values on a
     * power-of-two grid, exact in HALF, varying per iteration.
     */
    private static INDArray gridArray(DataType dtype, long[] shape, int iteration,
                                      int a, int b, int levels, int offset, double step) {
        long rows = shape.length == 2 ? shape[0] : 1;
        long cols = shape[shape.length - 1];
        float[] values = new float[(int) (rows * cols)];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                long v = ((long) i * a + (long) j * b + iteration * 11L) % levels;
                values[(int) (i * cols + j)] = (float) ((v - offset) * step);
            }
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(dtype);
    }

    private static INDArray gammaArray(DataType dtype, int k, int iteration) {
        float[] values = new float[k];
        for (int p = 0; p < k; p++) {
            values[p] = 0.5f + ((p * 5 + iteration) % 9) * 0.125f;
        }
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    private static INDArray weightArray(DataType dtype, int k, int n) {
        float[] values = new float[k * n];
        for (int p = 0; p < k; p++) {
            for (int col = 0; col < n; col++) {
                values[p * n + col] = ((p * 7 + col * 3) % 17 - 8) * 0.0625f;
            }
        }
        return Nd4j.createFromArray(values).reshape(k, n).castTo(dtype);
    }

    /**
     * Row 0: logits in [-4, 4). Row 1: constant -30000 (every logit below a 0.0 pad).
     * Row 2: logits with every third entry -inf. Row 3: all -inf.
     */
    private static INDArray normInput(DataType dtype, int rows, int rowLen, int iteration) {
        float[] values = new float[rows * rowLen];
        for (int j = 0; j < rowLen; j++) {
            float logit = ((j * 37 + iteration * 11) % 257 - 128) / 32.0f;
            values[j] = logit;
            values[rowLen + j] = -30000.0f;
            values[2 * rowLen + j] = j % 3 == 0 ? Float.NEGATIVE_INFINITY : -logit;
            values[3 * rowLen + j] = Float.NEGATIVE_INFINITY;
        }
        return Nd4j.createFromArray(values).reshape(rows, rowLen).castTo(dtype);
    }

    private static INDArray unaryInput(UnaryCase c, int rows, int cols, int iteration) {
        float sign = iteration % 2 == 0 ? 1.0f : -1.0f;
        float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; i++) {
            float t = ((i * 37 + iteration * 13) % 1009) / 1009.0f;  // [0, 1)
            float v;
            switch (c.op) {
                case EXP:
                    v = sign * (t * 40.0f - 20.0f);
                    break;
                case LOG:
                    v = (float) Math.pow(10.0, t * 9.0 - 4.0);  // 1e-4 .. 1e5
                    break;
                case POW_2_5:
                case POW_3:
                    v = sign * t * 12.0f;
                    break;
                case SIN:
                case COS:
                default:
                    v = c.dtype == DataType.HALF ? sign * (t * 16.0f - 8.0f) : sign * (t * 200.0f - 100.0f);
                    break;
            }
            values[i] = v;
        }
        // Edge values in the first lanes: overflow, underflow, zeros, and range-reduction stress.
        float[] edges;
        switch (c.op) {
            case EXP:
                edges = new float[]{100.0f, -100.0f, 88.5f, -88.5f, 0.0f, -0.0f, 89.0f, -104.0f};
                break;
            case LOG:
                edges = new float[]{0.0f, -0.0f, -1.0f, 1.0f, Float.MIN_NORMAL, 1e-30f, 3e38f,
                        Float.POSITIVE_INFINITY};
                break;
            case POW_2_5:
            case POW_3:
                edges = new float[]{0.0f, -0.0f, -2.0f, 1.0f, 1e-20f, 1e15f, -1e13f, 0.5f};
                break;
            case SIN:
            case COS:
            default:
                edges = c.dtype == DataType.HALF
                        ? new float[]{0.0f, -0.0f, 3.140625f, -3.140625f, 1024.0f, -2048.0f, 60000.0f, 1.5703125f}
                        : new float[]{0.0f, -0.0f, 1e4f, -1e4f, 1e6f, 3.1415927f, 1.5707964f, 1e-30f};
                break;
        }
        System.arraycopy(edges, 0, values, 0, edges.length);
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(c.dtype);
    }

    private static INDArray nativeUnary(UnaryOp op, INDArray x) {
        switch (op) {
            case EXP: return Transforms.exp(x, true);
            case LOG: return Transforms.log(x, true);
            case SIN: return Transforms.sin(x, true);
            case COS: return Transforms.cos(x, true);
            case POW_2_5: return Transforms.pow(x, 2.5, true);
            case POW_3: return Transforms.pow(x, 3.0, true);
            default: throw new IllegalStateException(op.name());
        }
    }

    // ── Comparison ──────────────────────────────────────────────────────────────

    /** Per-element {@code sum_k |xn_k * gamma_k * w_kn| (+ |addend|)} in double. */
    private static double[] rmsErrorScale(INDArray x, INDArray gamma, INDArray w, INDArray addend,
                                          int m, int k, int n) {
        double[] xs = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] gs = gamma.castTo(DataType.DOUBLE).data().asDouble();
        double[] ws = w.castTo(DataType.DOUBLE).data().asDouble();
        double[] as = addend == null ? null : addend.castTo(DataType.DOUBLE).data().asDouble();
        double[] scale = new double[m * n];
        for (int row = 0; row < m; row++) {
            double sumSq = 0;
            for (int p = 0; p < k; p++) {
                sumSq += xs[row * k + p] * xs[row * k + p];
            }
            double invRms = 1.0 / Math.sqrt(sumSq / k + RMS_EPSILON);
            for (int col = 0; col < n; col++) {
                double s = 0;
                for (int p = 0; p < k; p++) {
                    s += Math.abs(xs[row * k + p] * invRms * gs[p] * ws[p * n + col]);
                }
                if (as != null) s += Math.abs(as[row * n + col]);
                // Floor at one float ulp of the scale so an exactly-zero sum still has a bound.
                scale[row * n + col] = Math.max(s, Float.MIN_NORMAL);
            }
        }
        return scale;
    }

    private static void assertWithinBound(float[] expected, float[] actual, double[] bound, int rowLen,
                                          String context) {
        assertEquals(expected.length, actual.length, context + ": length");
        int worst = -1;
        double worstRatio = 0;
        int failures = 0;
        for (int i = 0; i < expected.length; i++) {
            double err = Math.abs((double) actual[i] - expected[i]);
            if (Float.isNaN(actual[i]) || Float.isNaN(expected[i])) err = Double.POSITIVE_INFINITY;
            double ratio = err / bound[i];
            if (ratio > 1.0) failures++;
            if (ratio > worstRatio) {
                worstRatio = ratio;
                worst = i;
            }
        }
        if (failures > 0) {
            fail(context + ": " + failures + "/" + expected.length + " elements outside the error bound; worst at row "
                    + worst / rowLen + " col " + worst % rowLen + ": native=" + expected[worst] + " compiled="
                    + actual[worst] + " bound=" + bound[worst] + " (" + worstRatio + "x)"
                    + firstFailingColumns(expected, actual, bound, rowLen));
        }
    }

    /** The column range of failures in row 0 exposes unwritten or misaddressed column blocks. */
    private static String firstFailingColumns(float[] expected, float[] actual, double[] bound, int rowLen) {
        int first = -1;
        int last = -1;
        int count = 0;
        for (int col = 0; col < Math.min(rowLen, expected.length); col++) {
            double err = Math.abs((double) actual[col] - expected[col]);
            boolean bad = Float.isNaN(actual[col]) != Float.isNaN(expected[col]) || err > bound[col];
            if (bad) {
                if (first < 0) first = col;
                last = col;
                count++;
            }
        }
        return first < 0 ? "; row 0 clean"
                : "; row 0 failing columns " + first + ".." + last + " (" + count + " of " + rowLen + ")";
    }

    /** NaN-aware closeness: NaN only matches NaN, infinities match by sign. */
    private static void assertClose(float[] expected, float[] actual, int rowLen, double atol, double rtol,
                                    String context) {
        assertEquals(expected.length, actual.length, context + ": length");
        int failures = 0;
        int worst = -1;
        double worstErr = -1;
        for (int i = 0; i < expected.length; i++) {
            float e = expected[i];
            float a = actual[i];
            boolean ok;
            double err;
            if (Float.isNaN(e) || Float.isNaN(a)) {
                ok = Float.isNaN(e) && Float.isNaN(a);
                err = ok ? 0 : Double.POSITIVE_INFINITY;
            } else if (Float.isInfinite(e) || Float.isInfinite(a)) {
                ok = e == a;
                err = ok ? 0 : Double.POSITIVE_INFINITY;
            } else {
                err = Math.abs((double) a - e);
                ok = err <= atol + rtol * Math.abs(e);
            }
            if (!ok) {
                failures++;
                if (err > worstErr) {
                    worstErr = err;
                    worst = i;
                }
            }
        }
        if (failures > 0) {
            fail(context + ": " + failures + "/" + expected.length + " elements differ; worst at row "
                    + worst / rowLen + " col " + worst % rowLen + ": expected=" + expected[worst]
                    + " actual=" + actual[worst] + " (atol=" + atol + ", rtol=" + rtol + ")");
        }
    }
}
