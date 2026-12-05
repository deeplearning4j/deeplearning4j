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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Unique;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * NVRTC JIT kernels (NvrtcGraphBackend, generated from the shared KernelSpec catalog
 * through NvrtcKernelExprLane) and PTX template kernels (PtxGraphBackend, generated
 * through PtxKernelExprLane) against eager execution of the same graph, bit for bit.
 * The generated code must use the eager math contract, never approximate intrinsics
 * (__expf / __logf / __fdividef / -use_fast_math / ex2.approx / lg2.approx):
 * <ul>
 *   <li>exp is sd_exp: the argument is clamped to [-88, 88], so exp(100) == exp(88)
 *       and exp(+inf) == exp(88) instead of +inf;</li>
 *   <li>log is sd_log: a zero argument (either sign) is replaced by 1e-5, so
 *       log(0) == log(1e-5f) instead of -inf;</li>
 *   <li>divide is IEEE division: x / 0 is a signed infinity, 0 / 0 is NaN and 1 / 3 is
 *       correctly rounded;</li>
 *   <li>maximum / minimum are sd_max / sd_min ({@code a > b ? a : b}), so a NaN
 *       propagates only from the second operand; hard_sigmoid and hardtanh keep NaN.</li>
 * </ul>
 * The fused kernels must also bind a broadcast operand with its own strides and write
 * every requested output slot, including an intermediate consumed outside the
 * compiled segment. Each op is followed by twelve negations so the segment is large
 * enough to be compiled; an even number of negations leaves every bit unchanged.
 * <p>
 * PTX text itself has only {@code .approx} transcendental instructions (ex2/lg2/sin/cos/
 * rsqrt/rcp), but {@code PtxLibmModule} splices a separately-NVRTC-compiled correctly-rounded
 * {@code .visible .func} body (targeting the exact concrete {@code sm_XX} arch) ahead of the
 * stage entries, so an admitted exp/log/pow on the PTX backend must match eager bit for bit, not
 * merely approximately. Which ops a backend compiles is the central KernelSpec dispatcher's
 * decision: each op under test is held to the registry's live coverage verdict
 * ({@link LaneUnderTest#assertCoverageVerdict}), never to a hand-written path.
 */
@Tag("dsp")
class NvrtcEagerMathParityTest {

    private static final int N = 32;
    private static final int ROWS = 4;
    private static final int COLS = 8;
    private static final int ITERATIONS = 4;
    private static final String NVRTC = "NVRTC";
    private static final String PTX = "PTX";

    private enum Op {
        EXP(LaneOp.EXP), LOG(LaneOp.LOG), DIVIDE(LaneOp.DIVIDE), MAXIMUM(LaneOp.MAXIMUM), MINIMUM(LaneOp.MINIMUM),
        HARD_SIGMOID(LaneOp.HARD_SIGMOID), HARD_TANH(LaneOp.HARD_TANH);

        /** The KernelSpec row the op's coverage verdict is keyed on. */
        final LaneOp row;

        Op(LaneOp row) {
            this.row = row;
        }
    }

    /** A graph plus the outputs requested from it. */
    private static final class Built {
        final SameDiff sd;
        final String[] outputs;

        Built(SameDiff sd, String... outputs) {
            this.sd = sd;
            this.outputs = outputs;
        }
    }

    /** What a compiled run produced: outputs of the last iteration and the fused ops. */
    private static final class Run {
        final Map<String, float[]> outputs;
        final Set<String> fusedOps;
        final int fusedSegments;

        Run(Map<String, float[]> outputs, Set<String> fusedOps, int fusedSegments) {
            this.outputs = outputs;
            this.fusedOps = fusedOps;
            this.fusedSegments = fusedSegments;
        }

        float[] out() {
            return outputs.get("out");
        }
    }

    private static SDVariable negations(SameDiff sd, SDVariable value, String prefix, int count) {
        for (int i = 0; i < count; i++) {
            value = sd.math().neg(prefix + i, value);
        }
        return value;
    }

    private static Built graph(Op op) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, N);
        SDVariable value;
        switch (op) {
            case EXP:
                value = sd.math().exp("op", x);
                break;
            case LOG:
                value = sd.math().log("op", x);
                break;
            case MAXIMUM:
                value = sd.math().max("op", x, sd.placeHolder("y", DataType.FLOAT, N));
                break;
            case MINIMUM:
                value = sd.math().min("op", x, sd.placeHolder("y", DataType.FLOAT, N));
                break;
            case HARD_SIGMOID:
                value = sd.nn().hardSigmoid("op", x);
                break;
            case HARD_TANH:
                value = sd.nn().hardTanh("op", x);
                break;
            default:
                value = x.div("op", sd.placeHolder("y", DataType.FLOAT, N));
                break;
        }
        sd.identity("out", negations(sd, value, "neg", 12));
        sd.setOutputs("out");
        return new Built(sd, "out");
    }

    private static float[] fill(float... head) {
        float[] values = new float[N];
        for (int i = 0; i < N; i++) {
            values[i] = i < head.length ? head[i] : (i - 16) * 0.37f;
        }
        return values;
    }

    private static final float NAN = Float.NaN;
    private static final float INF = Float.POSITIVE_INFINITY;

    private static Map<String, INDArray> inputs(Op op) {
        Map<String, INDArray> in = new HashMap<>();
        switch (op) {
            case EXP:
                // Indices 0-14 are load-bearing: expClampsLikeSdExp / ptxFusesExpBitExact index
                // into them directly. Denormal inputs are appended at 15-16 so every slot still
                // gets the full bit-exact-vs-eager comparison in run() without shifting those indices.
                in.put("x", Nd4j.createFromArray(fill(100f, 88f, INF, -100f, -88f,
                        -INF, 88.5f, -88.5f, 0f, -0f, 1f, -1f, 10f, -10f, NAN,
                        Float.MIN_VALUE, -Float.MIN_VALUE)));
                break;
            case LOG:
                // Indices 0-10 are load-bearing: logUsesEpsilonForZeroLikeSdLog / ptxFusesLogBitExact
                // index into them directly. Denormal + max-finite inputs appended at 11-12.
                in.put("x", Nd4j.createFromArray(fill(0f, 1e-5f, -0f, 1f, 2f, 0.5f, -1f,
                        INF, NAN, 1e-30f, 3.0e38f, Float.MIN_VALUE, Float.MAX_VALUE)));
                break;
            case MAXIMUM:
            case MINIMUM:
                // NaN in either operand position, both, against infinities and signed zeros.
                in.put("x", Nd4j.createFromArray(fill(NAN, 1f, NAN, NAN, -INF, 2f, INF, 0f, -0f, 3f, NAN)));
                in.put("y", Nd4j.createFromArray(fill(1f, NAN, NAN, -INF, NAN, -2f, -INF, -0f, 0f, 3f, INF)));
                break;
            case HARD_SIGMOID:
            case HARD_TANH:
                in.put("x", Nd4j.createFromArray(fill(NAN, -NAN, INF, -INF, -2.5f, 2.5f, -1f, 1f, 0f, -0f,
                        -1.0000001f, 1.0000001f, 2.4999998f, -2.4999998f, 0.1f)));
                break;
            default:
                in.put("x", Nd4j.createFromArray(fill(1f, -1f, 0f, 1f, 2f, 1e30f, -7f, 0f, 5f)));
                in.put("y", Nd4j.createFromArray(fill(0f, 0f, 0f, 3f, 3f, 1e-10f, 9f, -0f, -0f)));
                break;
        }
        return in;
    }

    /**
     * x[4, 8] + y[8], then * y[8]: y is a broadcast operand (stride 0 over the rows)
     * consumed twice by the fused kernel.
     */
    private static Built broadcastGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, COLS);
        SDVariable value = x.add("op", y).mul("op2", y);
        sd.identity("out", negations(sd, value, "neg", 12));
        sd.setOutputs("out");
        return new Built(sd, "out");
    }

    private static Map<String, INDArray> broadcastInputs() {
        float[] x = new float[ROWS * COLS];
        for (int i = 0; i < x.length; i++) {
            x[i] = (i - 13) * 0.731f;
        }
        float[] y = {1.5f, -2.25f, 0f, -0f, 3.125f, 1e-3f, -7f, 0.333f};
        Map<String, INDArray> in = new HashMap<>();
        in.put("x", Nd4j.createFromArray(x).reshape(ROWS, COLS));
        in.put("y", Nd4j.createFromArray(y));
        return in;
    }

    /**
     * Several requested outputs from one elementwise chain:
     * <ul>
     *   <li>"a" = x * y is requested and also consumed inside the segment;</li>
     *   <li>"neg5" is an intermediate consumed by unique, a dynamic-output-size op that
     *       always runs outside any compiled segment, and by the rest of the chain;</li>
     *   <li>"out" is the chain result.</li>
     * </ul>
     * The fused kernel must store every one of them, not just the last slot.
     */
    private static Built multiOutputGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, N);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, N);
        SDVariable a = x.mul("a", y);
        SDVariable mid = negations(sd, a, "neg", 6);
        SDVariable[] unique = new Unique(sd, mid).outputVariables();
        sd.identity("out", negations(sd, mid, "tail", 6));
        String[] outputs = {"out", "a", mid.name(), unique[0].name(), unique[1].name()};
        sd.setOutputs(outputs);
        return new Built(sd, outputs);
    }

    private static Map<String, INDArray> multiOutputInputs() {
        float[] x = new float[N];
        float[] y = new float[N];
        for (int i = 0; i < N; i++) {
            x[i] = (i % 7) * 0.5f - 1.25f;
            y[i] = (i % 3) - 0.75f;
        }
        Map<String, INDArray> in = new HashMap<>();
        in.put("x", Nd4j.createFromArray(x));
        in.put("y", Nd4j.createFromArray(y));
        return in;
    }

    private static Map<String, float[]> output(Built built, Map<String, INDArray> in) {
        Map<String, INDArray> result = built.sd.output(in, built.outputs);
        Map<String, float[]> values = new HashMap<>();
        for (String name : built.outputs) {
            values.put(name, result.get(name).data().asFloat());
        }
        return values;
    }

    private static Map<String, float[]> eager(Supplier<Built> graph, Map<String, INDArray> in) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        Built built = graph.get();
        try (SameDiff sd = built.sd) {
            return output(built, in);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertSameBits(float expected, float actual, String message) {
        if (Float.isNaN(expected)) {
            assertTrue(Float.isNaN(actual), message + ": expected NaN, got " + actual);
            return;
        }
        assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual),
                message + ": expected " + expected + ", got " + actual);
    }

    private static LaneUnderTest lane(GraphExecutionMode mode) {
        switch (mode) {
            case NVRTC_JIT: return LaneUnderTest.NVRTC;
            case PTX_JIT: return LaneUnderTest.PTX;
            case MLX: return LaneUnderTest.MLX;
            default: throw new IllegalArgumentException("no lane under test for " + mode);
        }
    }

    /**
     * Runs the graph under the given JIT mode, asserts every requested output matches
     * eager bit for bit on every iteration, and reports the ops the backend fused. The op
     * producing each key of {@code heldRows} is held to the central registry's verdict for
     * its row at FLOAT: an EMIT row must be compiled into the backend's kernel (parity cannot
     * come from a native fallback), a DECLINE row must not be.
     */
    private static Run run(String label, GraphExecutionMode mode, String backend, Supplier<Built> graph,
                           Map<String, INDArray> in, Map<String, LaneOp> heldRows) {
        if (mode == GraphExecutionMode.MLX) {
            assumeTrue(System.getProperty("os.name", "").contains("Mac"), "Requires Apple MLX");
        } else {
            assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA " + backend + " JIT backend");
        }
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        Map<String, float[]> expected = eager(graph, in);
        InferenceSession.setDynamicShapePlanEnabled(true);
        Built built = graph.get();
        try (SameDiff sd = built.sd) {
            sd.setGraphExecutionMode(mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, float[]> actual = null;
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                actual = output(built, in);
                for (String name : built.outputs) {
                    float[] want = expected.get(name);
                    float[] got = actual.get(name);
                    assertEquals(want.length, got.length, label + " output " + name + " length");
                    for (int i = 0; i < want.length; i++) {
                        assertSameBits(want[i], got[i],
                                label + " output " + name + " element " + i + " at iteration " + iteration);
                    }
                }
            }
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled());
            if (mode == GraphExecutionMode.MLX) {
                assumeTrue(handle.availableBackends().contains("MLX"),
                        "MLX is not available in this build: " + handle.availableBackends());
            }
            Set<String> fusedOps = new HashSet<>();
            int fusedSegments = 0;
            for (int i = 0; i < handle.numSegments(); i++) {
                if (!handle.segmentCompiledBackend(i).contains(backend)) continue;
                String audit = handle.segmentCompilationAudit(i);
                JsonObject segment = new JsonParser().parse(audit).getAsJsonObject();
                assertFalse(segment.get("compilationFailed").getAsBoolean(), audit);
                assertTrue(segment.get("executionCount").getAsInt() >= 1, audit);
                fusedSegments++;
                if (segment.has("operations")) {
                    JsonArray operations = segment.getAsJsonArray("operations");
                    for (JsonElement element : operations) {
                        JsonObject operation = element.getAsJsonObject();
                        if (operation.get("wasCompiled").getAsBoolean()) {
                            fusedOps.add(operation.get("opName").getAsString());
                        }
                    }
                }
            }
            LaneUnderTest lane = lane(mode);
            for (Map.Entry<String, LaneOp> held : heldRows.entrySet()) {
                String opName = sd.getVariableOutputOp(held.getKey()).opName();
                String row = held.getValue().spec;
                String verdict = lane.coverageVerdict(row, DataType.FLOAT);
                lane.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(), null,
                        lane.coverageContext(label, row, DataType.FLOAT, verdict));
            }
            return new Run(actual, fusedOps, fusedSegments);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static float[] runCompiled(Op op) {
        return run(op.name(), GraphExecutionMode.NVRTC_JIT, NVRTC, () -> graph(op), inputs(op), Map.of("op", op.row)).out();
    }

    private static Run runPtx(Op op) {
        return run("PTX " + op, GraphExecutionMode.PTX_JIT, PTX, () -> graph(op), inputs(op), Map.of("op", op.row));
    }

    private static Built powGraph(double exponent) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, N);
        // This overload is the one-input legacy scalar pow, not custom Pow(x,y).
        SDVariable value = sd.math().pow("op", x, exponent);
        sd.identity("out", negations(sd, value, "neg", 12));
        sd.setOutputs("out");
        return new Built(sd, "out");
    }

    private static Built binaryPowGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, N);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, N);
        SDVariable value = sd.math().pow("op", x, y);
        sd.identity("out", negations(sd, value, "neg", 12));
        sd.setOutputs("out");
        return new Built(sd, "out");
    }

    private static Map<String, INDArray> powInputs() {
        Map<String, INDArray> in = new HashMap<>();
        in.put("x", Nd4j.createFromArray(fill(NAN, INF, -INF, 0f, -0f,
                -2f, -1f, 1f, 2f, 0.5f, -0.5f, Float.MIN_VALUE, Float.MIN_NORMAL,
                1e-20f, 1e20f, Float.MAX_VALUE)));
        return in;
    }

    private static void requireUnaryPow(GraphExecutionMode mode, String backend) {
        for (double exponent : new double[] {0.0, -0.0, 2.0, 3.0, -3.0, 0.5, 0.37,
                Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
            Run result = run(backend + " scalar pow exponent=" + exponent, mode, backend,
                    () -> powGraph(exponent), powInputs(), Map.of("op", LaneOp.SCALAR_POW));
            assertFalse(result.fusedOps.contains("Pow"), "unary pow must not become binary Pow");
        }
    }

    @Test
    void legacyScalarPowIsBitExactAndActuallyNvrtcCompiled() {
        requireUnaryPow(GraphExecutionMode.NVRTC_JIT, NVRTC);
    }

    @Test
    void legacyScalarPowIsBitExactAndActuallyMlxCompiled() {
        requireUnaryPow(GraphExecutionMode.MLX, "MLX");
    }

    @Test
    void binaryPowRemainsDistinctAndActuallyNvrtcCompiled() {
        Map<String, INDArray> in = powInputs();
        in.put("y", Nd4j.createFromArray(fill(0f, 2f, 3f, -3f, 0.5f, 0.37f, NAN, INF, -INF)));
        Run result = run("binary Pow", GraphExecutionMode.NVRTC_JIT, NVRTC,
                NvrtcEagerMathParityTest::binaryPowGraph, in, Map.of("op", LaneOp.POW));
        assertFalse(result.fusedOps.contains("pow"), "binary Pow must not become unary pow");
    }

    @Test
    void legacyScalarPowIsBitExactAndActuallyPtxCompiled() {
        // Reuses requireUnaryPow's full exponent sweep (0.0, -0.0, 2.0, 3.0, -3.0, 0.5, 0.37, NaN,
        // +-Inf) crossed with powInputs()'s base set (which includes 0f, -0f and negative bases
        // -2f/-1f/-0.5f), so this already exercises 0^0, 0^neg, negative base with an integer
        // exponent, and negative base with a non-integer exponent -- every combination is
        // bit-compared against eager native and held to the registry's verdict inside run().
        requireUnaryPow(GraphExecutionMode.PTX_JIT, PTX);
    }

    @Test
    void expClampsLikeSdExp() {
        float[] out = runCompiled(Op.EXP);
        assertSameBits(out[1], out[0], "exp(100) must equal exp(88) (sd_exp clamps to 88)");
        assertSameBits(out[1], out[2], "exp(+inf) must equal exp(88) (sd_exp clamps to 88)");
        assertTrue(Float.isFinite(out[0]), "exp(100) must not overflow: " + out[0]);
        assertSameBits(out[4], out[3], "exp(-100) must equal exp(-88) (sd_exp clamps to -88)");
        assertSameBits(out[4], out[5], "exp(-inf) must equal exp(-88) (sd_exp clamps to -88)");
        assertTrue(out[3] > 0f, "exp(-100) clamps to exp(-88) > 0: " + out[3]);
        assertSameBits(1f, out[8], "exp(0)");
        assertSameBits(1f, out[9], "exp(-0)");
        assertTrue(Float.isNaN(out[14]), "exp(NaN) stays NaN");
    }

    @Test
    void logUsesEpsilonForZeroLikeSdLog() {
        float[] out = runCompiled(Op.LOG);
        assertSameBits(out[1], out[0], "log(0) must equal log(1e-5f) (sd_log epsilon)");
        assertSameBits(out[1], out[2], "log(-0) must equal log(1e-5f) (sd_log epsilon)");
        assertTrue(Float.isFinite(out[0]), "log(0) must not be -inf: " + out[0]);
        assertSameBits(0f, out[3], "log(1)");
        assertTrue(Float.isNaN(out[6]), "log(-1) is NaN");
        assertSameBits(INF, out[7], "log(+inf)");
    }

    @Test
    void divideIsIeee() {
        assertIeeeDivide(runCompiled(Op.DIVIDE));
    }

    private static void assertIeeeDivide(float[] out) {
        assertSameBits(INF, out[0], "1 / 0");
        assertSameBits(-INF, out[1], "-1 / 0");
        assertTrue(Float.isNaN(out[2]), "0 / 0 is NaN, got " + out[2]);
        assertSameBits(1f / 3f, out[3], "1 / 3 is correctly rounded");
        assertSameBits(2f / 3f, out[4], "2 / 3 is correctly rounded");
        assertSameBits(1e30f / 1e-10f, out[5], "1e30 / 1e-10 overflows to +inf like IEEE division");
        assertSameBits(-7f / 9f, out[6], "-7 / 9 is correctly rounded");
        assertTrue(Float.isNaN(out[7]), "0 / -0 is NaN, got " + out[7]);
        assertSameBits(-INF, out[8], "5 / -0");
    }

    /** sd_max(a, b) = a > b ? a : b: NaN only propagates from the second operand. */
    private static void assertSdMaxNaN(float[] out) {
        assertSameBits(1f, out[0], "maximum(NaN, 1) = 1 (NaN > 1 is false, so b)");
        assertTrue(Float.isNaN(out[1]), "maximum(1, NaN) = NaN (1 > NaN is false, so b)");
        assertTrue(Float.isNaN(out[2]), "maximum(NaN, NaN) = NaN");
        assertSameBits(-INF, out[3], "maximum(NaN, -inf) = -inf");
        assertTrue(Float.isNaN(out[4]), "maximum(-inf, NaN) = NaN");
        assertSameBits(-0f, out[7], "maximum(0, -0) = -0 (0 > -0 is false, so b)");
        assertSameBits(0f, out[8], "maximum(-0, 0) = 0");
    }

    /** sd_min(a, b) = a < b ? a : b: NaN only propagates from the second operand. */
    private static void assertSdMinNaN(float[] out) {
        assertSameBits(1f, out[0], "minimum(NaN, 1) = 1 (NaN < 1 is false, so b)");
        assertTrue(Float.isNaN(out[1]), "minimum(1, NaN) = NaN (1 < NaN is false, so b)");
        assertTrue(Float.isNaN(out[2]), "minimum(NaN, NaN) = NaN");
        assertSameBits(-INF, out[3], "minimum(NaN, -inf) = -inf");
        assertTrue(Float.isNaN(out[4]), "minimum(-inf, NaN) = NaN");
        assertSameBits(-0f, out[7], "minimum(0, -0) = -0 (0 < -0 is false, so b)");
        assertSameBits(0f, out[8], "minimum(-0, 0) = 0");
    }

    private static void assertNaNKept(float[] out, String op) {
        assertTrue(Float.isNaN(out[0]), op + "(NaN) stays NaN, got " + out[0]);
        assertTrue(Float.isNaN(out[1]), op + "(-NaN) stays NaN, got " + out[1]);
    }

    @Test
    void maximumHandlesNaNLikeSdMax() {
        assertSdMaxNaN(runCompiled(Op.MAXIMUM));
    }

    @Test
    void minimumHandlesNaNLikeSdMin() {
        assertSdMinNaN(runCompiled(Op.MINIMUM));
    }

    @Test
    void hardSigmoidKeepsNaN() {
        float[] out = runCompiled(Op.HARD_SIGMOID);
        assertNaNKept(out, "hard_sigmoid");
        assertSameBits(1f, out[2], "hard_sigmoid(+inf)");
        assertSameBits(0f, out[3], "hard_sigmoid(-inf)");
    }

    @Test
    void hardTanhKeepsNaN() {
        float[] out = runCompiled(Op.HARD_TANH);
        assertNaNKept(out, "hardtanh");
        assertSameBits(1f, out[2], "hardtanh(+inf)");
        assertSameBits(-1f, out[3], "hardtanh(-inf)");
    }

    @Test
    void broadcastOperandUsesItsOwnStrides() {
        Run run = run("broadcast", GraphExecutionMode.NVRTC_JIT, NVRTC,
                NvrtcEagerMathParityTest::broadcastGraph, broadcastInputs(), Map.of("op", LaneOp.ADD, "op2", LaneOp.MULTIPLY));
        assertEquals(ROWS * COLS, run.out().length);
    }

    @Test
    void everyRequestedOutputSlotIsWritten() {
        run("multi-output", GraphExecutionMode.NVRTC_JIT, NVRTC,
                NvrtcEagerMathParityTest::multiOutputGraph, multiOutputInputs(), Map.of("a", LaneOp.MULTIPLY));
    }

    // ── PTX template backend ────────────────────────────────────────────────

    @Test
    void ptxFusesExpBitExact() {
        // PtxLibmModule splices a separately-NVRTC-compiled expf/exp .visible .func
        // body ahead of the stage entries (never the raw PTX .approx ex2 instruction), so an
        // admitted exp still matches eager bit for bit, including sd_exp's clamp behavior and
        // NaN/Inf/+-0/denormal edges (see inputs(Op.EXP)).
        float[] out = runPtx(Op.EXP).out();
        assertSameBits(out[1], out[0], "exp(100) must equal exp(88) (sd_exp clamps to 88)");
        assertSameBits(out[1], out[2], "exp(+inf) must equal exp(88) (sd_exp clamps to 88)");
        assertSameBits(out[4], out[3], "exp(-100) must equal exp(-88) (sd_exp clamps to -88)");
        assertSameBits(out[4], out[5], "exp(-inf) must equal exp(-88) (sd_exp clamps to -88)");
        assertSameBits(1f, out[8], "exp(0)");
        assertSameBits(1f, out[9], "exp(-0)");
        assertTrue(Float.isNaN(out[14]), "exp(NaN) stays NaN");
    }

    @Test
    void ptxFusesLogBitExact() {
        // Same splice mechanism as exp: the PTX lane's spliced logf/log body must match eager
        // bit for bit, including sd_log's zero-epsilon substitution and the NaN/+-0/+inf/
        // denormal/overflow-boundary edges (see inputs(Op.LOG)).
        float[] out = runPtx(Op.LOG).out();
        assertSameBits(out[1], out[0], "log(0) must equal log(1e-5f) (sd_log epsilon)");
        assertSameBits(out[1], out[2], "log(-0) must equal log(1e-5f) (sd_log epsilon)");
        assertSameBits(0f, out[3], "log(1)");
        assertTrue(Float.isNaN(out[6]), "log(-1) is NaN");
        assertSameBits(INF, out[7], "log(+inf)");
    }

    @Test
    void ptxDivideIsIeee() {
        assertIeeeDivide(runPtx(Op.DIVIDE).out());
    }

    @Test
    void ptxMaximumHandlesNaNLikeSdMax() {
        assertSdMaxNaN(runPtx(Op.MAXIMUM).out());
    }

    @Test
    void ptxMinimumHandlesNaNLikeSdMin() {
        assertSdMinNaN(runPtx(Op.MINIMUM).out());
    }

    @Test
    void ptxHardSigmoidAndHardTanhKeepNaN() {
        assertNaNKept(runPtx(Op.HARD_SIGMOID).out(), "hard_sigmoid");
        assertNaNKept(runPtx(Op.HARD_TANH).out(), "hardtanh");
    }

    @Test
    void ptxBroadcastAndMultipleOutputs() {
        Run broadcast = run("PTX broadcast", GraphExecutionMode.PTX_JIT, PTX,
                NvrtcEagerMathParityTest::broadcastGraph, broadcastInputs(), Map.of("op", LaneOp.ADD, "op2", LaneOp.MULTIPLY));
        assertEquals(ROWS * COLS, broadcast.out().length);
        run("PTX multi-output", GraphExecutionMode.PTX_JIT, PTX,
                NvrtcEagerMathParityTest::multiOutputGraph, multiOutputInputs(), Map.of("a", LaneOp.MULTIPLY));
    }
}
