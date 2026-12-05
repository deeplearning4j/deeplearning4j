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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * oneDNN Graph partition-count gate.
 *
 * <p>{@code OneDnnGraphBackend.cpp}'s {@code compileSegment} already logs the partition count on
 * every cache-miss compile: {@code DSP_DIAG(COMPILE, "OneDnnGraphBackend::compileSegment [%d-%d]:
 * SUCCESS partitions=%d fusionRules=[...]", ...)}. No new diagnostic line is needed -- this test
 * reuses that existing one, enabling the {@code COMPILE} category at {@code LEVEL_FULL}
 * (via the Java {@code DspDiagnostics} wrapper, {@code org.nd4j.autodiff.samediff.diagnostics};
 * no Maven {@code -D} flags or JNI/preset changes needed) and parsing
 * {@code getJsonReport()}'s escaped {@code "message"} text for the {@code partitions=N} value. No
 * native code or header was touched for this test. Every operation must have a oneDNN
 * {@code wasCompiled && !isNativeHandled} audit entry: the lane is a delegation lane (ADR-0184) that
 * supplies no native region and runs no op natively.
 *
 * <p>relu after an in-partition producer is the one place the partition count rises above the
 * plain-matmul baseline. oneDNN Graph fuses a {@code Maximum(threshold, x)} that follows its
 * producer as a post-op that returns the threshold on NaN (verified against this build's real
 * libdnnl.a via a direct probe), which is not native relu's NaN rule, and the exact
 * {@code Select(GreaterEqual)} form never fuses. So the lane keeps the produced value out of the
 * Maximum's partition: {@code OneDnnGraphBackend::buildGraph} opens a new {@code dnnl::graph::graph}
 * island at the relu, whose input is then a partition input no post-op fusion can bind. The relu is
 * its own vendor partition after the producer's single partition -- one extra partition, never a
 * native supply. Dyadic operands keep all contractions exact, so every replay is compared
 * bit-for-bit with helpers-off native execution.
 *
 * <p>Every case uses the exact same shapes ({@code M=8, K=16, N=6}) as the sibling matmul-argument
 * regression ({@code OneDnnGraphMatmulArgumentsTest}) and the
 * same {@code Mmul(sd, x, w, alpha, beta, transposeX, transposeY)} construction, so every case is
 * structurally comparable to the plain-MatMul baseline computed fresh in each test method.
 *
 * <p>{@code sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN)} is a
 * legitimate direct force (oneDNN, unlike OpenVINO, is directly selectable) -- this never forces
 * {@code SLOT_BY_SLOT} and never disables DSP.
 */
@Tag("dsp")
class OneDnnGraphPartitionCountGateTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;

    private static final Pattern PARTITIONS_LINE =
            Pattern.compile("compileSegment \\[(\\d+)-(\\d+)\\]: SUCCESS partitions=(\\d+)");
    // The vendor fusion rules that fired for one compiled segment (OneDnnGraphKernelExprLane.cpp's
    // oneDnnApplyFusionRules): comma-separated "RULE:count" entries.
    private static final Pattern FUSION_RULES_LINE =
            Pattern.compile("compileSegment \\[\\d+-\\d+\\]: SUCCESS partitions=\\d+ fusionRules=\\[([^\\]]*)\\]");

    private boolean previousDsp;
    private boolean previousHelpers;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "oneDNN Graph is a CPU/native-backend lane");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN");
        Nd4j.getEnvironment().allowHelpers(false);
        // FUSION: a partition-count failure report then shows whether the bias chain formed.
        DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.FUSION);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        DspDiagnostics.setCategories(DspDiagnostics.NONE);
    }

    @Test
    void matmulReluKeepsTheMatmulInExactlyOnePartition() {
        int baseline = partitionsFor(matmulGraph(1.0, 0.0), "plain matmul (baseline)");
        int relu = partitionsFor(matmulReluGraph(), "matmul+relu");
        assertEquals(1, baseline, "a plain matmul compiles to exactly 1 oneDNN partition");
        assertEquals(baseline + 1, relu,
                "matmul+relu must keep the matmul in its own 1 partition and compile the relu as the one extra "
                        + "partition (an ordered Maximum never fuses as a post-op of its producer)");
    }

    @Test
    void alphaScaledAndAlphaBetaMatmulAddNoExtraPartitionsVsPlainMatmul() {
        int baseline = partitionsFor(matmulGraph(1.0, 0.0), "plain matmul (baseline)");
        int alphaOnly = partitionsFor(matmulGraph(2.0, 0.0), "matmul*alpha");
        int alphaBeta = partitionsFor(matmulGraph(-0.5, -1.0), "alpha/beta matmul composition");
        assertEquals(baseline, alphaOnly,
                "alpha-scaled matmul must not add partitions vs plain matmul (baseline=" + baseline + ")");
        assertEquals(baseline, alphaBeta,
                "alpha/beta matmul composition must not add partitions vs plain matmul (baseline=" + baseline + ")");
    }

    @Test
    void matmulBiasReluKeepsTheBiasFusedWithNoExtraPartitionsVsPlainMatmul() {
        int baseline = partitionsFor(matmulGraph(1.0, 0.0), "plain matmul (baseline)");
        int biasRelu = partitionsFor(matmulBiasReluGraph(), "matmul+bias+relu");
        assertEquals(baseline + 1, biasRelu,
                "matmul+bias must stay fused into the matmul's one partition ahead of relu, and relu is the one "
                        + "extra partition (baseline=" + baseline + ")");
    }

    /**
     * EVALUATES_EPILOGUE: the shared epilogue evaluates beta in its computation dtype before
     * multiplying it by the framework output's zero. Its multiply and add must remain in the same
     * partition as the contraction, not a second pass that reads a previous replay's output.
     */
    @Test
    void positiveBetaMatmulAddNoExtraPartitionsVsPlainMatmul() {
        int baseline = partitionsFor(matmulGraph(1.0, 0.0), "plain matmul (baseline)");
        int positiveBetaOnly = partitionsFor(matmulGraph(1.0, 0.5), "matmul+beta(+0.5) epilogue add");
        int positiveBetaWithAlpha = partitionsFor(matmulGraph(-0.5, 2.0), "matmul+alpha(-0.5)+beta(+2.0) epilogue add");
        assertEquals(baseline, positiveBetaOnly,
                "beta-only (positive, non-elided) matmul epilogue add must not add partitions vs plain matmul "
                        + "(baseline=" + baseline + ")");
        assertEquals(baseline, positiveBetaWithAlpha,
                "alpha+beta (positive beta, non-elided) matmul epilogue add must not add partitions vs plain "
                        + "matmul (baseline=" + baseline + ")");
    }

    /**
     * Same point as {@link #positiveBetaMatmulAddNoExtraPartitionsVsPlainMatmul} but with a relu
     * neighbour, mirroring {@link #matmulBiasReluKeepsTheBiasFusedWithNoExtraPartitionsVsPlainMatmul}'s
     * shape: the non-elided beta epilogue Add must stay in the matmul's single partition ahead of the
     * relu, which is the one extra partition of its own island.
     */
    @Test
    void positiveBetaMatmulReluKeepsTheEpilogueFusedWithNoExtraPartitionsVsPlainMatmul() {
        int baseline = partitionsFor(matmulGraph(1.0, 0.0), "plain matmul (baseline)");
        int betaRelu = partitionsFor(matmulBetaReluGraph(), "matmul+beta(+0.5) epilogue add+relu");
        assertEquals(baseline + 1, betaRelu,
                "matmul+beta epilogue add must stay fused into the matmul's one partition ahead of relu, and relu "
                        + "is the one extra partition (baseline=" + baseline + ")");
    }

    /**
     * The vendor fusion rule for a matrix product's element-wise consumers (ADR-0184: fusion is a lowering
     * rule over consecutive listed ops, not a primitive) reports itself on the compile line. An
     * alpha-scaled matmul emits {@code MatMul -> Multiply(alpha)} in one slot's program, so the
     * {@code MATMUL_POST_OPS} rule recognizes the chain, and the library fuses it into the one partition.
     */
    @Test
    void alphaScaledMatmulReportsTheMatmulPostOpFusionRule() {
        partitionsFor(matmulGraph(2.0, 0.0), "matmul*alpha");
        String json = DspDiagnostics.getJsonReport();
        Matcher m = FUSION_RULES_LINE.matcher(json);
        assertTrue(m.find(), "no 'compileSegment [..]: SUCCESS partitions=N fusionRules=[..]' event found. Report:\n"
                + json);
        do {
            assertTrue(m.group(1).contains("MATMUL_POST_OPS:1"),
                    "the alpha-scaled matmul's MatMul -> Multiply chain must fire the MATMUL_POST_OPS fusion rule on "
                            + "every compile. fusionRules=[" + m.group(1) + "]");
        } while (m.find());
    }

    @ParameterizedTest(name = "beta={0}")
    @ValueSource(doubles = {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
            Double.MAX_VALUE, -Double.MAX_VALUE})
    void exceptionalBetaEpilogueStaysInExactlyOnePartition(double beta) {
        assertEquals(1, partitionsFor(matmulGraph(-0.5, beta), "exceptional beta=" + beta));
    }

    // ── Graph construction ──────────────────────────────────────────────────

    private static final class Built {
        final SameDiff sd;
        final Map<String, INDArray> inputs;
        final String outputName;
        final int operations;
        // The vendor partitions the segment compiles to on every compile: one for the producer chain, plus one per
        // relu whose input an in-island producer computes (the lane opens a new island there so the Maximum's
        // operand order is never rebound by a post-op fusion).
        final int expectedPartitions;

        Built(SameDiff sd, Map<String, INDArray> inputs, String outputName, int operations, int expectedPartitions) {
            this.sd = sd;
            this.inputs = inputs;
            this.outputName = outputName;
            this.operations = operations;
            this.expectedPartitions = expectedPartitions;
        }
    }

    private static Built matmulGraph(double alpha, double beta) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, M, K);
        SDVariable w = sd.var("w", dyadic(K, N, 3));
        new Mmul(sd, x, w, alpha, beta, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", dyadic(M, K, 7));
        return new Built(sd, inputs, "out", 1, 1);
    }

    private static Built matmulReluGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, M, K);
        SDVariable w = sd.var("w", dyadic(K, N, 3));
        SDVariable product = new Mmul(sd, x, w, 1.0, 0.0, false, false).outputVariable();
        sd.nn().relu(product, 0.0).rename("out");
        sd.setOutputs("out");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", dyadic(M, K, 7));
        return new Built(sd, inputs, "out", 2, 2);
    }

    private static Built matmulBetaReluGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, M, K);
        SDVariable w = sd.var("w", dyadic(K, N, 3));
        // The shared beta*zero epilogue precedes the relu in the same partition.
        SDVariable product = new Mmul(sd, x, w, 1.0, 0.5, false, false).outputVariable();
        sd.nn().relu(product, 0.0).rename("out");
        sd.setOutputs("out");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", dyadic(M, K, 7));
        return new Built(sd, inputs, "out", 2, 2);
    }

    private static Built matmulBiasReluGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, M, K);
        SDVariable w = sd.var("w", dyadic(K, N, 3));
        SDVariable bias = sd.var("bias", dyadic(1, N, 11).reshape(N));
        SDVariable product = new Mmul(sd, x, w, 1.0, 0.0, false, false).outputVariable();
        sd.nn().relu(product.add(bias), 0.0).rename("out");
        sd.setOutputs("out");
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", dyadic(M, K, 7));
        return new Built(sd, inputs, "out", 3, 2);
    }

    // ── Execution / partition-count extraction ─────────────────────────────

    private static int partitionsFor(Built built, String context) {
        SameDiff sd = built.sd;
        try {
            INDArray expected;
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff reference = sd.dup()) {
                expected = reference.output(built.inputs, built.outputName).get(built.outputName).dup();
            }
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.ONEDNN);
            DspDiagnostics.clear();

            for (int iteration = 0; iteration < 3; iteration++) {
                INDArray actual = sd.output(built.inputs, built.outputName).get(built.outputName);
                assertExact(expected, actual, context + " iteration=" + iteration);
            }
            assertFullyCompiled(sd.dsp(), built.operations, context);
            String json = DspDiagnostics.getJsonReport();
            return compiledPartitionCount(json, built.expectedPartitions, context);
        } finally {
            sd.close();
        }
    }

    private static int compiledPartitionCount(String json, int expectedPartitions, String context) {
        Matcher m = PARTITIONS_LINE.matcher(json);
        assertTrue(m.find(), context + ": no 'compileSegment [..]: SUCCESS partitions=' event found in "
                + "the DSP diagnostics JSON (COMPILE category/LEVEL_FULL). Report:\n" + json);
        int count = Integer.parseInt(m.group(3));
        // Lifecycle sealing may recompile the same segment. Every such artifact must retain the same
        // partitions; the final audit independently proves there is only one graph segment.
        do {
            assertEquals(expectedPartitions, Integer.parseInt(m.group(3)),
                    context + ": must compile to exactly " + expectedPartitions
                            + " vendor partition(s) on every compile. Report:\n" + json);
        } while (m.find());
        return count;
    }

    private static void assertFullyCompiled(DspHandle handle, int expectedOperations, String context) {
        assertTrue(handle.isCompiled(), context + ": DSP plan is not compiled");
        assertEquals(1, handle.numSegments(), context + ": this graph must remain one segment");
        int compiledOperations = 0;
        for (int s = 0; s < handle.numSegments(); s++) {
            String json = handle.segmentCompilationAudit(s);
            assertTrue(json != null && !json.isEmpty(), context + ": missing segment " + s + " audit");
            JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
            assertTrue(audit.has("compiledByBackend")
                            && audit.get("compiledByBackend").getAsString().contains("OneDNN"),
                    context + ": wrong segment owner: " + json);
            assertTrue(audit.has("operations"), context + ": missing operation audit: " + json);
            for (JsonElement entry : audit.getAsJsonArray("operations")) {
                JsonObject op = entry.getAsJsonObject();
                // A delegation lane (ADR-0184) compiles every slot it admits into a vendor partition and runs no
                // op natively: no entry is native-handled, not even relu after an in-island producer.
                assertTrue(op.get("wasCompiled").getAsBoolean() && !op.get("isNativeHandled").getAsBoolean(),
                        context + ": a native supply is not vendor compilation: " + op);
                compiledOperations++;
            }
        }
        assertEquals(expectedOperations, compiledOperations, context + ": incomplete compilation audit");
    }

    private static void assertExact(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        float[] e = expected.dup('c').data().asFloat();
        float[] a = actual.dup('c').data().asFloat();
        for (int i = 0; i < e.length; i++) {
            if (Float.isNaN(e[i])) {
                assertTrue(Float.isNaN(a[i]), context + ": element " + i + " must remain NaN");
            } else {
                assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                        context + ": element " + i + " differs from native");
            }
        }
    }

    // All products, sums, alpha scales and bias adds are representable exactly in FLOAT32.
    // This fixture cannot hide a storage-rounding regression behind a contraction tolerance.
    private static INDArray dyadic(long rows, long columns, int phase) {
        float[] values = new float[Math.toIntExact(rows * columns)];
        for (int i = 0; i < values.length; i++) values[i] = ((i + phase) % 17 + 1) * 0.0625f;
        return Nd4j.createFromArray(values).reshape(rows, columns);
    }
}
