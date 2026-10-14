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
package org.nd4j.autodiff.samediff.dsp;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.BatchNorm;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Pooling2DType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * DSP + OpenVINO accuracy isolation tests.
 *
 * Builds small self-contained SameDiff graphs, runs them with DSP+OpenVINO
 * (AUTO mode) and without DSP (EAGER mode), and compares outputs numerically.
 * Each test isolates a single op pattern to pinpoint where accuracy diverges.
 *
 * <p>Run a single test:
 * <pre>
 * cd platform-tests && mvn test \
 *   -Dtest=DspOpenVinoAccuracyTest#testMatmulChain \
 *   -Dbackend.artifactId=nd4j-native \
 *   2>&1 | tee /tmp/ov-accuracy.log
 * </pre>
 */
@Slf4j
@DisplayName("DSP OpenVINO Accuracy Isolation Tests")
@Tag("dsp")
public class DspOpenVinoAccuracyTest {

    private static final double ABS_TOL = 1e-4;
    private static final double REL_TOL = 1e-3;
    // Warm up + freeze iterations: 2 warmup + multiple frozen to catch drift
    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;

    private static boolean isNativeBackend() {
        return Nd4j.getBackend().getClass().getName().toLowerCase().contains("native")
            || Nd4j.getBackend().getClass().getName().toLowerCase().contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO tests require the CPU/native backend");
        System.setProperty(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL");
        System.setProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");
    }

    @AfterEach
    void tearDown() {
        System.clearProperty(ND4JSystemProperties.DSP_DIAGNOSTICS);
        System.clearProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    /** Run the graph in EAGER mode (no DSP) to get the reference output. */
    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, outputs);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    /** Run the graph in AUTO mode (DSP + OpenVINO) for WARMUP_ITERS + FROZEN_ITERS, return last output. */
    private Map<String, INDArray> runDsp(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> result = null;
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, outputs);
        }
        return result;
    }

    /** Compare two output maps element-wise with tolerance. */
    private void assertOutputsMatch(String testName,
                                    Map<String, INDArray> expected,
                                    Map<String, INDArray> actual) {
        for (String key : expected.keySet()) {
            INDArray exp = expected.get(key);
            INDArray act = actual.get(key);
            assertNotNull(act, testName + ": missing output '" + key + "' from DSP run");

            // Shape check
            assertTrue(exp.equalShapes(act),
                    String.format("%s output '%s': shape mismatch — expected %s got %s",
                            testName, key, java.util.Arrays.toString(exp.shape()),
                            java.util.Arrays.toString(act.shape())));

            // Numerical check
            double maxAbsDiff = exp.sub(act).amaxNumber().doubleValue();
            double maxExpVal = exp.amaxNumber().doubleValue();
            double relErr = maxExpVal > 1e-10 ? maxAbsDiff / maxExpVal : maxAbsDiff;

            log.info("{} output '{}': maxAbsDiff={} relErr={} maxVal={}",
                    testName, key, maxAbsDiff, relErr, maxExpVal);

            if (maxAbsDiff > ABS_TOL && relErr > REL_TOL) {
                // Print first few values for debugging
                long n = Math.min(10, exp.length());
                INDArray expFlat = exp.dup().reshape(-1);
                INDArray actFlat = act.dup().reshape(-1);
                StringBuilder expStr = new StringBuilder("[");
                StringBuilder actStr = new StringBuilder("[");
                for (long j = 0; j < n; j++) {
                    if (j > 0) { expStr.append(", "); actStr.append(", "); }
                    expStr.append(expFlat.getFloat(j));
                    actStr.append(actFlat.getFloat(j));
                }
                expStr.append("]");
                actStr.append("]");
                log.error("{} ACCURACY FAILURE output '{}': maxAbsDiff={} relErr={}",
                        testName, key, maxAbsDiff, relErr);
                log.error("  expected first {}: {}", n, expStr);
                log.error("  actual   first {}: {}", n, actStr);
                fail(String.format("%s output '%s': accuracy exceeded tolerance — " +
                                "maxAbsDiff=%.6f relErr=%.6f (abs_tol=%.6f rel_tol=%.6f)",
                        testName, key, maxAbsDiff, relErr, ABS_TOL, REL_TOL));
            }
        }
    }

    // ── Test 1: Simple matmul chain ─────────────────────────────────────────

    /**
     * x -> matmul(W0) -> relu -> matmul(W1) -> output
     * Exercises: matmul, relu — basic ops that OpenVINO should handle perfectly.
     */
    @Test
    void testMatmulChain() {
        int batch = 1, inDim = 128, hidden = 256;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, inDim);
        SDVariable w0 = sd.var("w0", Nd4j.randn(DataType.FLOAT, inDim, hidden).muli(0.02));
        SDVariable w1 = sd.var("w1", Nd4j.randn(DataType.FLOAT, hidden, inDim).muli(0.02));
        SDVariable h = sd.nn.relu("h", sd.mmul("mm0", x, w0), 0);
        SDVariable y = sd.mmul("y", h, w1);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, inDim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testMatmulChain", expected, actual);

        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, "OpenVINO test produced no DSP segments");
        assertTrue(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                "AUTO x86 priority did not select OpenVINO: "
                        + handle.segmentCompiledBackend(0));
    }

    @Test
    @DisplayName("OpenVINO topology cache distinguishes equal-shape dataflow")
    void testTopologyCacheIncludesNormalizedWiring() {
        SameDiff first = SameDiff.create();
        SameDiff second = SameDiff.create();
        try {
            SDVariable firstInput = first.placeHolder("x", DataType.FLOAT, 1, 1, 16);
            SDVariable firstW1 = first.var("w1", Nd4j.randn(DataType.FLOAT, 16, 16));
            SDVariable firstW2 = first.var("w2", Nd4j.randn(DataType.FLOAT, 16, 8));
            SDVariable firstFlat = first.reshape("xflat", firstInput, 1, 16);
            SDVariable firstMm = first.mmul("mm1", firstFlat, firstW1);
            SDVariable firstResidual = firstFlat.add("residual", firstMm);
            first.mmul("out", firstResidual, firstW2);
            first.setOutputs("out");

            SDVariable secondInput = second.placeHolder("x", DataType.FLOAT, 1, 1, 16);
            SDVariable secondW1 = second.var("w1", Nd4j.randn(DataType.FLOAT, 16, 16));
            SDVariable secondW2 = second.var("w2", Nd4j.randn(DataType.FLOAT, 16, 8));
            SDVariable secondFlat = second.reshape("xflat", secondInput, 1, 16);
            SDVariable secondMm = second.mmul("mm1", secondFlat, secondW1);
            // Same op sequence and tensor shapes as the first graph, but a
            // different producer edge into add. The old cache key collided.
            SDVariable secondResidual = secondMm.add("residual", secondMm);
            second.mmul("out", secondResidual, secondW2);
            second.setOutputs("out");

            Map<String, INDArray> firstInputs = new LinkedHashMap<>();
            firstInputs.put("x", Nd4j.randn(DataType.FLOAT, 1, 1, 16));
            runDsp(first, firstInputs, "out");

            Map<String, INDArray> secondInputs = new LinkedHashMap<>();
            secondInputs.put("x", Nd4j.randn(DataType.FLOAT, 1, 1, 16));
            Map<String, INDArray> expected = runEager(second, secondInputs, "out");
            Map<String, INDArray> actual = runDsp(second, secondInputs, "out");
            assertOutputsMatch("testTopologyCacheIncludesNormalizedWiring", expected, actual);
            assertTrue(second.dsp().segmentCompiledBackend(0).contains("OpenVINO"));
        } finally {
            second.close();
            first.close();
        }
    }

    @Test
    @DisplayName("OpenVINO layout drift re-resolves before execution")
    void testSameShapeLayoutDriftFallsThroughBeforeExecution() {
        SameDiff sd = SameDiff.create();
        try {
            INDArray weights = Nd4j.randn(DataType.FLOAT, 4, 3);
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 2, 4);
            SDVariable weight = sd.var("weight", weights.dup());
            sd.mmul("out", input, weight);
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            INDArray cInput = Nd4j.create(DataType.FLOAT, new long[]{2, 4}, 'c').assign(0.5);
            Map<String, INDArray> cValues = Map.of("input", cInput);
            for (int execution = 0; execution < 7; ++execution) {
                sd.output(cValues, "out");
            }
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"));

            INDArray fInput = Nd4j.create(DataType.FLOAT, new long[]{2, 4}, 'f').assign(1.25);
            INDArray expected = fInput.mmul(weights);
            INDArray actual = sd.output(Map.of("input", fInput), "out").get("out");
            assertTrue(expected.equalsWithEps(actual, 1e-5),
                    "same-shape F-order rebind used a stale dense OpenVINO artifact");
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OneDNN"),
                    "non-dense input was not transferred to the exact-stride OneDNN tier: "
                            + sd.dsp().segmentCompiledBackend(0));
        } finally {
            sd.close();
        }
    }

    @Test
    @DisplayName("OpenVINO refreshes mutable FP16 promotion at a stable address")
    void testMutableFp16InputIsPromotedEveryExecution() {
        SameDiff sd = SameDiff.create();
        try {
            INDArray weights = Nd4j.ones(DataType.HALF, 4, 3);
            SDVariable input = sd.placeHolder("input", DataType.HALF, 2, 4);
            sd.mmul("out", input, sd.var("weight", weights));
            sd.setOutputs("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            INDArray stableInput = Nd4j.create(DataType.HALF, new long[]{2, 4}, 'c');
            double previousSum = Double.NaN;
            for (int execution = 1; execution <= 8; ++execution) {
                stableInput.assign(execution * 0.25);
                INDArray actual = sd.output(Map.of("input", stableInput), "out").get("out");
                double expectedSum = 2.0 * 3.0 * 4.0 * execution * 0.25;
                double actualSum = actual.sumNumber().doubleValue();
                assertTrue(Math.abs(expectedSum - actualSum) < 0.1,
                        "mutable FP16 promotion was stale at execution " + execution
                                + ": expected sum=" + expectedSum + " actual=" + actualSum);
                if (!Double.isNaN(previousSum)) {
                    assertTrue(Math.abs(actualSum - previousSum) > 0.1,
                            "mutable FP16 output did not change at execution " + execution);
                }
                previousSum = actualSum;
            }
            assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"));
        } finally {
            sd.close();
        }
    }

    // ── Test 2: RMSNorm ─────────────────────────────────────────────────────

    /**
     * x -> rms_norm(gamma) -> output
     * Exercises: rms_norm — common in transformer blocks, OpenVINO may decompose it.
     */
    @Test
    void testRmsNorm() {
        int batch = 1, seq = 4, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable y = sd.nn.rmsNorm("y", x, gamma, 1e-6);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testRmsNorm", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "rms_norm did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 3: RMSNorm + Matmul (transformer pre-attention block) ──────────

    /**
     * x -> rms_norm(gamma) -> matmul(W) -> output
     * Exercises: rms_norm -> matmul chain — the Q/K/V projection pattern.
     */
    @Test
    void testRmsNormMatmul() {
        int batch = 1, seq = 4, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        // Reshape [1,4,128] -> [4,128] for matmul, then back
        SDVariable flat = sd.reshape("flat", normed, batch * seq, dim);
        SDVariable proj = sd.mmul("proj", flat, w);
        SDVariable y = sd.reshape("y", proj, batch, seq, dim);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testRmsNormMatmul", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "rms_norm -> matmul chain did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 4: Dot product attention V2 (4D flash) ─────────────────────────

    /**
     * Q,K,V -> dot_product_attention_v2 -> output
     * 4D inputs: [batch, seq, heads, headDim]
     * This is the op that's native-deferred within OpenVINO segments.
     */
    @Test
    void testDotProductAttentionV2() {
        int batch = 1, seqQ = 4, seqKV = 4, heads = 4, headDim = 32;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, seqQ, heads, headDim);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable y = sd.nn.dotProductAttentionV2("y", q, v, k, null, null,
                scale, 0.0, false, false);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("q", Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, headDim).muli(0.1));
        inputs.put("k", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));
        inputs.put("v", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDotProductAttentionV2", expected, actual);

        // dot_product_attention_v2 is native-deferred (isNativeDeferredOp) and this graph is
        // a single-op segment, so canFuseSegment's "need >=1 OV-compilable (non-deferred) op"
        // rule correctly declines it -- there is nothing else in the segment to justify the
        // OV compile/dispatch overhead. Assert the decline explicitly so this stays a
        // meaningful (non-vacuous) check rather than silently depending on native fallback.
        DspHandle attnHandle = sd.dsp();
        if (attnHandle.numSegments() > 0) {
            assertFalse(attnHandle.segmentCompiledBackend(0).contains("OpenVINO"),
                    "a lone native-deferred dot_product_attention_v2 op must not be accepted as "
                            + "an OpenVINO segment: " + attnHandle.segmentCompiledBackend(0));
        }
    }

    // ── Test 5: Attention decode (seqQ=1) ───────────────────────────────────

    /**
     * Same as above but with seqQ=1 — the decode path.
     * This is the critical path for LLM token generation.
     */
    @Test
    void testAttentionDecode() {
        int batch = 1, seqQ = 1, seqKV = 8, heads = 4, headDim = 32;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, seqQ, heads, headDim);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable y = sd.nn.dotProductAttentionV2("y", q, v, k, null, null,
                scale, 0.0, true, false);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("q", Nd4j.randn(DataType.FLOAT, batch, seqQ, heads, headDim).muli(0.1));
        inputs.put("k", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));
        inputs.put("v", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAttentionDecode", expected, actual);

        // Same reasoning as testDotProductAttentionV2: a lone native-deferred attention op
        // has no companion op in the segment to justify OV compile overhead, so it must decline.
        DspHandle attnHandle = sd.dsp();
        if (attnHandle.numSegments() > 0) {
            assertFalse(attnHandle.segmentCompiledBackend(0).contains("OpenVINO"),
                    "a lone native-deferred dot_product_attention_v2 (decode) op must not be "
                            + "accepted as an OpenVINO segment: " + attnHandle.segmentCompiledBackend(0));
        }
    }

    // ── Test 6: Mini transformer layer (rmsNorm + QKV proj + attention + residual) ──

    /**
     * Minimal transformer attention layer:
     * x -> rms_norm -> Q,K,V projections -> attention -> output_proj -> add(residual) -> y
     *
     * This combines all the patterns from tests 2-5 into one graph that
     * resembles a single Qwen attention layer. If tests 1-5 pass but this
     * fails, the issue is in how OpenVINO handles the data flow between
     * native-deferred attention and the surrounding fused ops.
     */
    @Test
    void testMiniTransformerLayer() {
        int batch = 1, seq = 4, dim = 128, heads = 4;
        int headDim = dim / heads;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        // Input placeholder
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);

        // RMSNorm
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);

        // Q, K, V projections: [batch*seq, dim] @ [dim, dim] -> [batch*seq, dim]
        SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wk = sd.var("wk", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable wv = sd.var("wv", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));

        SDVariable flat = sd.reshape("flat", normed, batch * seq, dim);
        SDVariable qFlat = sd.mmul("qFlat", flat, wq);
        SDVariable kFlat = sd.mmul("kFlat", flat, wk);
        SDVariable vFlat = sd.mmul("vFlat", flat, wv);

        // Reshape to 4D: [batch, seq, heads, headDim]
        SDVariable q = sd.reshape("q", qFlat, batch, seq, heads, headDim);
        SDVariable k = sd.reshape("k", kFlat, batch, seq, heads, headDim);
        SDVariable v = sd.reshape("v", vFlat, batch, seq, heads, headDim);

        // Attention
        SDVariable attnOut = sd.nn.dotProductAttentionV2("attn", q, v, k, null, null,
                scale, 0.0, false, false);

        // Output projection: [batch*seq, dim] @ [dim, dim]
        SDVariable wo = sd.var("wo", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable attnFlat = sd.reshape("attnFlat", attnOut, batch * seq, dim);
        SDVariable proj = sd.mmul("proj", attnFlat, wo);
        SDVariable projReshaped = sd.reshape("projReshaped", proj, batch, seq, dim);

        // Residual connection
        SDVariable y = sd.math.add("y", x, projReshaped);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim).muli(0.1));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testMiniTransformerLayer", expected, actual);

        // Unlike the lone-attention tests above, this segment has non-deferred mappable ops
        // (rms_norm, reshape, matmul, add) alongside the native-deferred attention op, so
        // canFuseSegment's ovCompilableOps>=1 check is satisfied and the whole chain should
        // fuse into one OpenVINO island with attention executing via the native callback.
        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "mini transformer layer did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 7: Mini transformer decode (seqQ=1, frozen steady state) ───────

    /**
     * Same as test 6 but with seqQ=1 for decode and runs multiple iterations
     * to ensure the frozen fast path produces correct results over time.
     * This is the closest reproduction of the Qwen decode path.
     */
    @Test
    void testMiniTransformerDecode() {
        int batch = 1, seqQ = 1, seqKV = 8, dim = 128, heads = 4;
        int headDim = dim / heads;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seqQ, dim);
        SDVariable kIn = sd.placeHolder("kIn", DataType.FLOAT, batch, seqKV, heads, headDim);
        SDVariable vIn = sd.placeHolder("vIn", DataType.FLOAT, batch, seqKV, heads, headDim);

        // RMSNorm
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));
        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);

        // Q projection only (K,V come from cache)
        SDVariable wq = sd.var("wq", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable flat = sd.reshape("flat", normed, batch * seqQ, dim);
        SDVariable qFlat = sd.mmul("qFlat", flat, wq);
        SDVariable q = sd.reshape("q", qFlat, batch, seqQ, heads, headDim);

        // Attention with cached K,V
        SDVariable attnOut = sd.nn.dotProductAttentionV2("attn", q, vIn, kIn, null, null,
                scale, 0.0, true, false);

        // Output projection + residual
        SDVariable wo = sd.var("wo", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable attnFlat = sd.reshape("attnFlat", attnOut, batch * seqQ, dim);
        SDVariable proj = sd.mmul("proj", attnFlat, wo);
        SDVariable projReshaped = sd.reshape("projReshaped", proj, batch, seqQ, dim);
        SDVariable y = sd.math.add("y", x, projReshaped);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seqQ, dim).muli(0.1));
        inputs.put("kIn", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));
        inputs.put("vIn", Nd4j.randn(DataType.FLOAT, batch, seqKV, heads, headDim).muli(0.1));

        // Get reference
        Map<String, INDArray> expected = runEager(sd, inputs, "y");

        // Run DSP with more iterations to exercise frozen steady state
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> actual = null;
        for (int i = 0; i < WARMUP_ITERS + 10; i++) {
            actual = sd.output(inputs, "y");
            if (i == WARMUP_ITERS - 1) {
                // Check accuracy at the warmup boundary
                assertOutputsMatch("testMiniTransformerDecode[warmup_end]", expected, actual);
            }
        }
        // Check accuracy after many frozen iterations
        assertOutputsMatch("testMiniTransformerDecode[frozen_steady]", expected, actual);

        // Same fusion reasoning as testMiniTransformerLayer: non-deferred ops (rms_norm,
        // reshape, matmul, add) in the same segment justify compiling the whole decode
        // chain -- including the native-deferred attention op -- as one OpenVINO island.
        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "mini transformer decode did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 8: SiLU + multiply (swish_mul pattern) ─────────────────────────

    /**
     * x -> split -> (silu(a), b) -> multiply -> output
     * This is the MLP gate pattern in Qwen/LLaMA.
     */
    @Test
    void testSwishMulPattern() {
        int batch = 1, seq = 4, dim = 128;
        int halfDim = dim / 2;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);

        // Split into two halves along last dim
        SDVariable a = sd.stridedSlice("a", x,
                new long[]{0, 0, 0}, new long[]{batch, seq, halfDim}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);
        SDVariable b = sd.stridedSlice("b", x,
                new long[]{0, 0, halfDim}, new long[]{batch, seq, dim}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);

        // SiLU(a) * b
        SDVariable silu = sd.nn.sigmoid("sig", a).mul("silu", a);
        SDVariable y = silu.mul("y", b);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testSwishMulPattern", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "swish_mul pattern did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 9: Prefill → Decode shape transition ───────────────────────────

    /**
     * Run a graph first with seq=4 (prefill), then with seq=1 (decode).
     * Tests that the DSP plan correctly handles the shape transition and
     * doesn't produce stale/wrong outputs after resegmentation.
     */
    @Test
    void testPrefillToDecodeTransition() {
        int batch = 1, dim = 128;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, -1, dim);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, dim, dim).muli(0.02));
        SDVariable gamma = sd.var("gamma", Nd4j.ones(DataType.FLOAT, dim));

        SDVariable normed = sd.nn.rmsNorm("normed", x, gamma, 1e-6);
        // Flatten to 2D using -1 for dynamic batch*seq
        SDVariable flat = sd.reshape("flat", normed, -1, dim);
        SDVariable proj = sd.mmul("proj", flat, w);
        SDVariable y = sd.reshape("y", proj, batch, -1, dim);
        sd.setOutputs("y");

        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        // Phase 1: Prefill (seq=4)
        Map<String, INDArray> prefillInputs = new LinkedHashMap<>();
        prefillInputs.put("x", Nd4j.randn(DataType.FLOAT, batch, 4, dim));
        for (int i = 0; i < 3; i++) {
            sd.output(prefillInputs, "y");
        }

        // Phase 2: Decode (seq=1) — shape transition triggers resegment
        Map<String, INDArray> decodeInputs = new LinkedHashMap<>();
        decodeInputs.put("x", Nd4j.randn(DataType.FLOAT, batch, 1, dim));

        // Get reference for decode shape
        Map<String, INDArray> expected = runEager(sd, decodeInputs, "y");

        // Run DSP decode iterations
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);

        Map<String, INDArray> actual = null;
        for (int i = 0; i < 10; i++) {
            actual = sd.output(decodeInputs, "y");
        }
        assertOutputsMatch("testPrefillToDecodeTransition", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "post-resegment decode shape did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 10: Conv2D — layout / padding / weights-format matrix ─────────

    /**
     * NCHW conv2d with explicit bias, default (YXIO) weights format, VALID padding.
     */
    @Test
    void testConv2dNchwValidWithBias() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv2dNchwValidWithBias", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (NCHW, VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /**
     * NCHW conv2d, stride 2 SAME padding with an odd total-pad (asymmetric
     * begin/end padding: iH=iW=8, k=3, s=2 -> totalPad=1 -> pad_begin=0, pad_end=1).
     */
    @Test
    void testConv2dNchwSameAsymmetricPadding() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv2dNchwSameAsymmetricPadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (NCHW, SAME, asymmetric pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NHWC conv2d with explicit bias, VALID padding. */
    @Test
    void testConv2dNhwcValidWithBias() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NHWC)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv2dNhwcValidWithBias", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (NHWC, VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NCHW conv2d with weights laid out OIYX ([oC, iC, kH, kW]) instead of the default YXIO. */
    @Test
    void testConv2dWeightsFormatOIYX() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, oC, iC, kH, kW).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OIYX)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv2dWeightsFormatOIYX", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (OIYX weights) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NCHW conv2d with weights laid out OYXI ([oC, kH, kW, iC]). */
    @Test
    void testConv2dWeightsFormatOYXI() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, oC, kH, kW, iC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.OYXI)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv2dWeightsFormatOYXI", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d (OYXI weights) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 11: Conv3D (dispatched internally as "conv3d") ────────────────

    /** NDHWC conv3d with explicit bias, VALID padding. */
    @Test
    void testConv3dDefaultNdhwcValidWithBias() {
        int batch = 1, iC = 2, oC = 3, iD = 6, iH = 6, iW = 6, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iD, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(true)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();
        SDVariable y = sd.cnn.conv3d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iD, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv3dDefaultNdhwcValidWithBias", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv3d (NDHWC, VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** NDHWC conv3d, no bias, SAME padding. */
    @Test
    void testConv3dSamePadding() {
        int batch = 1, iC = 2, oC = 3, iD = 6, iH = 6, iW = 6, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iD, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, iC, oC).muli(0.1));
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(false)
                .paddingMode(PaddingMode.SAME)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();
        SDVariable y = sd.cnn.conv3d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iD, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv3dSamePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv3d (NDHWC, SAME) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 12: DepthwiseConv2D (multiplier > 1) ───────────────────────────

    @Test
    void testDepthwiseConv2dMultiplierNchw() {
        int batch = 1, iC = 2, multiplier = 3, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDepthwiseConv2dMultiplierNchw", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d (NCHW) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDepthwiseConv2dMultiplierNhwc() {
        int batch = 1, iC = 2, multiplier = 3, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NHWC)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDepthwiseConv2dMultiplierNhwc", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d (NHWC) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 13: MaxPool2D / AvgPool2D — padding / divisor / layout matrix ──

    /** maxpool2d, stride 2 SAME padding with an asymmetric total pad (see Conv2D SAME test above). */
    @Test
    void testMaxPool2dSameAsymmetricPadding() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.SAME)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.maxPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testMaxPool2dSameAsymmetricPadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "maxpool2d (SAME, asymmetric pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** avgpool2d, SAME padding, extraParam0=0 (exclude padding from the divisor). */
    @Test
    void testAvgPool2dSameExcludePadding() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.EXCLUDE_PADDING)
                .paddingMode(PaddingMode.SAME)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dSameExcludePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "avgpool2d (SAME, exclude-pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** avgpool2d, SAME padding, extraParam0=1 (include padding in the divisor). */
    @Test
    void testAvgPool2dSameIncludePadding() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(2).sW(2).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.INCLUDE_PADDING)
                .paddingMode(PaddingMode.SAME)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dSameIncludePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "avgpool2d (SAME, include-pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** maxpool2d, NHWC layout, VALID padding. */
    @Test
    void testMaxPool2dNhwc() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.MAX)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(true)
                .build();
        SDVariable y = sd.cnn.maxPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testMaxPool2dNhwc", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "maxpool2d (NHWC, VALID) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** avgpool2d, NHWC layout, VALID padding, exclude-padding divisor. */
    @Test
    void testAvgPool2dNhwc() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iH, iW, iC);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.EXCLUDE_PADDING)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(true)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dNhwc", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "avgpool2d (NHWC, VALID, exclude-pad) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 14: Deconv2D / Deconv3D — VALID+bias vs SAME ───────────────────

    @Test
    void testDeconv2dDefaultValidWithBias() {
        int batch = 1, iC = 4, oC = 3, iH = 4, iW = 4, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, iC, oC, kH, kW).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(false)
                .dataFormat(DeConv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.deconv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDeconv2dDefaultValidWithBias", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv2d (VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDeconv2dSamePadding() {
        int batch = 1, iC = 4, oC = 3, iH = 4, iW = 4, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, iC, oC, kH, kW).muli(0.1));
        DeConv2DConfig cfg = DeConv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .isSameMode(true)
                .dataFormat(DeConv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.deconv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDeconv2dSamePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv2d (SAME) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDeconv3dDefaultValidWithBias() {
        int batch = 1, iC = 4, oC = 3, iD = 4, iH = 4, iW = 4, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iD, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, oC, iC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        DeConv3DConfig cfg = DeConv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isSameMode(false)
                .dataFormat(DeConv3DConfig.NCDHW)
                .build();
        SDVariable y = sd.cnn.deconv3d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iD, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDeconv3dDefaultValidWithBias", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv3d (VALID, bias) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testDeconv3dSamePadding() {
        int batch = 1, iC = 4, oC = 3, iD = 4, iH = 4, iW = 4, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iD, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, oC, iC).muli(0.1));
        DeConv3DConfig cfg = DeConv3DConfig.builder()
                .kD(kD).kH(kH).kW(kW).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .isSameMode(true)
                .dataFormat(DeConv3DConfig.NCDHW)
                .build();
        SDVariable y = sd.cnn.deconv3d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iD, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDeconv3dSamePadding", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "deconv3d (SAME) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 15: Reductions — sum/mean/max/min/prod/norm1/norm2/normmax ────

    @Test
    void testReduceSumFullReductionRank3() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.sum(x, false); // no axes -> full reduction
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceSumFullReductionRank3", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_sum (full reduction) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMeanExplicitNegativeAxes() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.mean(x, false, -1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanExplicitNegativeAxes", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_mean (negative axis) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMaxKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.max(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMaxKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_max (keepDims) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMinFullReduction() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.min(x, false);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMinFullReduction", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_min (full reduction) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceProdExplicitAxes() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.prod(x, false, 0, 2);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Keep values near 1.0 so products don't overflow/underflow float range.
        inputs.put("x", Nd4j.rand(DataType.FLOAT, 2, 3, 4).muli(0.5).addi(0.75));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceProdExplicitAxes", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_prod (explicit axes) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceNorm1AxisKeepDims() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.norm1(x, true, -1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceNorm1AxisKeepDims", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_norm1 (keepDims) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceNorm2NegativeAxis() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.norm2(x, false, -2);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceNorm2NegativeAxis", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_norm2 (negative axis) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceNormMaxFullReduction() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.normmax(x, false);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceNormMaxFullReduction", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_normmax (full reduction) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceLogSumExpLargeInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable y = sd.math.logSumExp(x, -1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        // Large magnitude values force the numerically-stable max-shift path on both sides.
        inputs.put("x", Nd4j.rand(DataType.FLOAT, 2, 3, 4).muli(60.0));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceLogSumExpLargeInputs", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_logsumexp (large inputs) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 15b: zero-length reduced axis — sum/mean/max/min/prod, both keepDims ──
    //
    // ADR-0135 #22 gap: none of the reduce lowerings in OpenVinoGraphBackend special-case
    // a statically zero-sized reduced axis (confirmed by reading reduce_sum.cpp, reduceMean.cpp,
    // reduce_max.cpp, reduce_min.cpp, reduce_prod.cpp, and OpenVinoGraphBackend.cpp directly --
    // no empty/zero-length-axis branch exists in the reduce lowering block or in
    // ovOpContractNativeReason). Native itself is asymmetric here: reduce_sum/reduce_mean/
    // reduce_min fall straight through to the generic reduceAlongDimension identity (0, NaN-from-
    // 0/0, and the Min identity respectively), while reduce_max/reduce_prod explicitly short-circuit
    // on input->lengthOf()==0 and assign(1) across the whole output -- a numpy-compat
    // "prod-of-empty-is-1" quirk applied to max too, regardless of keepDims shape. These tests do
    // not hardcode any of that -- they compare DSP-OpenVINO's output against runEager() directly,
    // so whatever native actually produces is the correctness reference (AGENTS.md: native is the
    // reference, lowerings must replicate its quirks exactly). Input shape [2, 0, 3] mirrors the
    // established zero-length-axis convention in EmptyTests#testEmptyReduction_1/_2; axis 1 (the
    // zero-length axis) is reduced in every case below.

    @Test
    void testReduceSumZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.sum(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceSumZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_sum (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceSumZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.sum(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceSumZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_sum (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMeanZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.mean(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_mean (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMeanZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.mean(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_mean (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMaxZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.max(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMaxZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_max (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMaxZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.max(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMaxZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_max (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMinZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.min(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMinZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_min (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceMinZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.min(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMinZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_min (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceProdZeroLengthAxisKeepDimsTrue() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.prod(x, true, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceProdZeroLengthAxisKeepDimsTrue", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_prod (zero-length reduced axis, keepDims=true) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testReduceProdZeroLengthAxisKeepDimsFalse() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 0, 3);
        SDVariable y = sd.prod(x, false, 1);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.create(DataType.FLOAT, 2, 0, 3));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceProdZeroLengthAxisKeepDimsFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_prod (zero-length reduced axis, keepDims=false) did not compile via OpenVINO: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 16: reduce_variance / reduce_stdev — no high-level SDVariable wrapper ──
    //
    // sd.math().variance()/standardDeviation() map to the legacy "var"/"std" ops
    // (impl.summarystats.Variance/StandardDeviation), NOT to the "reduce_variance"/
    // "reduce_stdev" CUSTOM_OPs this backend lowers. There is no SDVariable-level
    // wrapper for those two forward ops anywhere in nd4j-api, so they're built
    // directly, mirroring the exact pattern BatchNorm/Variance/etc. use internally.

    @Test
    void testReduceVarianceBiasCorrectedViaBArgs() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        DynamicCustomOp op = new DynamicCustomOp("reduce_variance", sd, new SDVariable[]{x});
        op.addIArgument(-1); // reduce along the last axis
        op.addBArgument(false, true); // keepDims=false, biasCorrected=true
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceVarianceBiasCorrectedViaBArgs", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "reduce_variance (bArgs biasCorrected) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /**
     * Regression test for the reduce_variance/reduce_stdev bArgs-vs-tArgs precedence fix:
     * reduceVariance.cpp only reads biasCorrected from B_ARG(1) when bArgs.size() > 1, and
     * ONLY falls back to tArgs when bArgs is completely empty. With exactly one bArg present
     * (keepDims), biasCorrected must resolve to its default (false) even though the tArgs
     * below look like they request biasCorrected=true. A lowering that incorrectly consulted
     * tArgs whenever they were present (ignoring the "bArgs present but short" case) would
     * silently compute the wrong divisor (N vs N-1) here.
     */
    @Test
    @DisplayName("OpenVINO reduce_variance respects bArgs-present-but-short precedence over stale tArgs")
    void testReduceVarianceBArgsPrecedenceOverStaleTArgs() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        DynamicCustomOp op = new DynamicCustomOp("reduce_variance", sd, new SDVariable[]{x});
        op.addIArgument(-1);
        op.addBArgument(false); // only keepDims; biasCorrected must stay at its default (false)
        op.addTArgument(0.0, 1.0); // stale/misleading: would imply biasCorrected=true if read
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceVarianceBArgsPrecedenceOverStaleTArgs", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "regression test requires OpenVINO to actually compile this slot, otherwise it "
                        + "vacuously passes via native fallback: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** reduce_stdev with no bArgs at all: keepDims/biasCorrected must come from tArgs[0]/tArgs[1]. */
    @Test
    @DisplayName("OpenVINO reduce_stdev falls back to tArgs when no bArgs are present")
    void testReduceStdevBiasCorrectedViaTArgsFallback() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        DynamicCustomOp op = new DynamicCustomOp("reduce_stdev", sd, new SDVariable[]{x});
        op.addIArgument(-1);
        op.addTArgument(0.0, 1.0); // keepDims=false, biasCorrected=true
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceStdevBiasCorrectedViaTArgsFallback", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "regression test requires OpenVINO to actually compile this slot, otherwise it "
                        + "vacuously passes via native fallback: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 17: BatchNorm — gamma/beta/axis matrix ─────────────────────────

    @Test
    void testBatchNormDistinctGammaBetaMeanVariance() {
        int batch = 2, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, dim).muli(0.1).addi(1.0));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, beta, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormDistinctGammaBetaMeanVariance", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (distinct gamma/beta/mean/variance) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testBatchNormDefaultLastAxis() {
        int batch = 2, seq = 3, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, seq, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, dim).muli(0.1).addi(1.0));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, beta, 1e-5, new int[]{2}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, seq, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormDefaultLastAxis", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (default last axis) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    void testBatchNormAxis1Nchw() {
        int batch = 2, channels = 4, h = 3, w = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, channels, h, w);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, channels).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, channels).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, channels).muli(0.1).addi(1.0));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, channels).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, beta, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, channels, h, w));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormAxis1Nchw", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (axis=1, NCHW) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** gamma=null -> applyScale=false: only the mean/variance normalization + beta offset apply. */
    @Test
    void testBatchNormApplyScaleFalse() {
        int batch = 2, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable beta = sd.var("beta", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable y = new BatchNorm(sd, x, mean, variance, null, beta, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormApplyScaleFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (applyScale=false) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    /** beta=null -> applyOffset=false: only the mean/variance normalization + gamma scale apply. */
    @Test
    void testBatchNormApplyOffsetFalse() {
        int batch = 2, dim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, dim);
        SDVariable mean = sd.var("mean", Nd4j.randn(DataType.FLOAT, dim).muli(0.1));
        SDVariable variance = sd.var("variance", Nd4j.rand(DataType.FLOAT, dim).addi(0.5));
        SDVariable gamma = sd.var("gamma", Nd4j.randn(DataType.FLOAT, dim).muli(0.1).addi(1.0));
        SDVariable y = new BatchNorm(sd, x, mean, variance, gamma, null, 1e-5, new int[]{1}).outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, dim));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testBatchNormApplyOffsetFalse", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "batchnorm (applyOffset=false) did not compile via OpenVINO: " + sd.dsp().segmentCompiledBackend(0));
    }

    // ── Test 18: Pre-compile decline assertions ─────────────────────────────
    //
    // Each of these exercises a combination ovOpContractNativeReason() must decline
    // BEFORE island construction. assertOutputsMatch still must pass (the native/OneDNN
    // fallback path must compute the correct result); the backend-name assertion then
    // proves the decline actually fired instead of OpenVINO silently accepting and
    // mis-computing the slot.

    @Test
    @DisplayName("OpenVINO declines reduce ops with a dynamic tensor-axes input")
    void testReduceMeanDynamicAxesInputDeclined() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
        SDVariable axes = sd.constant("axes", Nd4j.createFromArray(1));
        SDVariable y = sd.mean(x, axes, false);
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, 2, 3, 4));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testReduceMeanDynamicAxesInputDeclined", expected, actual);

        DspHandle handle = sd.dsp();
        if (handle.numSegments() > 0) {
            assertFalse(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                    "dynamic tensor-axes reduce input must be declined pre-compile, not silently "
                            + "accepted by OpenVINO: " + handle.segmentCompiledBackend(0));
        }
    }

    @Test
    @DisplayName("OpenVINO declines avgpool2d with dilation != 1 (AvgPool v1 has no dilation param)")
    void testAvgPool2dDilationDeclined() {
        int batch = 1, iC = 2, iH = 10, iW = 10, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        Pooling2DConfig cfg = Pooling2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(2).dW(2)
                .type(Pooling2DType.AVG)
                .divisor(Divisor.EXCLUDE_PADDING)
                .paddingMode(PaddingMode.VALID)
                .isNHWC(false)
                .build();
        SDVariable y = sd.cnn.avgPooling2d("y", x, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testAvgPool2dDilationDeclined", expected, actual);

        DspHandle handle = sd.dsp();
        if (handle.numSegments() > 0) {
            assertFalse(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                    "avgpool2d with dilation != 1 must be declined pre-compile: "
                            + handle.segmentCompiledBackend(0));
        }
    }

    @Test
    @DisplayName("OpenVINO declines avgpool2d with an extraParam0 outside {0,1}")
    void testAvgPool2dInvalidExtraParamDeclined() {
        int batch = 1, iC = 2, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        DynamicCustomOp op = new DynamicCustomOp("avgpool2d", sd, new SDVariable[]{x});
        // kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,extraParam0,isNCHW — extraParam0=5 is invalid
        // (the Divisor enum only ever emits 0 or 1 through the standard Java wrapper).
        op.addIArgument(kH, kW, 1, 1, 0, 0, 1, 1, 0, 5, 0);
        SDVariable y = op.outputVariable();
        sd.setOutputs(y.name());

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, y.name());
        Map<String, INDArray> actual = runDsp(sd, inputs, y.name());
        assertOutputsMatch("testAvgPool2dInvalidExtraParamDeclined", expected, actual);

        DspHandle handle = sd.dsp();
        if (handle.numSegments() > 0) {
            assertFalse(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                    "avgpool2d with extraParam0 outside {0,1} must be declined pre-compile: "
                            + handle.segmentCompiledBackend(0));
        }
    }

    @Test
    @DisplayName("OpenVINO declines depthwise_conv2d with CAUSAL padding")
    void testDepthwiseConv2dCausalPaddingDeclined() {
        int batch = 1, iC = 2, multiplier = 2, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(kH).kW(kW).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.CAUSAL)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDepthwiseConv2dCausalPaddingDeclined", expected, actual);

        DspHandle handle = sd.dsp();
        if (handle.numSegments() > 0) {
            assertFalse(handle.segmentCompiledBackend(0).contains("OpenVINO"),
                    "depthwise_conv2d with CAUSAL padding must be declined pre-compile: "
                            + handle.segmentCompiledBackend(0));
        }
    }

    // ── Test 19: Kernel size derived from the weight tensor (iArgs kH/kW/kD<=0) ──
    //
    // conv2d/conv3d/depthwise_conv2d/deconv2d/deconv3d all fall back to deriving the
    // kernel size from the weight tensor's static shape when the kH/kW(/kD) iArgs are
    // <=0 (see e.g. conv2d.cpp:61-62, conv3d.cpp:47-49, depthwiseConv2d.cpp:47-48).
    // OpenVinoGraphBackend previously only built a node when kH>0 && kW>0 with no
    // else-branch, so this fallback silently produced a null island node (dropped
    // output) instead of mirroring native. These three cases exercise the fix
    // (ovResolveConvKernel2D/ovResolveConvKernel3D) directly on the OpenVINO path by
    // reusing the exact weight-tensor layout ([kH,kW,...] / [kD,kH,kW,...], which the
    // native raw-index fallback reads from position 0/1(/2)) from the already-passing
    // explicit-kernel tests above, but with kH/kW/kD set to 0 in the config.

    @Test
    @DisplayName("OpenVINO conv2d derives kernel size from the weight tensor when kH/kW<=0")
    void testConv2dKernelSizeDerivedFromWeights() {
        int batch = 1, iC = 3, oC = 4, iH = 8, iW = 8, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(0).kW(0).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .weightsFormat(WeightsFormat.YXIO)
                .build();
        SDVariable y = sd.cnn.conv2d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv2dKernelSizeDerivedFromWeights", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv2d with kH=kW=0 (derive-from-weights) did not compile via OpenVINO -- "
                        + "the F1 kernel-derivation fix is not being exercised on this path: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    @DisplayName("OpenVINO conv3d derives kernel size from the weight tensor when kD/kH/kW<=0")
    void testConv3dKernelSizeDerivedFromWeights() {
        int batch = 1, iC = 2, oC = 3, iD = 6, iH = 6, iW = 6, kD = 3, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iD, iH, iW, iC);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kD, kH, kW, iC, oC).muli(0.1));
        SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, oC).muli(0.1));
        Conv3DConfig cfg = Conv3DConfig.builder()
                .kD(0).kH(0).kW(0).sD(1).sH(1).sW(1).pD(0).pH(0).pW(0).dD(1).dH(1).dW(1)
                .biasUsed(true)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv3DConfig.NDHWC)
                .build();
        SDVariable y = sd.cnn.conv3d("y", x, w, b, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iD, iH, iW, iC));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testConv3dKernelSizeDerivedFromWeights", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "conv3d with kD=kH=kW=0 (derive-from-weights) did not compile via OpenVINO -- "
                        + "the F1 kernel-derivation fix is not being exercised on this path: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    @Test
    @DisplayName("OpenVINO depthwise_conv2d derives kernel size from the weight tensor when kH/kW<=0")
    void testDepthwiseConv2dKernelSizeDerivedFromWeights() {
        int batch = 1, iC = 2, multiplier = 3, iH = 6, iW = 6, kH = 3, kW = 3;

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, batch, iC, iH, iW);
        SDVariable w = sd.var("w", Nd4j.randn(DataType.FLOAT, kH, kW, iC, multiplier).muli(0.1));
        Conv2DConfig cfg = Conv2DConfig.builder()
                .kH(0).kW(0).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                .paddingMode(PaddingMode.VALID)
                .dataFormat(Conv2DConfig.NCHW)
                .build();
        SDVariable y = sd.cnn.depthWiseConv2d("y", x, w, cfg);
        sd.setOutputs("y");

        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("x", Nd4j.randn(DataType.FLOAT, batch, iC, iH, iW));

        Map<String, INDArray> expected = runEager(sd, inputs, "y");
        Map<String, INDArray> actual = runDsp(sd, inputs, "y");
        assertOutputsMatch("testDepthwiseConv2dKernelSizeDerivedFromWeights", expected, actual);

        assertTrue(sd.dsp().segmentCompiledBackend(0).contains("OpenVINO"),
                "depthwise_conv2d with kH=kW=0 (derive-from-weights) did not compile via OpenVINO -- "
                        + "the F1 kernel-derivation fix is not being exercised on this path: "
                        + sd.dsp().segmentCompiledBackend(0));
    }

    // NOTE: deconv2d/deconv3d also received the same F1 kernel-derivation fix
    // (ovResolveConvKernel2D/3D), but are deliberately NOT given an analogous
    // kH=kW=0 (kD=kH=kW=0) test here. Their existing accuracy tests build the weight
    // tensor in a [iC,oC,kH,kW]-shaped (not [kH,kW,...]-shaped) layout whose relationship
    // to the native op's actual wFormat=0 raw-index fallback (weights->sizeAt(0/1),
    // documented in deconv2d.cpp as expecting [kH,kW,oC,iC]) could not be confirmed
    // from static review within this pass. Zeroing kH/kW on that tensor without
    // confirming sizeAt(0)/sizeAt(1) actually resolve to the real kH/kW would risk a
    // test that either crashes for an unrelated shape reason or silently validates the
    // wrong thing. The fix itself mirrors the already-covered conv2d/conv3d/
    // depthwise_conv2d pattern exactly (see ovResolveConvKernel2D/3D call sites for
    // deconv2d/deconv3d), but a dedicated derive-from-weights regression test for these
    // two ops remains a follow-up once the weight-layout contract is verified empirically.
}
