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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.common.tests.tags.TagNames;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Op-level coverage for {@code VulkanKernelRecipe::DOT_PRODUCT_ATTENTION_V2_DECODE} —
 * the Vulkan emitter/lowering for {@code dot_product_attention_v2}'s
 * KV-cache-write decode contract with an optional additive bias - the recipe also lowers the op's masks,
 * training dropout and every other declared form, covered by TestAttentionMaskingContract and
 * TestAttentionDropoutBiasBackward (admission logic lives in
 * {@code VulkanSegmentRecorder.cpp}'s {@code opIsRecordableTyped}; the GPU kernel body
 * in {@code VulkanOpLowerings.cpp}'s {@code StructuredComputeToSpirv}).
 *
 * <p>Parity cases use a pure-Java reference (no other ND4J op call), the same
 * "manual CPU oracle" convention {@code VulkanReplayEquivalenceTest} and
 * {@code VulkanMultiDeviceMigrationTest} use, replicating the CUDA decode contract the
 * recipe is built on ({@code FlashAttentionHelper.cu} fusedGQADecodeKernel): attention
 * over the written cache prefix {@code [0, min(cache_position + 1, cacheMaxSeqLen))}
 * with a numerically-stable (max-subtract) softmax. Rows past the written prefix are
 * never attended. GQA, INT8 caches and the wider matrix live in
 * {@code VulkanAttentionDesignTest}.</p>
 *
 * <p>The rejection case proves an inadmissible variant (an additive bias that does not
 * span the cache, which the op's decode bias read cannot index) is honestly rejected at admission — {@code
 * "Vulkan eager metadata is not recordable for these operands"} — rather than
 * silently falling back to host/CPU execution or a different attention code path.</p>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan dot_product_attention_v2 decode-KV-cache-write kernel: parity and admission")
public class VulkanDotProductAttentionV2DecodeTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";

    private static NativeOps nativeOps;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "This suite must run through the Vulkan backend");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "This suite requires an enumerated Vulkan device");
        selection.activate();
    }

    /**
     * Numerically-stable softmax over {@code scores}, matching {@code
     * FlashAttentionHelper::cpuDecode4D_}'s double-accumulated max-subtract/exp/sum
     * algorithm, then forms the weighted sum of {@code values} (one scalar per head
     * dimension). {@code values} is laid out {@code [cacheLen][headDim]}.
     */
    private static double[] referenceAttention(double[] scores, double[][] values, int headDim) {
        int n = scores.length;
        double max = Double.NEGATIVE_INFINITY;
        for (double s : scores) max = Math.max(max, s);
        double[] weights = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            weights[i] = Math.exp(scores[i] - max);
            sum += weights[i];
        }
        double[] out = new double[headDim];
        for (int i = 0; i < n; i++) {
            double w = weights[i] / sum;
            for (int d = 0; d < headDim; d++) {
                out[d] += w * values[i][d];
            }
        }
        return out;
    }

    private static void assertWithinTolerance(double[] expected, float[] actual, double tol, String msg) {
        assertEquals(expected.length, actual.length, msg + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            double diff = Math.abs(expected[i] - actual[i]);
            assertTrue(diff <= tol,
                    () -> msg + ": index " + idx + " expected=" + expected[idx] + " actual=" + actual[idx]
                            + " diff=" + Math.abs(expected[idx] - actual[idx]));
        }
    }

    private static void assertWithinTolerance(float[] expected, float[] actual, float tol, String msg) {
        assertEquals(expected.length, actual.length, msg + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            float diff = Math.abs(expected[i] - actual[i]);
            assertTrue(diff <= tol,
                    () -> msg + ": index " + idx + " expected=" + expected[idx] + " actual=" + actual[idx]
                            + " diff=" + Math.abs(expected[idx] - actual[idx]));
        }
    }

    /**
     * All-zero query: {@code Q . K^T == 0} for every cache row regardless of that
     * row's content or of {@code scale}, so softmax degenerates to an exactly
     * uniform {@code 1 / (pos + 1)} distribution over the written prefix
     * {@code [0, pos]} (CUDA writtenKV). The reference is therefore a plain
     * average of value rows {@code 0..pos} of the current cache state,
     * across two independent batches and a multi-element head dimension,
     * replayed over several decode steps so the capture/replay path (not just a
     * single eager dispatch) is exercised. Also asserts the key/value caches are
     * mutated at EXACTLY {@code cache_position} and untouched elsewhere.
     */
    @Test
    @DisplayName("Decode step writes K/V at cache_position and matches a uniform-attention CPU reference, batched, across replays")
    void testUniformAttentionParityAndCacheWriteback() {
        final int batch = 2;
        final int numHeads = 1;
        final int headDim = 3;
        final int cacheMaxSeqLen = 5;
        final int iterations = 6;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd = SameDiff.create();
            try (INDArray keyCacheBuffer = Nd4j.zeros(DataType.FLOAT, batch, cacheMaxSeqLen, numHeads, headDim);
                 INDArray valueCacheBuffer = Nd4j.zeros(DataType.FLOAT, batch, cacheMaxSeqLen, numHeads, headDim)) {

                SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, 1, numHeads, headDim);
                SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, 1, numHeads, headDim);
                SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, 1, numHeads, headDim);
                SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, batch, cacheMaxSeqLen, numHeads, headDim);
                SDVariable values = sd.placeHolder("values", DataType.FLOAT, batch, cacheMaxSeqLen, numHeads, headDim);
                SDVariable position = sd.placeHolder("position", DataType.LONG);

                sd.nn.dotProductAttentionV2("out", q, v, k, null, null, keys, values, position, null,
                        1.0, 0.0, false, false);

                float[] expectedK = new float[batch * cacheMaxSeqLen * headDim];
                float[] expectedV = new float[batch * cacheMaxSeqLen * headDim];

                for (int iteration = 0; iteration < iterations; iteration++) {
                    int pos = iteration % cacheMaxSeqLen;
                    float[] queryData = new float[batch * headDim];
                    float[] keyData = new float[batch * headDim];
                    float[] valueData = new float[batch * headDim];
                    for (int b = 0; b < batch; b++) {
                        for (int d = 0; d < headDim; d++) {
                            // Query stays all-zero (see class javadoc); K/V differ per batch.
                            keyData[b * headDim + d] = (b + 1) * 10f + iteration + d;
                            valueData[b * headDim + d] = (b + 1) * 100f + 2 * iteration + d;
                            int cacheIdx = (b * cacheMaxSeqLen + pos) * headDim + d;
                            expectedK[cacheIdx] = keyData[b * headDim + d];
                            expectedV[cacheIdx] = valueData[b * headDim + d];
                        }
                    }

                    try (INDArray query = Nd4j.zeros(DataType.FLOAT, batch, 1, numHeads, headDim);
                         INDArray newKey = Nd4j.create(keyData, new long[]{batch, 1, numHeads, headDim});
                         INDArray newValue = Nd4j.create(valueData, new long[]{batch, 1, numHeads, headDim});
                         INDArray cachePosition = Nd4j.scalar(DataType.LONG, pos)) {

                        Map<String, INDArray> feeds = new LinkedHashMap<>();
                        feeds.put("q", query);
                        feeds.put("k", newKey);
                        feeds.put("v", newValue);
                        feeds.put("keys", keyCacheBuffer);
                        feeds.put("values", valueCacheBuffer);
                        feeds.put("position", cachePosition);

                        INDArray actual = sd.output(feeds, "out").get("out");
                        try {
                            assertNotNull(actual, "no output at iteration " + iteration);

                            assertWithinTolerance(expectedK, keyCacheBuffer.toFloatVector(), 0f,
                                    "key cache write-back mismatch at iteration " + iteration);
                            assertWithinTolerance(expectedV, valueCacheBuffer.toFloatVector(), 0f,
                                    "value cache write-back mismatch at iteration " + iteration);

                            // Written prefix [0, pos]: CUDA fusedGQADecodeKernel's
                            // writtenKV = min(cache_position + 1, cacheMaxSeqLen).
                            int attended = pos + 1;
                            float[] expectedOut = new float[batch * headDim];
                            for (int b = 0; b < batch; b++) {
                                for (int row = 0; row < attended; row++) {
                                    for (int d = 0; d < headDim; d++) {
                                        expectedOut[b * headDim + d] +=
                                                expectedV[(b * cacheMaxSeqLen + row) * headDim + d] / attended;
                                    }
                                }
                            }
                            assertWithinTolerance(expectedOut, actual.toFloatVector(), 1e-2f,
                                    "attention output mismatch at iteration " + iteration);
                        } finally {
                            actual.close();
                        }
                    }
                }

                DspPlanAssertions.assertNoSlotBySlotFallback(sd,
                        "dot_product_attention_v2 decode must not silently fall back to slot-by-slot execution");
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "repeated fixed-shape decode steps must reach replay");
            }
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * Non-degenerate query (headDim=1, so the attention score is a single
     * scalar product) so the kernel's softmax normalization is actually
     * exercised, not just a uniform split. The reference is computed by {@link
     * #referenceAttention} — the CUDA decode algorithm (written prefix,
     * max-subtract softmax) the kernel is designed to match. Two decode steps
     * write cache rows 0 and 1; row 2 is never written and is not attended.
     */
    @Test
    @DisplayName("Decode step matches a hand-computed non-uniform softmax reference")
    void testNonUniformAttentionMatchesReferenceSoftmax() {
        final int cacheMaxSeqLen = 3;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd = SameDiff.create();
            try (INDArray keyCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, 1, 1);
                 INDArray valueCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, 1, 1)) {

                SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, 1);
                SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, 1);
                SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, 1);
                SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, 1, cacheMaxSeqLen, 1, 1);
                SDVariable values = sd.placeHolder("values", DataType.FLOAT, 1, cacheMaxSeqLen, 1, 1);
                SDVariable position = sd.placeHolder("position", DataType.LONG);

                sd.nn.dotProductAttentionV2("out", q, v, k, null, null, keys, values, position, null,
                        1.0, 0.0, false, false);

                // Step 0: write key=2.0/value=10.0 at position 0.
                // Step 1: write key=0.0/value=20.0 at position 1, query=3.0.
                // Position 2 is never written (stays 0/0).
                float[][] stepKeys = {{2.0f}, {0.0f}};
                float[][] stepValues = {{10.0f}, {20.0f}};
                float[] queries = {0.0f, 3.0f};
                float[] expectedK = new float[cacheMaxSeqLen];
                float[] expectedV = new float[cacheMaxSeqLen];
                INDArray lastOut = null;
                try {
                    for (int step = 0; step < 2; step++) {
                        expectedK[step] = stepKeys[step][0];
                        expectedV[step] = stepValues[step][0];
                        try (INDArray query = Nd4j.create(new float[]{queries[step]}, new long[]{1, 1, 1, 1});
                             INDArray newKey = Nd4j.create(stepKeys[step], new long[]{1, 1, 1, 1});
                             INDArray newValue = Nd4j.create(stepValues[step], new long[]{1, 1, 1, 1});
                             INDArray cachePosition = Nd4j.scalar(DataType.LONG, step)) {
                            Map<String, INDArray> feeds = new LinkedHashMap<>();
                            feeds.put("q", query);
                            feeds.put("k", newKey);
                            feeds.put("v", newValue);
                            feeds.put("keys", keyCacheBuffer);
                            feeds.put("values", valueCacheBuffer);
                            feeds.put("position", cachePosition);
                            if (lastOut != null) lastOut.close();
                            lastOut = sd.output(feeds, "out").get("out");
                        }
                    }
                    assertNotNull(lastOut);

                    assertWithinTolerance(expectedK, keyCacheBuffer.toFloatVector(), 0f, "key cache mismatch");
                    assertWithinTolerance(expectedV, valueCacheBuffer.toFloatVector(), 0f, "value cache mismatch");

                    // Step 1 wrote position 1: rows [0, 1] are the written prefix.
                    final int attended = 2;
                    double queryValue = queries[1];
                    double[] scores = new double[attended];
                    double[][] values2d = new double[attended][1];
                    for (int row = 0; row < attended; row++) {
                        scores[row] = queryValue * expectedK[row]; // scale == 1.0
                        values2d[row][0] = expectedV[row];
                    }
                    double[] expectedOut = referenceAttention(scores, values2d, 1);

                    assertWithinTolerance(expectedOut, lastOut.toFloatVector(), 1e-2,
                            "non-uniform softmax attention output mismatch");
                } finally {
                    if (lastOut != null) lastOut.close();
                }
            }
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * A dropout probability with {@code training == false} is inference: the op applies
     * dropout only when {@code training && p > 0} (FlashAttentionHelper::forwardMasked's
     * applyDropout), so p = 0.5 at inference must be admitted on the decode path and give
     * exactly the dropout-free decode result - the written-prefix softmax of the CUDA
     * decode contract - not a rejection and not a keep-mask draw. Training dropout itself
     * (the stateless helpers/dropout.h keep mask) is covered against CPU/CUDA by
     * TestAttentionDropoutBiasBackward.
     */
    @Test
    @DisplayName("Inference-time dropout probability is the identity on the Vulkan decode path")
    void testInferenceDropoutIsIdentity() {
        final int cacheMaxSeqLen = 4;
        final int headDim = 2;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd = SameDiff.create();
            try (INDArray keyCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim);
                 INDArray valueCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim)) {
                SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, headDim);
                SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, headDim);
                SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, headDim);
                SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim);
                SDVariable values = sd.placeHolder("values", DataType.FLOAT, 1, cacheMaxSeqLen, 1, headDim);
                SDVariable position = sd.placeHolder("position", DataType.LONG);
                sd.nn.dotProductAttentionV2("out", q, v, k, null, null, keys, values, position, null,
                        1.0, 0.5, false, false /* training */);

                double[][] writtenKeys = new double[cacheMaxSeqLen][headDim];
                double[][] writtenValues = new double[cacheMaxSeqLen][headDim];
                for (int step = 0; step < 3; step++) {
                    float[] newKey = new float[headDim];
                    float[] newValue = new float[headDim];
                    float[] query = new float[headDim];
                    for (int d = 0; d < headDim; d++) {
                        newKey[d] = 0.25f * (step + 1) - 0.5f * d;
                        newValue[d] = 3f * step + d;
                        query[d] = 1.0f + 0.5f * d;
                        writtenKeys[step][d] = newKey[d];
                        writtenValues[step][d] = newValue[d];
                    }
                    try (INDArray qArr = Nd4j.create(query, new long[]{1, 1, 1, headDim});
                         INDArray kArr = Nd4j.create(newKey, new long[]{1, 1, 1, headDim});
                         INDArray vArr = Nd4j.create(newValue, new long[]{1, 1, 1, headDim});
                         INDArray cachePosition = Nd4j.scalar(DataType.LONG, step)) {
                        Map<String, INDArray> feeds = new LinkedHashMap<>();
                        feeds.put("q", qArr);
                        feeds.put("k", kArr);
                        feeds.put("v", vArr);
                        feeds.put("keys", keyCacheBuffer);
                        feeds.put("values", valueCacheBuffer);
                        feeds.put("position", cachePosition);
                        try (INDArray out = sd.output(feeds, "out").get("out")) {
                            // Written prefix [0, step]; scale == 1.0; no dropout at inference.
                            final int attended = step + 1;
                            double[] scores = new double[attended];
                            double[][] rows = new double[attended][];
                            for (int t = 0; t < attended; t++) {
                                double dot = 0.0;
                                for (int d = 0; d < headDim; d++) {
                                    dot += query[d] * writtenKeys[t][d];
                                }
                                scores[t] = dot;
                                rows[t] = writtenValues[t];
                            }
                            assertWithinTolerance(referenceAttention(scores, rows, headDim), out.toFloatVector(),
                                    1e-4, "inference dropout must not change decode step " + step);
                        }
                    }
                }
                DspPlanAssertions.assertNoSlotBySlotFallback(sd,
                        "inference-dropout dot_product_attention_v2 must not fall back to slot-by-slot execution");
            }
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * The additive bias at input 8 rides the same decode path on CPU/CUDA
     * ({@code FlashAttentionHelper::forward} receives it; {@code cpuDecode4D_} adds
     * {@code bias[b|0, h|0, 0, t]} to every scaled logit). A rank-4 bias whose
     * batch/head axes broadcast masks cache rows the same way here.
     */
    @Test
    @DisplayName("An additive cache-wide attention bias matches the reference softmax")
    void testAdditiveBiasMatchesReferenceSoftmax() {
        final int cacheMaxSeqLen = 4;
        final int heads = 2;
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd = SameDiff.create();
            try (INDArray keyCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, heads, 1);
                 INDArray valueCacheBuffer = Nd4j.zeros(DataType.FLOAT, 1, cacheMaxSeqLen, heads, 1)) {
                SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, heads, 1);
                SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, heads, 1);
                SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, heads, 1);
                SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, 1, cacheMaxSeqLen, heads, 1);
                SDVariable values = sd.placeHolder("values", DataType.FLOAT, 1, cacheMaxSeqLen, heads, 1);
                SDVariable position = sd.placeHolder("position", DataType.LONG);
                SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, 1, 1, 1, cacheMaxSeqLen);
                sd.nn.dotProductAttentionV2("out", q, v, k, null, null, keys, values, position, bias,
                        1.0, 0.0, false, false);

                double[][] expectedK = new double[cacheMaxSeqLen][heads];
                double[][] expectedV = new double[cacheMaxSeqLen][heads];
                for (int step = 0; step < cacheMaxSeqLen; step++) {
                    float[] newKey = new float[heads];
                    float[] newValue = new float[heads];
                    float[] query = new float[heads];
                    for (int h = 0; h < heads; h++) {
                        newKey[h] = 0.5f * (step + 1) * (h + 1);
                        newValue[h] = 10f * (step + 1) + h;
                        query[h] = 1.0f + h;
                        expectedK[step][h] = newKey[h];
                        expectedV[step][h] = newValue[h];
                    }
                    // Rows after the written position are masked; row 1 carries a
                    // finite non-zero bias so the additive term itself is checked.
                    float[] biasRow = new float[cacheMaxSeqLen];
                    for (int t = 0; t < cacheMaxSeqLen; t++) {
                        biasRow[t] = t > step ? -10000f : (t == 1 ? 0.75f : 0f);
                    }
                    try (INDArray qArr = Nd4j.create(query, new long[]{1, 1, heads, 1});
                         INDArray kArr = Nd4j.create(newKey, new long[]{1, 1, heads, 1});
                         INDArray vArr = Nd4j.create(newValue, new long[]{1, 1, heads, 1});
                         INDArray cachePosition = Nd4j.scalar(DataType.LONG, step);
                         INDArray biasArr = Nd4j.create(biasRow, new long[]{1, 1, 1, cacheMaxSeqLen})) {
                        Map<String, INDArray> feeds = new LinkedHashMap<>();
                        feeds.put("q", qArr);
                        feeds.put("k", kArr);
                        feeds.put("v", vArr);
                        feeds.put("keys", keyCacheBuffer);
                        feeds.put("values", valueCacheBuffer);
                        feeds.put("position", cachePosition);
                        feeds.put("bias", biasArr);
                        try (INDArray out = sd.output(feeds, "out").get("out")) {
                            float[] actual = out.toFloatVector();
                            for (int h = 0; h < heads; h++) {
                                double[] scores = new double[cacheMaxSeqLen];
                                double[][] rows = new double[cacheMaxSeqLen][1];
                                for (int t = 0; t < cacheMaxSeqLen; t++) {
                                    double key = t <= step ? expectedK[t][h] : 0.0;
                                    scores[t] = query[h] * key + biasRow[t]; // scale == 1.0
                                    rows[t][0] = t <= step ? expectedV[t][h] : 0.0;
                                }
                                double expected = referenceAttention(scores, rows, 1)[0];
                                assertEquals(expected, actual[h], 1e-3,
                                        "biased attention step " + step + " head " + h);
                            }
                        }
                    }
                }
            }
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }

    /**
     * A bias whose last axis does not span the cache capacity has no defined
     * decode indexing ({@code cpuDecode4D_} reads one bias column per cache row);
     * it must be rejected at admission rather than read out of bounds.
     */
    @Test
    @DisplayName("A bias narrower than the cache is honestly rejected at Vulkan admission")
    void testNarrowAttentionBiasRejectedAtAdmission() {
        runNarrowBiasRejectionCase();
    }

    private void runNarrowBiasRejectionCase() {
        boolean originalDsp = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = null;
        try {
            InferenceSession.setDynamicShapePlanEnabled(false); // exercise the eager admission path directly
            sd = SameDiff.create();
            SDVariable q = sd.placeHolder("q", DataType.FLOAT, 1, 1, 1, 2);
            SDVariable k = sd.placeHolder("k", DataType.FLOAT, 1, 1, 1, 2);
            SDVariable v = sd.placeHolder("v", DataType.FLOAT, 1, 1, 1, 2);
            SDVariable keys = sd.placeHolder("keys", DataType.FLOAT, 1, 4, 1, 2);
            SDVariable values = sd.placeHolder("values", DataType.FLOAT, 1, 4, 1, 2);
            SDVariable position = sd.placeHolder("position", DataType.LONG);
            SDVariable bias = sd.placeHolder("bias", DataType.FLOAT, 1, 1, 1, 2);

            sd.nn.dotProductAttentionV2("out", q, v, k, null, null, keys, values, position, bias,
                    1.0, 0.0, false, false);

            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("q", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2));
            feeds.put("k", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2));
            feeds.put("v", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2));
            feeds.put("keys", Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2));
            feeds.put("values", Nd4j.zeros(DataType.FLOAT, 1, 4, 1, 2));
            feeds.put("position", Nd4j.scalar(DataType.LONG, 0));
            feeds.put("bias", Nd4j.zeros(DataType.FLOAT, 1, 1, 1, 2));

            final SameDiff finalSd = sd;
            // InferenceSession.executeNode wraps every op failure in a RuntimeException carrying
            // the node context; the admission rejection is the native cause inside that chain.
            RuntimeException failure = assertThrows(RuntimeException.class,
                    () -> finalSd.output(feeds, "out"));
            StringBuilder chain = new StringBuilder();
            for (Throwable t = failure; t != null; t = t.getCause()) {
                chain.append(t.getClass().getName()).append(": ").append(t.getMessage()).append('\n');
            }
            assertTrue(chain.toString().contains("Vulkan eager metadata is not recordable for these operands"),
                    "Inadmissible dot_product_attention_v2 variant must fail at the recordability boundary, not "
                            + "silently execute a different attention path: " + chain);
        } finally {
            if (sd != null) sd.close();
            InferenceSession.setDynamicShapePlanEnabled(originalDsp);
        }
    }
}
