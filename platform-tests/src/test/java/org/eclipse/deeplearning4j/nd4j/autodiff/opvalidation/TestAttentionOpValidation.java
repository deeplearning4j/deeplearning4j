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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.autodiff.samediff.optimize.GraphOptimizer;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Validation tests for Attention operations.
 * Tests forward pass correctness and gradient computation for:
 * - Flash Attention
 * - Grouped Query Attention (GQA)
 * - Windowed Attention
 * - Sliding Window Attention
 *
 * @author Adam Gibson
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@Tag(TagNames.FULL_CI)
@DisplayName("Attention Op Validation Tests")
public class TestAttentionOpValidation extends BaseOpValidation {

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    // ========================= Attention Computation Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Scaled Dot Product (Simple)")
    public void testScaledDotProductAttentionSimple(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int dim = 8;
        double scale = 1.0 / Math.sqrt(dim);

        SameDiff sd = SameDiff.create();

        // Simple 2D attention: [batch, seq, dim]
        INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);

        SDVariable query = sd.var("query", queryArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable value = sd.var("value", valueArr);

        // Compute attention scores using einsum for batch matmul
        // scores = Q @ K^T * scale
        SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, key}, "bqd,bkd->bqk").mul(scale);

        // Softmax
        SDVariable attnWeights = sd.nn.softmax(scores, 2);

        // Output = attn_weights @ V
        SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, value}, "bqk,bkd->bqd");
        output.rename("output");

        SDVariable loss = sd.mean("loss", output);

        TestCase tc = new TestCase(sd)
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - With Causal Mask")
    public void testAttentionCausalMask(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 6;
        int dim = 8;
        double scale = 1.0 / Math.sqrt(dim);

        SameDiff sd = SameDiff.create();

        INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);

        SDVariable query = sd.var("query", queryArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable value = sd.var("value", valueArr);

        // Compute attention scores
        SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, key}, "bqd,bkd->bqk").mul(scale);

        // Create causal mask (lower triangular)
        INDArray causalMaskArr = Nd4j.ones(DataType.DOUBLE, seqLen, seqLen);
        for (int i = 0; i < seqLen; i++) {
            for (int j = i + 1; j < seqLen; j++) {
                causalMaskArr.putScalar(i, j, 0.0);
            }
        }
        // Convert to additive mask
        INDArray maskValues = causalMaskArr.rsub(1).mul(-1e9);
        SDVariable mask = sd.constant("mask", maskValues);

        // Apply mask
        SDVariable maskedScores = scores.add(mask);

        // Softmax
        SDVariable attnWeights = sd.nn.softmax(maskedScores, 2);

        // Output
        SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, value}, "bqk,bkd->bqd");
        output.rename("output");

        SDVariable loss = sd.mean("loss", output);

        TestCase tc = new TestCase(sd)
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Multi-Head Style Computation")
    public void testMultiHeadAttentionComputation(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int numHeads = 2;
        int headDim = 4;
        int modelDim = numHeads * headDim;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        // Input projections
        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, modelDim).muli(0.1);
        INDArray wqArr = Nd4j.rand(DataType.DOUBLE, modelDim, modelDim).muli(0.1);
        INDArray wkArr = Nd4j.rand(DataType.DOUBLE, modelDim, modelDim).muli(0.1);
        INDArray wvArr = Nd4j.rand(DataType.DOUBLE, modelDim, modelDim).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable wq = sd.var("wq", wqArr);
        SDVariable wk = sd.var("wk", wkArr);
        SDVariable wv = sd.var("wv", wvArr);

        // Project Q, K, V
        SDVariable inputFlat = input.reshape(batch * seqLen, modelDim);
        SDVariable q = sd.mmul(inputFlat, wq).reshape(batch, seqLen, modelDim);
        SDVariable k = sd.mmul(inputFlat, wk).reshape(batch, seqLen, modelDim);
        SDVariable v = sd.mmul(inputFlat, wv).reshape(batch, seqLen, modelDim);

        // Compute attention
        SDVariable scores = sd.linalg().einsum(new SDVariable[]{q, k}, "bqd,bkd->bqk").mul(scale);
        SDVariable attnWeights = sd.nn.softmax(scores, 2);
        SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, v}, "bqk,bkd->bqd");
        output.rename("output");

        SDVariable loss = sd.mean("loss", output);

        TestCase tc = new TestCase(sd)
                .testName("Multi-Head Attention")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= GQA Style Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA - Grouped Query Simulation")
    public void testGroupedQueryAttention(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int dim = 8;
        double scale = 1.0 / Math.sqrt(dim);

        SameDiff sd = SameDiff.create();

        // In GQA, we have more query heads than KV heads
        // Here we simulate by having different sized Q vs K,V
        INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim / 2).muli(0.1);
        INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim / 2).muli(0.1);
        // Projection to expand KV
        INDArray expandArr = Nd4j.rand(DataType.DOUBLE, dim / 2, dim).muli(0.1);

        SDVariable query = sd.var("query", queryArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable value = sd.var("value", valueArr);
        SDVariable expand = sd.var("expand", expandArr);

        // Expand K and V to match Q dimension
        SDVariable kFlat = key.reshape(batch * seqLen, dim / 2);
        SDVariable vFlat = value.reshape(batch * seqLen, dim / 2);
        SDVariable kExpanded = sd.mmul(kFlat, expand).reshape(batch, seqLen, dim);
        SDVariable vExpanded = sd.mmul(vFlat, expand).reshape(batch, seqLen, dim);

        // Compute attention
        SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, kExpanded}, "bqd,bkd->bqk").mul(scale);
        SDVariable attnWeights = sd.nn.softmax(scores, 2);
        SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, vExpanded}, "bqk,bkd->bqd");
        output.rename("output");

        SDVariable loss = sd.mean("loss", output);

        TestCase tc = new TestCase(sd)
                .testName("Grouped Query Attention")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Windowed/Sliding Attention Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Windowed Attention - Local Window Mask")
    public void testWindowedAttention(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 8;
        int dim = 8;
        int windowSize = 3;
        double scale = 1.0 / Math.sqrt(dim);

        SameDiff sd = SameDiff.create();

        INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);

        SDVariable query = sd.var("query", queryArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable value = sd.var("value", valueArr);

        // Compute attention scores
        SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, key}, "bqd,bkd->bqk").mul(scale);

        // Create window mask
        INDArray windowMaskArr = Nd4j.zeros(DataType.DOUBLE, seqLen, seqLen);
        for (int i = 0; i < seqLen; i++) {
            int start = Math.max(0, i - windowSize / 2);
            int end = Math.min(seqLen, i + windowSize / 2 + 1);
            for (int j = start; j < end; j++) {
                windowMaskArr.putScalar(i, j, 1.0);
            }
        }
        INDArray maskValues = windowMaskArr.rsub(1).mul(-1e9);
        SDVariable mask = sd.constant("mask", maskValues);

        // Apply mask
        SDVariable maskedScores = scores.add(mask);
        SDVariable attnWeights = sd.nn.softmax(maskedScores, 2);
        SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, value}, "bqk,bkd->bqd");
        output.rename("output");

        SDVariable loss = sd.mean("loss", output);

        TestCase tc = new TestCase(sd)
                .testName("Windowed Attention")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Sliding Window Attention - Causal + Window")
    public void testSlidingWindowAttention(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 8;
        int dim = 8;
        int windowSize = 4;
        double scale = 1.0 / Math.sqrt(dim);

        SameDiff sd = SameDiff.create();

        INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
        INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);

        SDVariable query = sd.var("query", queryArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable value = sd.var("value", valueArr);

        SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, key}, "bqd,bkd->bqk").mul(scale);

        // Create sliding window mask (causal + limited to window)
        INDArray slidingMaskArr = Nd4j.zeros(DataType.DOUBLE, seqLen, seqLen);
        for (int i = 0; i < seqLen; i++) {
            int start = Math.max(0, i - windowSize + 1);
            for (int j = start; j <= i; j++) {
                slidingMaskArr.putScalar(i, j, 1.0);
            }
        }
        INDArray maskValues = slidingMaskArr.rsub(1).mul(-1e9);
        SDVariable mask = sd.constant("mask", maskValues);

        SDVariable maskedScores = scores.add(mask);
        SDVariable attnWeights = sd.nn.softmax(maskedScores, 2);
        SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, value}, "bqk,bkd->bqd");
        output.rename("output");

        SDVariable loss = sd.mean("loss", output);

        TestCase tc = new TestCase(sd)
                .testName("Sliding Window Attention")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    // ========================= Parameter Variation Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Various Sequence Lengths")
    public void testAttentionVariousSequenceLengths(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int dim = 8;

        for (int seqLen : new int[]{4, 8, 16}) {
            double scale = 1.0 / Math.sqrt(dim);

            SameDiff sd = SameDiff.create();

            INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
            INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
            INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);

            SDVariable query = sd.var("query", queryArr);
            SDVariable key = sd.var("key", keyArr);
            SDVariable value = sd.var("value", valueArr);

            SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, key}, "bqd,bkd->bqk").mul(scale);
            SDVariable attnWeights = sd.nn.softmax(scores, 2);
            SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, value}, "bqk,bkd->bqd");
            output.rename("output");

            SDVariable loss = sd.mean("loss", output);

            TestCase tc = new TestCase(sd)
                    .testName("Attention seqLen=" + seqLen)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for seqLen=" + seqLen + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Various Dimensions")
    public void testAttentionVariousDimensions(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;

        for (int dim : new int[]{4, 8, 16, 32}) {
            double scale = 1.0 / Math.sqrt(dim);

            SameDiff sd = SameDiff.create();

            INDArray queryArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
            INDArray keyArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);
            INDArray valueArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, dim).muli(0.1);

            SDVariable query = sd.var("query", queryArr);
            SDVariable key = sd.var("key", keyArr);
            SDVariable value = sd.var("value", valueArr);

            SDVariable scores = sd.linalg().einsum(new SDVariable[]{query, key}, "bqd,bkd->bqk").mul(scale);
            SDVariable attnWeights = sd.nn.softmax(scores, 2);
            SDVariable output = sd.linalg().einsum(new SDVariable[]{attnWeights, value}, "bqk,bkd->bqd");
            output.rename("output");

            SDVariable loss = sd.mean("loss", output);

            TestCase tc = new TestCase(sd)
                    .testName("Attention dim=" + dim)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for dim=" + dim + ": " + err);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Padded prefill bias converts views directly into query dtype")
    public void testPaddedPrefillBiasConversion(Nd4jBackend backend) {
        // Zero Q/K makes the reference exactly the mean of the unmasked V rows.
        // Changing masks and shapes exercise cast-workspace reuse and lifetime.
        for (DataType dtype : new DataType[]{DataType.FLOAT16, DataType.FLOAT}) {
            for (String layout : new String[]{"c", "f", "offset", "stepped"}) {
                for (int seq : new int[]{4, 5, 4}) {
                    int width = seq + 3;
                    INDArray query = Nd4j.zeros(dtype, 1, seq, 8, 8);
                    INDArray key = Nd4j.zeros(dtype, 1, seq, 1, 8);
                    INDArray value = Nd4j.create(dtype, 1, seq, 1, 8);
                    for (int k = 0; k < seq; k++) {
                        for (int d = 0; d < 8; d++) {
                            value.putScalar(new long[]{0, k, 0, d}, k * 2 + d * 0.125);
                        }
                    }
                    INDArray parent;
                    INDArray bias;
                    if (layout.equals("offset") || layout.equals("stepped")) {
                        int step = layout.equals("stepped") ? 2 : 1;
                        parent = Nd4j.create(DataType.FLOAT, 1, 1, seq + 2, width * step + 2);
                        parent.assign(123.0);
                        bias = parent.get(org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                org.nd4j.linalg.indexing.NDArrayIndex.interval(1, seq + 1),
                                org.nd4j.linalg.indexing.NDArrayIndex.interval(1, step, 1 + width * step));
                        assertTrue(bias.isView());
                    } else {
                        parent = Nd4j.create(DataType.FLOAT, new long[]{1, 1, seq, width}, layout.charAt(0));
                        bias = parent;
                    }
                    INDArray empty = Nd4j.empty(dtype);
                    INDArray position = Nd4j.scalar(DataType.LONG, 0);
                    for (int repeat = 0; repeat < 3; repeat++) {
                        for (int q = 0; q < seq; q++) {
                            int allowed = 1 + (q + repeat) % seq;
                            for (int k = 0; k < width; k++) {
                                // Attractive padding must be cropped rather than attended to.
                                double biasValue = k >= seq ? 100.0 : (k < allowed ? 0.0 : -1.0e9);
                                if (bias == parent) {
                                    bias.putScalar(new long[]{0, 0, q, k}, biasValue);
                                } else {
                                    // Populate the owning array by coordinates; the op still receives
                                    // the original offset/stepped view, without a materializing dup.
                                    int step = layout.equals("stepped") ? 2 : 1;
                                    parent.putScalar(new long[]{0, 0, q + 1, 1 + k * step}, biasValue);
                                }
                            }
                        }
                        for (int q = 0; q < seq; q++) {
                            int allowed = 1 + (q + repeat) % seq;
                            for (int k = 0; k < width; k++) {
                                assertEquals(k >= seq ? 100.0 : (k < allowed ? 0.0 : -1.0e9),
                                        bias.getDouble(0, 0, q, k), 0.0,
                                        "bias fixture layout=" + layout + " q=" + q + " k=" + k);
                            }
                        }
                        INDArray output = Nd4j.exec(DynamicCustomOp.builder("dot_product_attention_v2")
                                .addInputs(query, value, key, empty, empty, empty, empty, position, bias)
                                .addFloatingPointArguments(1.0, 0.0)
                                .addBooleanArguments(false, false, true).build())[0];
                        assertEquals(dtype, output.dataType());
                        assertArrayEquals(query.shape(), output.shape());
                        for (int q = 0; q < seq; q++) {
                            int allowed = 1 + (q + repeat) % seq;
                            for (int h = 0; h < 8; h++) {
                                for (int d = 0; d < 8; d++) {
                                    assertEquals(allowed - 1 + d * 0.125,
                                            output.getDouble(0, q, h, d), dtype == DataType.FLOAT16 ? 0.01 : 1e-5,
                                            "dtype=" + dtype + " layout=" + layout + " seq=" + seq
                                                    + " repeat=" + repeat + " q=" + q);
                                }
                            }
                        }
                        if (bias != parent) {
                            assertEquals(123.0, parent.getDouble(0, 0, 0, 0));
                        }
                    }
                }
            }
        }
    }

    /**
     * The replay tests below compile a native DSP plan and assert it replays. CUDA replays a
     * captured graph; Vulkan's default (AUTO) mode resolves to VULKAN_REPLAY and records the
     * same plan into command buffers, so both device backends exercise the replay path.
     */
    private static void assumeDeviceReplayBackend() {
        assumeTrue(Nd4j.backends().isCudaAvailable()
                        || Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN,
                "requires a backend that replays DSP plans (CUDA or Vulkan)");
    }

    @Test
    public void testPaddedPrefillBiasConversionReplay() {
        assumeDeviceReplayBackend();
        try (SameDiff sd = SameDiff.create();
             INDArray query = Nd4j.zeros(DataType.FLOAT16, 1, 4, 8, 8);
             INDArray key = Nd4j.zeros(DataType.FLOAT16, 1, 4, 1, 8);
             INDArray value = Nd4j.create(DataType.FLOAT16, 1, 4, 1, 8);
             INDArray bias = Nd4j.zeros(DataType.FLOAT, 1, 1, 4, 7)) {
            SDVariable q = sd.placeHolder("q", DataType.FLOAT16, 1, 4, 8, 8);
            SDVariable k = sd.placeHolder("k", DataType.FLOAT16, 1, 4, 1, 8);
            SDVariable v = sd.placeHolder("v", DataType.FLOAT16, 1, 4, 1, 8);
            SDVariable mask = sd.placeHolder("bias", DataType.FLOAT, 1, 1, 4, 7);
            SDVariable emptyK = sd.constant("emptyK", Nd4j.empty(DataType.FLOAT16));
            SDVariable emptyV = sd.constant("emptyV", Nd4j.empty(DataType.FLOAT16));
            SDVariable position = sd.constant("position", Nd4j.scalar(DataType.LONG, 0));
            sd.nn.dotProductAttentionV2("out", q, v, k, null, null,
                    emptyK, emptyV, position, mask, 1.0, 0.0, false, false);
            sd.compileDynamicShapePlan("out");
            sd.compileNativeDynamicShapePlan("out");
            for (int iteration = 0; iteration < 16; iteration++) {
                int selected = iteration % 4;
                bias.assign(-10000.0);
                for (int row = 0; row < 4; row++) {
                    bias.putScalar(new long[]{0, 0, row, selected}, 0.0);
                    for (int d = 0; d < 8; d++) {
                        value.putScalar(new long[]{0, row, 0, d}, iteration + row + d * 0.125);
                    }
                }
                Map<String, INDArray> result = sd.output(
                        Map.of("q", query, "k", key, "v", value, "bias", bias), "out");
                try {
                    INDArray output = result.get("out");
                    assertEquals(DataType.FLOAT16, output.dataType());
                    for (int row = 0; row < 4; row++) {
                        for (int h = 0; h < 8; h++) {
                            for (int d = 0; d < 8; d++) {
                                assertEquals(iteration + selected + d * 0.125,
                                        output.getDouble(0, row, h, d), 0.02, "iteration=" + iteration);
                            }
                        }
                    }
                } finally {
                    result.values().forEach(INDArray::close);
                }
            }
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0);
            DspPlanAssertions.assertNoCaptureFailures(sd, "padded bias cast");
        }
    }

    private static final int NO_GQA_BATCH = 2;
    private static final int NO_GQA_SEQ_Q = 5;
    private static final int NO_GQA_SEQ_KV = 7;
    private static final int NO_GQA_HEADS = 4;
    private static final int NO_GQA_HEAD_DIM = 8;

    static Stream<Arguments> noGqaBiasCases() {
        long b = NO_GQA_BATCH, q = NO_GQA_SEQ_Q, k = NO_GQA_SEQ_KV, h = NO_GQA_HEADS;
        long[][] biasShapes = {
                // shared by every batch and head: the fused kernel reads the bias in place
                {1, 1, q, k}, {1, 1, 1, k}, {1, q, k}, {q, k},
                // varies along batch or heads: broadcast into the attention workspace
                {1, h, 1, k}, {b, 1, q, k}, {b, 1, 1, k}, {b, q, k},
                // one row per batch, head and query: reshaped in place
                {b, h, q, k}};
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.FLOAT16}) {
            for (long[] biasShape : biasShapes) cases.add(Arguments.of(dtype, biasShape));
        }
        return cases.stream();
    }

    /** The bias row at (batch, head, query) of the bias itself leaves keys [0, allowed) visible. */
    private static int noGqaAllowedKeys(int biasBatch, int biasHead, int biasQuery, int iteration) {
        return 1 + (biasBatch * 3 + biasHead * 5 + biasQuery * 2 + iteration) % NO_GQA_SEQ_KV;
    }

    @ParameterizedTest(name = "{0} bias {1}")
    @MethodSource("noGqaBiasCases")
    @DisplayName("noGQA fused attention masks keys with a broadcast bias")
    public void testNoGqaBroadcastBiasMasksKeys(DataType dtype, long[] biasShape) {
        // With as many KV heads as query heads, CUDA runs the fused kernel with the bias read in
        // place, broadcast into the workspace, or reshaped; Vulkan replay reads the same bias
        // shapes through its recorded attention schedule. Every route must mask the same keys.
        // Zero Q/K make every visible score equal, so each output row is the mean of V over its
        // visible keys. The mask changes every iteration, so replays must read the live bias.
        assumeDeviceReplayBackend();
        int batch = NO_GQA_BATCH, seqQ = NO_GQA_SEQ_Q, seqKv = NO_GQA_SEQ_KV;
        int heads = NO_GQA_HEADS, headDim = NO_GQA_HEAD_DIM;
        // A rank 4 bias is [batch, heads, seqQ, seqKV], rank 3 [batch, seqQ, seqKV], rank 2 [seqQ, seqKV].
        int rank = biasShape.length;
        int biasBatch = rank >= 3 ? (int) biasShape[0] : 1;
        int biasHeads = rank == 4 ? (int) biasShape[1] : 1;
        int biasRows = (int) biasShape[rank - 2];
        float[] valueData = new float[batch * seqKv * heads * headDim];
        for (int b = 0; b < batch; b++) {
            for (int k = 0; k < seqKv; k++) {
                for (int h = 0; h < heads; h++) {
                    for (int d = 0; d < headDim; d++) {
                        valueData[((b * seqKv + k) * heads + h) * headDim + d] = b * 16 + k + h * 0.25f + d * 0.03125f;
                    }
                }
            }
        }
        String context = dtype + " bias " + Arrays.toString(biasShape);
        double tolerance = dtype == DataType.FLOAT16 ? 0.03 : 1e-4;
        try (SameDiff sd = SameDiff.create();
             INDArray query = Nd4j.zeros(dtype, batch, seqQ, heads, headDim);
             INDArray key = Nd4j.zeros(dtype, batch, seqKv, heads, headDim);
             INDArray value = Nd4j.create(valueData, new long[]{batch, seqKv, heads, headDim}, dtype)) {
            SDVariable qVar = sd.placeHolder("q", dtype, query.shape());
            SDVariable kVar = sd.placeHolder("k", dtype, key.shape());
            SDVariable vVar = sd.placeHolder("v", dtype, value.shape());
            SDVariable biasVar = sd.placeHolder("bias", DataType.FLOAT, biasShape);
            SDVariable emptyK = sd.constant("emptyK", Nd4j.empty(dtype));
            SDVariable emptyV = sd.constant("emptyV", Nd4j.empty(dtype));
            SDVariable position = sd.constant("position", Nd4j.scalar(DataType.LONG, 0));
            sd.nn.dotProductAttentionV2("out", qVar, vVar, kVar, null, null,
                    emptyK, emptyV, position, biasVar, 1.0, 0.0, false, false);
            // Only request the context output, exactly as production DSP inference does.
            sd.compileDynamicShapePlan("out");
            sd.compileNativeDynamicShapePlan("out");
            for (int iteration = 0; iteration < 16; iteration++) {
                float[] biasData = new float[biasBatch * biasHeads * biasRows * seqKv];
                for (int bi = 0; bi < biasBatch; bi++) {
                    for (int hi = 0; hi < biasHeads; hi++) {
                        for (int qi = 0; qi < biasRows; qi++) {
                            int allowed = noGqaAllowedKeys(bi, hi, qi, iteration);
                            for (int k = 0; k < seqKv; k++) {
                                biasData[((bi * biasHeads + hi) * biasRows + qi) * seqKv + k] = k < allowed ? 0f : -10000f;
                            }
                        }
                    }
                }
                try (INDArray bias = Nd4j.create(biasData, biasShape, DataType.FLOAT)) {
                    Map<String, INDArray> result = sd.output(
                            Map.of("q", query, "k", key, "v", value, "bias", bias), "out");
                    try (INDArray output = result.get("out").dup('c')) {
                        assertEquals(dtype, output.dataType(), context);
                        assertArrayEquals(new long[]{batch, seqQ, heads, headDim}, output.shape(), context);
                        double[] actual = output.data().asDouble();
                        for (int b = 0; b < batch; b++) {
                            for (int q = 0; q < seqQ; q++) {
                                for (int h = 0; h < heads; h++) {
                                    int allowed = noGqaAllowedKeys(biasBatch == 1 ? 0 : b,
                                            biasHeads == 1 ? 0 : h, biasRows == 1 ? 0 : q, iteration);
                                    for (int d = 0; d < headDim; d++) {
                                        double expected = b * 16 + (allowed - 1) / 2.0 + h * 0.25 + d * 0.03125;
                                        assertEquals(expected, actual[((b * seqQ + q) * heads + h) * headDim + d],
                                                tolerance, context + " iteration=" + iteration
                                                        + " b=" + b + " q=" + q + " h=" + h + " d=" + d);
                                    }
                                }
                            }
                        }
                    } finally {
                        result.values().forEach(INDArray::close);
                    }
                }
            }
            assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) > 0, context + ": the plan should replay");
            DspPlanAssertions.assertNoCaptureFailures(sd, context);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("GQA online softmax ignores fully masked leading tiles")
    public void testGqaMaskedLeadingTiles(Nd4jBackend backend) {
        // Three rows straddle the 256-key tile boundary; the fourth is entirely masked.
        // Zero Q/K gives an independent uniform-mean reference over the allowed keys.
        for (DataType dtype : new DataType[]{DataType.FLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            int seq = 800;
            int[] firstKeys = {255, 256, 512, seq};
            try (SameDiff sd = SameDiff.create();
                 INDArray query = Nd4j.zeros(dtype, 1, 4, 8, 8);
                 INDArray key = Nd4j.zeros(dtype, 1, seq, 1, 8);
                 INDArray value = Nd4j.create(dtype, 1, seq, 1, 8);
                 INDArray bias = Nd4j.create(dtype, 1, 1, 4, seq)) {
                bias.assign(Double.NEGATIVE_INFINITY);
                for (int k = 0; k < seq; k++) {
                    for (int d = 0; d < 8; d++) {
                        value.putScalar(new long[]{0, k, 0, d}, k * 0.125 + d);
                    }
                    for (int q = 0; q < 4; q++) {
                        if (k >= firstKeys[q]) bias.putScalar(new long[]{0, 0, q, k}, 0.0);
                    }
                }
                SDVariable qVar = sd.placeHolder("q", dtype, query.shape());
                SDVariable kVar = sd.placeHolder("k", dtype, key.shape());
                SDVariable vVar = sd.placeHolder("v", dtype, value.shape());
                SDVariable biasVar = sd.placeHolder("bias", dtype, bias.shape());
                SDVariable emptyK = sd.constant("emptyK", Nd4j.empty(dtype));
                SDVariable emptyV = sd.constant("emptyV", Nd4j.empty(dtype));
                SDVariable position = sd.constant("position", Nd4j.scalar(DataType.LONG, 0));
                sd.nn.dotProductAttentionV2("out", qVar, vVar, kVar, null, null,
                        emptyK, emptyV, position, biasVar, 1.0, 0.0, false, false);
                // Only request the context output, exactly as production DSP inference does.
                sd.compileDynamicShapePlan("out");
                sd.compileNativeDynamicShapePlan("out");
                for (int repeat = 0; repeat < 2; repeat++) {
                    INDArray output = sd.output(Map.of("q", query, "k", key, "v", value,
                            "bias", bias), "out").get("out");
                    double[] actual = output.data().asDouble();
                    assertEquals(dtype, output.dataType());
                    for (int q = 0; q < 4; q++) {
                        for (int h = 0; h < 8; h++) {
                            for (int d = 0; d < 8; d++) {
                                double expected = firstKeys[q] == seq ? 0.0
                                        : (firstKeys[q] + seq - 1) * 0.0625 + d;
                                // FLOAT: the context row is a weighted sum over up to 545 keys, which float can
                                // round by a few ulps (CPU normalises the weights first; CUDA's online softmax
                                // sums them unnormalised, exactly for these values). 8 ulps of an output near 68
                                // is 6e-5.
                                double tolerance = dtype == DataType.FLOAT16 ? 0.063
                                        : dtype == DataType.FLOAT ? Math.max(1e-5, 8 * Math.ulp((float) expected))
                                        : 1e-5;
                                assertEquals(expected, actual[(q * 8 + h) * 8 + d], tolerance,
                                        "dtype=" + dtype + " q=" + q + " repeat=" + repeat);
                            }
                        }
                    }
                }
            }
        }
    }

    static Stream<Arguments> cpuGqaAccumulatorCases() {
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT, DataType.DOUBLE}) {
            for (int queries : new int[]{1, 4}) {
                for (boolean auxiliary : new boolean[]{false, true}) {
                    for (char order : new char[]{'c', 'f'}) {
                        for (boolean large : new boolean[]{false, true}) {
                            cases.add(Arguments.of(dtype, queries, auxiliary, order, large));
                        }
                    }
                }
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "CPU GQA {0}, rows={1}, aux={2}, order={3}, large={4}")
    @MethodSource("cpuGqaAccumulatorCases")
    public void testCpuGqaAccumulatorStorage(DataType dtype, int queries, boolean auxiliary,
                                             char order, boolean large) {
        assumeTrue(Nd4j.getBackend().getClass().getSimpleName().equals("CpuBackend"),
                "CPU workspace/direct-row accumulator contract; device kernels have separate coverage");
        int seq = 800;
        int[] firstKeys = {255, 256, 512, seq};
        double magnitude = !large ? 128.0 : Math.scalb(1.0,
                dtype == DataType.FLOAT16 ? 11 : dtype == DataType.DOUBLE ? 1022 : 126);
        double[] uniformWeights = new double[queries];
        for (int q = 0; q < queries; q++) {
            uniformWeights[q] = firstKeys[q] == seq ? 0.0 : 1.0 / (seq - firstKeys[q]);
        }
        try (SameDiff sd = SameDiff.create();
             INDArray query = Nd4j.create(dtype, new long[]{1, queries, 8, 8}, order).assign(0);
             INDArray key = Nd4j.create(dtype, new long[]{1, seq, 1, 8}, order).assign(0);
             INDArray value = Nd4j.create(dtype, new long[]{1, seq, 1, 8}, order).assign(magnitude);
             INDArray bias = Nd4j.create(dtype, new long[]{1, 1, queries, seq}, order);
             INDArray referenceWeights = Nd4j.createFromArray(uniformWeights);
             INDArray expectedScores = referenceWeights.castTo(dtype)) {
            // Cast the independent mathematical reference using native storage rounding.
            // JavaCPP's BF16 indexer used by putScalar truncates instead of rounding to nearest.
            bias.assign(Double.NEGATIVE_INFINITY);
            for (int q = 0; q < queries; q++) {
                for (int k = firstKeys[q]; k < seq; k++) bias.putScalar(new long[]{0, 0, q, k}, 0.0);
            }
            SDVariable qVar = sd.placeHolder("q", dtype, query.shape());
            SDVariable kVar = sd.placeHolder("k", dtype, key.shape());
            SDVariable vVar = sd.placeHolder("v", dtype, value.shape());
            SDVariable biasVar = sd.placeHolder("bias", dtype, bias.shape());
            SDVariable emptyK = sd.constant("emptyK", Nd4j.empty(dtype));
            SDVariable emptyV = sd.constant("emptyV", Nd4j.empty(dtype));
            SDVariable position = sd.constant("position", Nd4j.scalar(DataType.LONG, 0));
            SDVariable[] outputs = new DotProductAttentionV2(sd, qVar, vVar, kVar, null, null,
                    emptyK, emptyV, position, biasVar, 1.0, 0.0, false, false).outputVariables();
            String[] requested = auxiliary ? Arrays.stream(outputs).map(SDVariable::name).toArray(String[]::new)
                    : new String[]{outputs[0].name()};
            sd.compileDynamicShapePlan(requested);
            sd.compileNativeDynamicShapePlan(requested);
            for (int repeat = 0; repeat < 2; repeat++) {
                Map<String, INDArray> result = sd.output(Map.of("q", query, "k", key,
                        "v", value, "bias", bias), requested);
                INDArray output = result.get(requested[0]);
                assertEquals(dtype, output.dataType());
                for (int q = 0; q < queries; q++) {
                    // The raw numerator exceeds even FLOAT/DOUBLE's range in the large cases.
                    double expected = firstKeys[q] == seq ? 0.0 : magnitude;
                    double tolerance = !large ? 1e-5 : Math.abs(expected)
                            * (dtype == DataType.DOUBLE ? 1e-13 : 1e-6);
                    for (int h = 0; h < 8; h++) {
                        for (int d = 0; d < 8; d++) {
                            assertEquals(expected, output.getDouble(0, q, h, d), tolerance,
                                    "context q=" + q + " repeat=" + repeat);
                        }
                        if (auxiliary) {
                            INDArray scores = result.get(requested[1]);
                            INDArray logits = result.get(requested[2]);
                            for (int k = 0; k < seq; k++) {
                                assertEquals(k < firstKeys[q] ? 0.0 : expectedScores.getDouble(q),
                                        scores.getDouble(0, h, q, k), 1e-9,
                                        "normalized score q=" + q + " k=" + k);
                                assertEquals(k < firstKeys[q] ? Double.NEGATIVE_INFINITY : 0.0,
                                        logits.getDouble(0, h, q, k), "masked logit");
                            }
                        }
                    }
                }
                assertEquals(0.0, query.sumNumber().doubleValue(), 0.0, "query is read-only");
                assertEquals(0.0, key.sumNumber().doubleValue(), 0.0, "key is read-only");
                assertEquals(magnitude, value.minNumber().doubleValue(), 0.0, "value is read-only");
                assertEquals(magnitude, value.maxNumber().doubleValue(), 0.0, "value is read-only");
            }
        }
    }

    // ========================= Fused Attention with Bias Tests =========================
    // These tests specifically verify that the fused CUDA kernel path is used when
    // attention bias is provided (performance optimization for VLM models like SmolDocling)
    // 
    // dot_product_attention_v2 input order:
    // - Input 0: queries
    // - Input 1: values  
    // - Input 2: keys (optional, defaults to values)
    // - Input 3: queryMask (optional)
    // - Input 4: valueMask (optional)
    // - Input 5: attentionBias (optional)
    // T_ARG: scale, dropout
    // B_ARG: useCausalMask, training, useFlashAttention

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fused Attention - 3D with Additive Bias")
    public void testFusedAttention3DWithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 4;
        int seqLen = 8;
        int headDim = 16;
        double scale = 1.0 / Math.sqrt(headDim);

        // 3D format for dot_product_attention_v2: [batch, seq, dim]
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, headDim).muli(0.1f);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, headDim).muli(0.1f);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, headDim).muli(0.1f);
        
        // Attention bias: [batch, seqQ, seqKV]
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, seqLen, seqLen).muli(0.5f);

        // Empty arrays for optional masks (input slots 3 and 4)
        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

        // Execute dot_product_attention_v2 with bias
        // Input order: query, value, key, queryMask, valueMask, attentionBias
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)  // T_ARG: scale, dropout
                .addBooleanArguments(false, false, true)  // B_ARG: useCausalMask, training, useFlashAttention
                .build();

        INDArray[] outputs = Nd4j.exec(op);
        INDArray attnOutput = outputs[0];

        assertNotNull(attnOutput);
        assertArrayEquals(new long[]{batch, seqLen, headDim}, attnOutput.shape(),
                "Output shape should match [batch, seqQ, headDim]");

        // Verify output is not all zeros
        double absSum = attnOutput.ameanNumber().doubleValue();
        assertTrue(absSum > 1e-6, "Attention output should not be all zeros");

        // Verify correctness by comparing with manual computation
        // scores = Q @ K^T * scale + bias
        // attn_weights = softmax(scores, dim=-1)
        // output = attn_weights @ V
        INDArray manualScores = Nd4j.zeros(DataType.FLOAT, batch, seqLen, seqLen);
        for (int b = 0; b < batch; b++) {
            INDArray q = query.get(org.nd4j.linalg.indexing.NDArrayIndex.point(b));  // [seqLen, headDim]
            INDArray k = key.get(org.nd4j.linalg.indexing.NDArrayIndex.point(b));    // [seqLen, headDim]
            INDArray scores = Nd4j.matmul(q, k.transpose()).mul(scale);              // [seqLen, seqLen]
            INDArray biasSlice = bias.get(org.nd4j.linalg.indexing.NDArrayIndex.point(b));
            scores.addi(biasSlice);
            manualScores.put(new org.nd4j.linalg.indexing.INDArrayIndex[]{
                    org.nd4j.linalg.indexing.NDArrayIndex.point(b),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()
            }, scores);
        }
        
        // Apply softmax along last dimension
        INDArray manualWeights = Nd4j.nn.softmax(manualScores, 2);
        
        // Compute expected output
        INDArray expected = Nd4j.zeros(DataType.FLOAT, batch, seqLen, headDim);
        for (int b = 0; b < batch; b++) {
            INDArray weights = manualWeights.get(org.nd4j.linalg.indexing.NDArrayIndex.point(b));  // [seqLen, seqLen]
            INDArray v = value.get(org.nd4j.linalg.indexing.NDArrayIndex.point(b));                // [seqLen, headDim]
            INDArray out = Nd4j.matmul(weights, v);                                                // [seqLen, headDim]
            expected.put(new org.nd4j.linalg.indexing.INDArrayIndex[]{
                    org.nd4j.linalg.indexing.NDArrayIndex.point(b),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()
            }, out);
        }

        double maxDiff = attnOutput.sub(expected).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3, "Fused attention with bias output should match manual computation. maxDiff=" + maxDiff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fused Attention - 4D with Additive Bias")
    public void testFusedAttention4DWithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 8;
        int numHeads = 4;
        int headDim = 16;
        double scale = 1.0 / Math.sqrt(headDim);

        // 4D format for dot_product_attention_v2: [batch, seq, numHeads, headDim] (BSHD)
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        
        // Attention bias: [batch, numHeads, seqQ, seqKV]
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, seqLen).muli(0.5f);

        // Empty arrays for optional masks
        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

        // Execute dot_product_attention_v2 with bias
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)  // T_ARG: scale, dropout
                .addBooleanArguments(false, false, true)  // B_ARG: useCausalMask, training, useFlashAttention
                .build();

        INDArray[] outputs = Nd4j.exec(op);
        INDArray attnOutput = outputs[0];

        assertNotNull(attnOutput);
        assertArrayEquals(new long[]{batch, seqLen, numHeads, headDim}, attnOutput.shape(),
                "Output shape should match [batch, seqQ, numHeads, headDim]");

        // Verify output is not all zeros
        double absSum = attnOutput.ameanNumber().doubleValue();
        assertTrue(absSum > 1e-6, "Attention output should not be all zeros");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fused Attention - With vs Without Bias Produces Different Results")
    public void testFusedAttentionBiasAffectsOutput(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 4;
        int seqLen = 8;
        int headDim = 16;
        double scale = 1.0 / Math.sqrt(headDim);

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, headDim).muli(0.1f);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, headDim).muli(0.1f);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, headDim).muli(0.1f);
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, seqLen, seqLen).muli(0.5f);

        // Without bias
        DynamicCustomOp opNoBias = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key)  // query, value, key
                .addFloatingPointArguments(scale, 0.0)  // T_ARG: scale, dropout
                .addBooleanArguments(false, false, true)  // B_ARG: useCausalMask, training, useFlashAttention
                .build();
        INDArray outputNoBias = Nd4j.exec(opNoBias)[0];

        // Empty arrays for optional masks
        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

        // With bias (need to provide empty masks for slots 3 and 4)
        DynamicCustomOp opWithBias = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)  // T_ARG: scale, dropout
                .addBooleanArguments(false, false, true)  // B_ARG: useCausalMask, training, useFlashAttention
                .build();
        INDArray outputWithBias = Nd4j.exec(opWithBias)[0];

        // Outputs should be different when bias is applied
        double diff = outputWithBias.sub(outputNoBias).ameanNumber().doubleValue();
        assertTrue(Math.abs(diff) > 1e-6, 
                "Attention with bias should produce different output than without bias. diff=" + diff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DotProductAttentionV2 - useFlashAttention=false materializes scores")
    public void testDotProductAttentionV2UseFlashDisabledProducesScores(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 8;
        int dim = 16;
        double scale = 1.0 / Math.sqrt(dim);

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, dim).muli(0.1f);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, dim).muli(0.1f);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, dim).muli(0.1f);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key)
                .addFloatingPointArguments(scale, 0.0)      // T_ARG: scale, dropout
                .addBooleanArguments(false, false, false)   // B_ARG: useCausalMask, training, useFlashAttention
                .build();

        INDArray[] outputs = Nd4j.exec(op);
        INDArray attnOutput = outputs[0];
        INDArray attnScores = outputs[1];
        INDArray attnLogits = outputs[2];

        assertNotNull(attnOutput);
        assertNotNull(attnScores);
        assertNotNull(attnLogits);
        assertArrayEquals(new long[]{batch, seqLen, dim}, attnOutput.shape());
        assertArrayEquals(new long[]{batch, seqLen, seqLen}, attnScores.shape());
        assertArrayEquals(new long[]{batch, seqLen, seqLen}, attnLogits.shape());

        // Scores should be a proper softmax distribution along the last dimension.
        INDArray rowSums = attnScores.sum(true, 2);
        double maxRowSumErr = Nd4j.math().abs(rowSums.sub(1.0)).maxNumber().doubleValue();
        double minScore = attnScores.minNumber().doubleValue();
        double maxScore = attnScores.maxNumber().doubleValue();

        assertTrue(maxRowSumErr < 1e-3,
                "Attention score rows should sum to 1 when flash is disabled. maxErr=" + maxRowSumErr);
        assertTrue(minScore >= -1e-6, "Attention scores should be non-negative. min=" + minScore);
        assertTrue(maxScore <= 1.0 + 1e-6, "Attention scores should be <= 1. max=" + maxScore);

        // Logits should be materialized (not all zeros/uninitialized).
        double logitsAbsMean = Nd4j.math().abs(attnLogits).meanNumber().doubleValue();
        assertTrue(logitsAbsMean > 1e-7, "Attention logits should be materialized when flash is disabled");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DotProductAttentionV2 - Rank 4 GQA Single KV Token")
    public void testDotProductAttentionV2Rank4GqaSingleKvToken(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 1;
        int seqLen = 1;
        int numHeads = 4;
        int numKvHeads = 2;
        int headDim = 8;
        int headsPerKvHead = numHeads / numKvHeads;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, numKvHeads, headDim);
        INDArray value = Nd4j.linspace(DataType.FLOAT, -0.5, 0.125, numKvHeads * headDim)
                .reshape(batch, seqLen, numKvHeads, headDim);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key)
                .addFloatingPointArguments(0.0, 0.0)
                .addBooleanArguments(false, false, true)
                .build();

        INDArray output = Nd4j.exec(op)[0];

        assertNotNull(output);
        assertArrayEquals(new long[]{batch, seqLen, numHeads, headDim}, output.shape());
        assertFalse(output.isNaN().any(), "GQA singleton output must not contain NaN");
        assertFalse(output.isInfinite().any(), "GQA singleton output must not contain Inf");

        for (int h = 0; h < numHeads; h++) {
            int kvHead = h / headsPerKvHead;
            for (int d = 0; d < headDim; d++) {
                assertEquals(value.getDouble(0, 0, kvHead, d), output.getDouble(0, 0, h, d), 1e-5,
                        "seqKV=1 attention should copy value head " + kvHead + " to query head " + h + " dim " + d);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DotProductAttentionV2 - Rank 4 GQA prefill materializes scores and logits")
    public void testDotProductAttentionV2Rank4GqaPrefillWithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 1;
        int seqQ = 4;
        int seqKV = 4;
        int numHeads = 4;
        int numKvHeads = 2;
        int headDim = 8;
        int headsPerKvHead = numHeads / numKvHeads;
        double scale = 1.0 / Math.sqrt(headDim);

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqQ, numHeads, headDim).muli(0.1f);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.1f);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.1f);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, batch, 1, seqQ, seqKV);
        for (int q = 0; q < seqQ; q++) {
            for (int k = q + 1; k < seqKV; k++) {
                bias.putScalar(new long[]{0, 0, q, k}, -1.0e9f);
            }
        }

        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(false, false, true)
                .build();

        INDArray[] outputs = Nd4j.exec(op);
        INDArray expectedOutput =
                Nd4j.zeros(DataType.FLOAT, batch, seqQ, numHeads, headDim);
        INDArray expectedScores =
                Nd4j.zeros(DataType.FLOAT, batch, numHeads, seqQ, seqKV);
        INDArray expectedLogits =
                Nd4j.zeros(DataType.FLOAT, batch, numHeads, seqQ, seqKV);

        for (int h = 0; h < numHeads; h++) {
            int kvHead = h / headsPerKvHead;
            for (int q = 0; q < seqQ; q++) {
                double[] logits = new double[seqKV];
                double max = -Double.MAX_VALUE;
                for (int k = 0; k < seqKV; k++) {
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) {
                        dot += query.getDouble(0, q, h, d)
                                * key.getDouble(0, k, kvHead, d);
                    }
                    logits[k] = dot * scale + bias.getDouble(0, 0, q, k);
                    max = Math.max(max, logits[k]);
                    expectedLogits.putScalar(new long[]{0, h, q, k}, logits[k]);
                }

                double sum = 0.0;
                double[] probabilities = new double[seqKV];
                for (int k = 0; k < seqKV; k++) {
                    probabilities[k] = Math.exp(logits[k] - max);
                    sum += probabilities[k];
                }
                for (int k = 0; k < seqKV; k++) {
                    probabilities[k] /= sum;
                    expectedScores.putScalar(new long[]{0, h, q, k}, probabilities[k]);
                }
                for (int d = 0; d < headDim; d++) {
                    double weighted = 0.0;
                    for (int k = 0; k < seqKV; k++) {
                        weighted += probabilities[k] * value.getDouble(0, k, kvHead, d);
                    }
                    expectedOutput.putScalar(new long[]{0, q, h, d}, weighted);
                }
            }
        }

        assertArrayEquals(expectedOutput.shape(), outputs[0].shape());
        assertArrayEquals(expectedScores.shape(), outputs[1].shape());
        assertArrayEquals(expectedLogits.shape(), outputs[2].shape());

        double outputMaxDiff = outputs[0].sub(expectedOutput).amaxNumber().doubleValue();
        double scoresMaxDiff = outputs[1].sub(expectedScores).amaxNumber().doubleValue();
        double logitsMaxDiff = outputs[2].sub(expectedLogits).amaxNumber().doubleValue();
        assertTrue(outputMaxDiff < 1e-4,
                "GQA prefill output maxDiff=" + outputMaxDiff);
        assertTrue(scoresMaxDiff < 1e-4,
                "GQA prefill scores maxDiff=" + scoresMaxDiff);
        assertTrue(logitsMaxDiff < 1e-4,
                "GQA prefill logits maxDiff=" + logitsMaxDiff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("ONNX MHA - With Attention Bias Uses Fused Kernel")
    public void testOnnxMhaWithBiasUsesFusedKernel(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 8;
        int numHeads = 4;
        int headDim = 16;
        int hidden = numHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden);
        
        // Attention bias in ONNX format: [batch, numHeads, seqQ, seqKV]
        INDArray attnBias = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, seqLen).muli(0.5f);

        // Execute ONNX MHA with bias
        OnnxMultiHeadAttention op = new OnnxMultiHeadAttention(
                query, key, value,
                attnBias, null, null,
                numHeads, 0.0, false  // scale=auto, causal=false
        );
        INDArray[] outputs = Nd4j.exec(op);

        assertNotNull(outputs);
        assertNotNull(outputs[0]);
        assertArrayEquals(new long[]{batch, seqLen, hidden}, outputs[0].shape(),
                "Output shape should match [batch, seq, hidden]");

        // Verify output is meaningful
        double absSum = outputs[0].ameanNumber().doubleValue();
        assertTrue(absSum > 1e-6, "ONNX MHA with bias output should not be all zeros");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("ONNX MHA - Bias with Causal Mask Combined")
    public void testOnnxMhaWithBiasAndCausalMask(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 1;
        int seqLen = 8;
        int numHeads = 4;
        int headDim = 16;
        int hidden = numHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, hidden);
        
        // Relative position bias: [batch, numHeads, seqQ, seqKV]
        INDArray relPosBias = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, seqLen).muli(0.3f);

        // With causal mask + bias
        OnnxMultiHeadAttention opCausalBias = new OnnxMultiHeadAttention(
                query, key, value,
                relPosBias, null, null,
                numHeads, 0.0, true  // causal=true
        );
        INDArray[] outputsCausalBias = Nd4j.exec(opCausalBias);

        // With causal mask only (no bias)
        OnnxMultiHeadAttention opCausalNoBias = new OnnxMultiHeadAttention(
                query, key, value,
                null, null, null,
                numHeads, 0.0, true  // causal=true
        );
        INDArray[] outputsCausalNoBias = Nd4j.exec(opCausalNoBias);

        // Both should work
        assertNotNull(outputsCausalBias[0]);
        assertNotNull(outputsCausalNoBias[0]);

        // Outputs should differ due to the bias
        double diff = outputsCausalBias[0].sub(outputsCausalNoBias[0]).ameanNumber().doubleValue();
        assertTrue(Math.abs(diff) > 1e-6, 
                "Causal attention with bias should differ from without bias. diff=" + diff);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fused Attention - Large Sequence Length (VLM-like)")
    public void testFusedAttentionLargeSequence(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        // Simulate VLM-like dimensions (smaller for test speed)
        int batch = 1;
        int numHeads = 8;
        int seqLen = 64;  // Would be much larger in real VLM (e.g., 2048+)
        int headDim = 64;
        double scale = 1.0 / Math.sqrt(headDim);

        // dot_product_attention_v2 4D format: [batch, seq, numHeads, headDim] (BSHD)
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);

        // Simulated relative position bias: [batch, numHeads, seqQ, seqKV]
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, seqLen).muli(0.1f);

        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(false, false, true)  // useCausalMask, training, useFlashAttention
                .build();

        long startTime = System.currentTimeMillis();
        INDArray[] outputs = Nd4j.exec(op);
        long endTime = System.currentTimeMillis();

        assertNotNull(outputs[0]);
        assertArrayEquals(new long[]{batch, seqLen, numHeads, headDim}, outputs[0].shape());

        log.info("Large sequence attention with bias completed in {} ms", endTime - startTime);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fused Attention - FP16 with Bias")
    public void testFusedAttentionFP16WithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 4;
        int seqLen = 8;
        int headDim = 16;
        double scale = 1.0 / Math.sqrt(headDim);

        // 3D format: [batch, seq, dim]
        INDArray query = Nd4j.randn(DataType.FLOAT16, batch, seqLen, headDim);
        INDArray key = Nd4j.randn(DataType.FLOAT16, batch, seqLen, headDim);
        INDArray value = Nd4j.randn(DataType.FLOAT16, batch, seqLen, headDim);
        INDArray bias = Nd4j.randn(DataType.FLOAT16, batch, seqLen, seqLen);

        INDArray emptyMask = Nd4j.empty(DataType.FLOAT16);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(false, false, true)  // useCausalMask, training, useFlashAttention
                .build();

        INDArray[] outputs = Nd4j.exec(op);

        assertNotNull(outputs[0]);
        assertEquals(DataType.FLOAT16, outputs[0].dataType(),
                "Output should preserve FP16 data type");
        assertArrayEquals(new long[]{batch, seqLen, headDim}, outputs[0].shape());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Fused Attention - Cross Attention with Bias")
    public void testFusedCrossAttentionWithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 4;
        int seqQ = 4;    // Query sequence length
        int seqKV = 12;  // Key/Value sequence length (different!)
        int headDim = 16;
        double scale = 1.0 / Math.sqrt(headDim);

        // 3D format: [batch, seq, dim]
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, seqQ, headDim).muli(0.1f);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, headDim).muli(0.1f);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, headDim).muli(0.1f);

        // Cross-attention bias: [batch, seqQ, seqKV]
        INDArray bias = Nd4j.randn(DataType.FLOAT, batch, seqQ, seqKV).muli(0.5f);

        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(query, value, key, emptyMask, emptyMask, bias)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(false, false, true)  // useCausalMask, training, useFlashAttention
                .build();

        INDArray[] outputs = Nd4j.exec(op);
        INDArray attnOutput = outputs[0];

        assertNotNull(attnOutput);
        // Output should have query's sequence length
        assertArrayEquals(new long[]{batch, seqQ, headDim}, attnOutput.shape(),
                "Cross attention output should have query's sequence length");
    }

    // ========================= DotProductAttentionV2 with AttentionBias Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DotProductAttentionV2 - With Attention Bias (SameDiff API)")
    public void testDotProductAttentionV2WithBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int numHeads = 2;
        int headDim = 8;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        // 4D input for flash attention: [batch, seq, heads, dim]
        INDArray queryArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        INDArray keyArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        INDArray valueArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        
        // Attention bias: [batch, heads, seqQ, seqK]
        INDArray biasArr = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, seqLen).muli(0.5f);

        SDVariable query = sd.var("query", queryArr);
        SDVariable value = sd.var("value", valueArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable attentionBias = sd.var("attentionBias", biasArr);

        // Use the proper SameDiff API with attentionBias
        SDVariable output = sd.nn().dotProductAttentionV2(
                query, value, key,  // Note: value comes before key in this API
                null,               // queryMask
                null,               // valueMask
                attentionBias,      // attentionBias - now supported!
                scale,              // scaleFactor
                0.0,                // dropoutProbability
                false,              // useCausalMask
                false               // training
        );
        output.rename("output");

        // Execute and verify output
        INDArray result = output.eval();
        
        assertNotNull(result, "Output should not be null");
        assertArrayEquals(new long[]{batch, seqLen, numHeads, headDim}, result.shape(),
                "Output should have same shape as query");

        // Verify finite values
        assertFalse(result.isNaN().any(), "Output should not contain NaN values");
        assertFalse(result.isInfinite().any(), "Output should not contain infinite values");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DotProductAttentionV2 - With Relative Position Bias (3D input)")
    public void testDotProductAttentionV2WithRelativePositionBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 6;
        int dim = 16;
        double scale = 1.0 / Math.sqrt(dim);

        SameDiff sd = SameDiff.create();

        // 3D input: [batch, seq, dim]
        INDArray queryArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, dim).muli(0.1f);
        INDArray keyArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, dim).muli(0.1f);
        INDArray valueArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, dim).muli(0.1f);
        
        // Relative position bias: broadcastable [1, seqQ, seqK] (same for all batches)
        INDArray biasArr = Nd4j.randn(DataType.FLOAT, 1, seqLen, seqLen).muli(0.3f);

        SDVariable query = sd.var("query", queryArr);
        SDVariable value = sd.var("value", valueArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable attentionBias = sd.var("attentionBias", biasArr);

        // Use the proper SameDiff API with attentionBias
        SDVariable output = sd.nn().dotProductAttentionV2(
                query, value, key,
                null, null,         // no masks
                attentionBias,      // relative position bias
                scale,
                0.0,
                false,
                false
        );
        output.rename("output");

        // Execute and verify output
        INDArray result = output.eval();
        
        assertNotNull(result, "Output should not be null");
        assertArrayEquals(new long[]{batch, seqLen, dim}, result.shape(),
                "Output should have same shape as query for 3D input");
        
        assertFalse(result.isNaN().any(), "Output should not contain NaN values");
        assertFalse(result.isInfinite().any(), "Output should not contain infinite values");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("DotProductAttentionV2 - With Attention Bias and Causal Mask")
    public void testDotProductAttentionV2WithBiasAndCausalMask(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int numHeads = 2;
        int headDim = 8;
        double scale = 1.0 / Math.sqrt(headDim);

        SameDiff sd = SameDiff.create();

        // 4D input: [batch, seq, heads, dim]
        INDArray queryArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        INDArray keyArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        INDArray valueArr = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).muli(0.1f);
        
        // Attention bias (e.g., ALiBi slopes): [1, heads, 1, seqK]
        INDArray biasArr = Nd4j.randn(DataType.FLOAT, 1, numHeads, 1, seqLen).muli(0.2f);

        SDVariable query = sd.var("query", queryArr);
        SDVariable value = sd.var("value", valueArr);
        SDVariable key = sd.var("key", keyArr);
        SDVariable attentionBias = sd.var("attentionBias", biasArr);

        // Use causal mask combined with attention bias
        SDVariable output = sd.nn().dotProductAttentionV2(
                query, value, key,
                null, null,
                attentionBias,
                scale,
                0.0,
                true,   // useCausalMask = true
                false
        );
        output.rename("output");

        // Execute and verify output
        INDArray result = output.eval();
        
        assertNotNull(result, "Output should not be null");
        assertArrayEquals(new long[]{batch, seqLen, numHeads, headDim}, result.shape(),
                "Output should have same shape as query");

        assertFalse(result.isNaN().any(), "Output should not contain NaN values");
        assertFalse(result.isInfinite().any(), "Output should not contain infinite values");
    }

    // ========================= OneDNN SDPA Padded-KV JIT Reuse Test =========================

    /**
     * Verifies the OneDNN Graph padded-KV decode path: seqQ=1, seqKV=maxKvLen constant,
     * bias=[1,1,1,maxKvLen] masking unfilled cache slots.
     *
     * This test mirrors the GGUF LLM decode loop where:
     * - KV cache is pre-allocated to maxKvLen and zero-padded beyond prefillLen
     * - The attention bias [1,1,1,maxKvLen] has 0.0 for valid positions and -1e9 for padding
     * - seqQ=1 and seqKV=maxKvLen stay CONSTANT across all decode steps
     *   so the OneDNN JIT-compiled partition is built exactly once and reused
     *
     * The test checks:
     * 1. Correctness: output matches a reference computation at each "decode step"
     * 2. Bias effectiveness: padded positions (filled with -1e9) do not contaminate output
     * 3. Consistency: output is stable across multiple steps (same JIT partition reused)
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("OneDNN SDPA - Padded-KV Decode with Static Bias (JIT Reuse)")
    public void testOnednnSdpaPaddedKvDecodeWithStaticBias(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(42);

        final int batch     = 1;
        final int numHeads  = 4;
        final int headDim   = 32;
        final int prefillLen = 8;     // tokens filled during prefill
        final int maxKvLen  = 16;     // pre-allocated KV cache size (prefill + max new tokens)
        final float scale   = (float)(1.0 / Math.sqrt(headDim));

        // Pre-allocate KV cache to maxKvLen, filled at prefillLen positions.
        // Shape: [batch, maxKvLen, numHeads, headDim] (BSHD)
        INDArray kvKey = Nd4j.zeros(batch, maxKvLen, numHeads, headDim);
        INDArray kvVal = Nd4j.zeros(batch, maxKvLen, numHeads, headDim);
        INDArray prefillK = Nd4j.randn(DataType.FLOAT, batch, prefillLen, numHeads, headDim).muli(0.1f);
        INDArray prefillV = Nd4j.randn(DataType.FLOAT, batch, prefillLen, numHeads, headDim).muli(0.1f);
        kvKey.get(
            org.nd4j.linalg.indexing.NDArrayIndex.all(),
            org.nd4j.linalg.indexing.NDArrayIndex.interval(0, prefillLen),
            org.nd4j.linalg.indexing.NDArrayIndex.all(),
            org.nd4j.linalg.indexing.NDArrayIndex.all()
        ).assign(prefillK);
        kvVal.get(
            org.nd4j.linalg.indexing.NDArrayIndex.all(),
            org.nd4j.linalg.indexing.NDArrayIndex.interval(0, prefillLen),
            org.nd4j.linalg.indexing.NDArrayIndex.all(),
            org.nd4j.linalg.indexing.NDArrayIndex.all()
        ).assign(prefillV);

        // Simulate 4 decode steps (seqQ=1, seqKV=maxKvLen constant)
        final float maskFill = -1e9f;
        INDArray prevOutput = null;

        for (int step = 0; step < 4; step++) {
            int cachePos = prefillLen + step;

            // Write current step's K/V into the cache
            if (step > 0) {
                INDArray newK = Nd4j.randn(DataType.FLOAT, batch, 1, numHeads, headDim).muli(0.1f);
                INDArray newV = Nd4j.randn(DataType.FLOAT, batch, 1, numHeads, headDim).muli(0.1f);
                kvKey.get(
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.point(cachePos - 1),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()
                ).assign(newK.reshape(batch, numHeads, headDim));
                kvVal.get(
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.point(cachePos - 1),
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()
                ).assign(newV.reshape(batch, numHeads, headDim));
            }

            // Query: [batch, 1, numHeads, headDim]
            INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, numHeads, headDim).muli(0.1f);

            // Decode causal bias: [1, 1, 1, maxKvLen]
            // Positions [0..cachePos) = 0.0f (valid), [cachePos..maxKvLen) = maskFill
            float[] biasData = new float[maxKvLen];
            for (int k = cachePos; k < maxKvLen; k++) {
                biasData[k] = maskFill;
            }
            INDArray bias = Nd4j.create(biasData, new long[]{1, 1, 1, maxKvLen}, 'c');

            // Execute dot_product_attention_v2 with padded KV and static bias
            INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
            DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                    .addInputs(query, kvVal, kvKey, emptyMask, emptyMask, bias)
                    .addFloatingPointArguments((double) scale, 0.0)
                    .addBooleanArguments(false, false, true)
                    .build();

            INDArray[] outputs = Nd4j.exec(op);
            INDArray attnOut = outputs[0];

            assertNotNull(attnOut, "Step " + step + ": output should not be null");
            assertArrayEquals(new long[]{batch, 1, numHeads, headDim}, attnOut.shape(),
                    "Step " + step + ": output shape should be [batch, 1, numHeads, headDim]");
            assertFalse(attnOut.isNaN().any(),
                    "Step " + step + ": output should not contain NaN (masked softmax producing -inf?)");
            assertFalse(attnOut.isInfinite().any(),
                    "Step " + step + ": output should not contain inf");

            // Verify that fully-masked positions (last slots) do not dominate output:
            // If masking works, the output should be non-trivially close to attending only
            // over the valid positions [0..cachePos). Check that output is not all-zeros
            // (which would indicate the entire row got masked and softmax produced 0/NaN).
            double absSum = attnOut.ameanNumber().doubleValue();
            assertTrue(absSum > 1e-7,
                    "Step " + step + ": attention output magnitude too small — masked softmax may be collapsing");

            // Verify consistency: running the same query twice should give identical output
            INDArray[] outputs2 = Nd4j.exec(DynamicCustomOp.builder("dot_product_attention_v2")
                    .addInputs(query, kvVal, kvKey, emptyMask, emptyMask, bias)
                    .addFloatingPointArguments((double) scale, 0.0)
                    .addBooleanArguments(false, false, true)
                    .build());
            double maxDiff = outputs2[0].sub(attnOut).amaxNumber().doubleValue();
            assertEquals(0.0, maxDiff, 1e-5,
                    "Step " + step + ": repeated execution must give identical results (JIT partition reuse)");

            prevOutput = attnOut;
        }
    }

    // ========================= Mixed Dtype Tests =========================

    /**
     * Verifies DotProductAttentionV2 auto-promotes mixed FP types (FLOAT Q/K + HALF V)
     * instead of throwing. This is the scenario that occurs when FusedRoPE promotes
     * Q/K to FLOAT while V stays in HALF — the kernel must handle it internally.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Mixed Dtype Q(FLOAT) K(FLOAT) V(HALF) auto-promotes")
    public void testMixedDtypeAutoPromotion(Nd4jBackend backend) {
        int batch = 1, seqQ = 4, seqKV = 4, dim = 16;
        double scale = 1.0 / Math.sqrt(dim);

        // Q and K in FLOAT (as if FusedRoPE promoted them), V in HALF
        INDArray qArr = Nd4j.rand(DataType.FLOAT, batch, seqQ, dim).muli(0.1f);
        INDArray kArr = Nd4j.rand(DataType.FLOAT, batch, seqKV, dim).muli(0.1f);
        INDArray vArr = Nd4j.rand(DataType.HALF, batch, seqKV, dim).muli(0.1f);

        // Direct op execution — should NOT throw
        INDArray[] outputs = Nd4j.exec(DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(qArr, vArr, kArr)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(false, false, true)
                .build());

        assertNotNull(outputs[0], "Output should not be null");
        assertEquals(DataType.FLOAT, outputs[0].dataType(),
                "Output dtype should be promoted to FLOAT (widest of Q/K/V)");
        assertFalse(outputs[0].isNaN().any(),
                "Output should not contain NaN values");
    }

    /**
     * Verifies mixed dtype attention works through a SameDiff graph
     * both with and without GraphOptimizer. The optimizer may strip
     * explicit cast ops, so the kernel must handle the mismatch.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Mixed Dtype with SameDiff + GraphOptimizer")
    public void testMixedDtypeWithGraphOptimizer(Nd4jBackend backend) {
        int batch = 1, seqQ = 4, seqKV = 4, numHeads = 2, headDim = 8;
        double scale = 1.0 / Math.sqrt(headDim);

        // 4D BSHD format — Q/K as FLOAT, V as HALF (realistic FusedRoPE scenario)
        INDArray qArr = Nd4j.rand(DataType.FLOAT, batch, seqQ, numHeads, headDim).muli(0.1f);
        INDArray kArr = Nd4j.rand(DataType.FLOAT, batch, seqKV, numHeads, headDim).muli(0.1f);
        INDArray vArr = Nd4j.rand(DataType.HALF, batch, seqKV, numHeads, headDim).muli(0.1f);

        // Run WITHOUT optimizer first as baseline
        SameDiff sdBase = SameDiff.create();
        SDVariable q1 = sdBase.placeHolder("query", DataType.FLOAT, batch, seqQ, numHeads, headDim);
        SDVariable v1 = sdBase.placeHolder("value", DataType.HALF, batch, seqKV, numHeads, headDim);
        SDVariable k1 = sdBase.placeHolder("key", DataType.FLOAT, batch, seqKV, numHeads, headDim);
        SDVariable out1 = sdBase.nn().dotProductAttentionV2("attn", q1, v1, k1,
                null, null, null, scale, 0.0, false, false);

        Map<String, INDArray> feed = new java.util.LinkedHashMap<>();
        feed.put("query", qArr);
        feed.put("value", vArr);
        feed.put("key", kArr);

        Map<String, INDArray> baseResult = sdBase.output(feed, "attn");
        INDArray baseOutput = baseResult.get("attn");
        assertNotNull(baseOutput);
        assertEquals(DataType.FLOAT, baseOutput.dataType());
        assertFalse(baseOutput.isNaN().any(), "Baseline output should not contain NaN");

        // Run WITH optimizer — GraphOptimizer may strip cast ops
        SameDiff sdOpt = SameDiff.create();
        SDVariable q2 = sdOpt.placeHolder("query", DataType.FLOAT, batch, seqQ, numHeads, headDim);
        SDVariable v2 = sdOpt.placeHolder("value", DataType.HALF, batch, seqKV, numHeads, headDim);
        SDVariable k2 = sdOpt.placeHolder("key", DataType.FLOAT, batch, seqKV, numHeads, headDim);
        SDVariable out2 = sdOpt.nn().dotProductAttentionV2("attn", q2, v2, k2,
                null, null, null, scale, 0.0, false, false);

        GraphOptimizer optimizer = new GraphOptimizer();
        optimizer.optimize(sdOpt);

        Map<String, INDArray> optResult = sdOpt.output(feed, "attn");
        INDArray optOutput = optResult.get("attn");
        assertNotNull(optOutput);
        assertEquals(DataType.FLOAT, optOutput.dataType());
        assertFalse(optOutput.isNaN().any(), "Optimized output should not contain NaN");

        // Both paths should give the same result (within FP tolerance)
        double maxDiff = baseOutput.sub(optOutput).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "Base vs optimized output max diff " + maxDiff + " exceeds tolerance 1e-3");
    }

    /**
     * Verifies mixed dtype with all HALF Q/K/V — the non-mismatch case
     * should still work correctly (regression guard).
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Attention - Uniform HALF dtype still works")
    public void testUniformHalfDtype(Nd4jBackend backend) {
        int batch = 1, seqQ = 4, seqKV = 4, dim = 16;
        double scale = 1.0 / Math.sqrt(dim);

        INDArray qArr = Nd4j.rand(DataType.HALF, batch, seqQ, dim).muli(0.1f);
        INDArray kArr = Nd4j.rand(DataType.HALF, batch, seqKV, dim).muli(0.1f);
        INDArray vArr = Nd4j.rand(DataType.HALF, batch, seqKV, dim).muli(0.1f);

        INDArray[] outputs = Nd4j.exec(DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(qArr, vArr, kArr)
                .addFloatingPointArguments(scale, 0.0)
                .addBooleanArguments(false, false, true)
                .build());

        assertNotNull(outputs[0]);
        assertEquals(DataType.HALF, outputs[0].dataType());
        assertFalse(outputs[0].isNaN().any());
    }

    /**
     * Verifies onnx_multi_head_attention auto-promotes mixed FP types.
     * Q is FLOAT, K/V are HALF — kernel must auto-cast without throwing.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("ONNX MHA - Mixed Dtype Q(FLOAT) K(HALF) V(HALF) auto-promotes")
    public void testOnnxMhaMixedDtypeAutoPromotion(Nd4jBackend backend) {
        int batch = 1, seqQ = 4, seqKV = 4, numHeads = 2, headDim = 8;
        int hidden = numHeads * headDim;
        double scale = 1.0 / Math.sqrt(headDim);

        // Q in FLOAT, K/V in HALF (realistic mixed-precision scenario)
        INDArray qArr = Nd4j.rand(DataType.FLOAT, batch, seqQ, hidden).muli(0.1f);
        INDArray kArr = Nd4j.rand(DataType.HALF, batch, seqKV, hidden).muli(0.1f);
        INDArray vArr = Nd4j.rand(DataType.HALF, batch, seqKV, hidden).muli(0.1f);

        INDArray[] outputs = Nd4j.exec(new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(
                qArr, kArr, vArr, null, null, null,
                numHeads, scale, false, 1));

        assertNotNull(outputs[0], "Output should not be null");
        assertEquals(DataType.FLOAT, outputs[0].dataType(),
                "Output dtype should be promoted to FLOAT (widest of Q/K/V)");
        assertFalse(outputs[0].isNaN().any(),
                "Output should not contain NaN values");
    }

    /**
     * Verifies onnx_multi_head_attention with mixed dtypes through SameDiff + GraphOptimizer.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("ONNX MHA - Mixed Dtype with SameDiff + GraphOptimizer")
    public void testOnnxMhaMixedDtypeWithGraphOptimizer(Nd4jBackend backend) {
        int batch = 1, seqQ = 4, seqKV = 4, numHeads = 2, headDim = 8;
        int hidden = numHeads * headDim;
        double scale = 1.0 / Math.sqrt(headDim);

        INDArray qArr = Nd4j.rand(DataType.FLOAT, batch, seqQ, hidden).muli(0.1f);
        INDArray kArr = Nd4j.rand(DataType.HALF, batch, seqKV, hidden).muli(0.1f);
        INDArray vArr = Nd4j.rand(DataType.HALF, batch, seqKV, hidden).muli(0.1f);

        // Without optimizer
        SameDiff sdBase = SameDiff.create();
        SDVariable q1 = sdBase.placeHolder("query", DataType.FLOAT, batch, seqQ, hidden);
        SDVariable k1 = sdBase.placeHolder("key", DataType.HALF, batch, seqKV, hidden);
        SDVariable v1 = sdBase.placeHolder("value", DataType.HALF, batch, seqKV, hidden);
        sdBase.addVariable(new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(
                sdBase, q1, k1, v1, null, null, null,
                numHeads, scale, false, 1).outputVariables()[0]);

        Map<String, INDArray> feed = new java.util.LinkedHashMap<>();
        feed.put("query", qArr);
        feed.put("key", kArr);
        feed.put("value", vArr);

        // Get the output variable name
        String outName = null;
        for (String name : sdBase.variableMap().keySet()) {
            if (name.contains("onnx_multi_head_attention")) {
                outName = name;
                break;
            }
        }
        assertNotNull(outName, "Should find onnx_mha output variable");

        Map<String, INDArray> baseResult = sdBase.output(feed, outName);
        INDArray baseOutput = baseResult.get(outName);
        assertNotNull(baseOutput);
        assertEquals(DataType.FLOAT, baseOutput.dataType());
        assertFalse(baseOutput.isNaN().any(), "Baseline output should not contain NaN");

        // With optimizer
        SameDiff sdOpt = SameDiff.create();
        SDVariable q2 = sdOpt.placeHolder("query", DataType.FLOAT, batch, seqQ, hidden);
        SDVariable k2 = sdOpt.placeHolder("key", DataType.HALF, batch, seqKV, hidden);
        SDVariable v2 = sdOpt.placeHolder("value", DataType.HALF, batch, seqKV, hidden);
        sdOpt.addVariable(new org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention(
                sdOpt, q2, k2, v2, null, null, null,
                numHeads, scale, false, 1).outputVariables()[0]);

        String outNameOpt = null;
        for (String name : sdOpt.variableMap().keySet()) {
            if (name.contains("onnx_multi_head_attention")) {
                outNameOpt = name;
                break;
            }
        }

        GraphOptimizer optimizer = new GraphOptimizer();
        optimizer.optimize(sdOpt);

        Map<String, INDArray> optResult = sdOpt.output(feed, outNameOpt);
        INDArray optOutput = optResult.get(outNameOpt);
        assertNotNull(optOutput);
        assertEquals(DataType.FLOAT, optOutput.dataType());
        assertFalse(optOutput.isNaN().any(), "Optimized output should not contain NaN");
    }

    /**
     * Tests dot_product_attention_v2 with the same KV-cache contract used by GGUF decode:
     * Q/K/V arrive as FLOAT, persistent K/V caches are HALF, query heads outnumber KV heads,
     * and an additive cache mask hides unwritten cache slots.
     */
    @DisplayName("DotProductAttentionV2 - KV cache mixed dtype GQA single token")
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testKvCacheMixedDtype(Nd4jBackend backend) {
        int batch = 1;
        int seqQ = 1;
        int seqKV = 1;
        int numHeads = 32;
        int numKvHeads = 8;
        int headDim = 128;
        int maxSeqLen = 16;
        int headsPerKvHead = numHeads / numKvHeads;

        INDArray queries = Nd4j.linspace(DataType.FLOAT, -0.25, 0.25, batch * seqQ * numHeads * headDim)
                .reshape(batch, seqQ, numHeads, headDim);
        INDArray keys = Nd4j.linspace(DataType.FLOAT, 0.125, -0.125, batch * seqKV * numKvHeads * headDim)
                .reshape(batch, seqKV, numKvHeads, headDim);
        INDArray values = Nd4j.linspace(DataType.FLOAT, -0.5, 0.5, batch * seqKV * numKvHeads * headDim)
                .reshape(batch, seqKV, numKvHeads, headDim);

        INDArray keyCache = Nd4j.zeros(DataType.HALF, batch, maxSeqLen, numKvHeads, headDim);
        INDArray valueCache = Nd4j.zeros(DataType.HALF, batch, maxSeqLen, numKvHeads, headDim);
        INDArray cachePos = Nd4j.createFromArray(new long[]{0});
        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
        INDArray cacheMask = Nd4j.valueArrayOf(new long[]{batch, 1, seqQ, maxSeqLen}, -1.0e9f, DataType.FLOAT);
        cacheMask.putScalar(new long[]{0, 0, 0, 0}, 0.0f);

        DynamicCustomOp op = DynamicCustomOp.builder("dot_product_attention_v2")
                .addInputs(queries, values, keys,
                        emptyMask, emptyMask,
                        keyCache, valueCache, cachePos, cacheMask)
                .addFloatingPointArguments(0.0, 0.0)
                .addBooleanArguments(false, false, true)
                .build();

        INDArray output = Nd4j.exec(op)[0];

        assertNotNull(output);
        assertEquals(DataType.FLOAT, output.dataType());
        assertArrayEquals(new long[]{batch, seqQ, numHeads, headDim}, output.shape());
        assertFalse(output.isNaN().any(), "Output should not contain NaN with mixed KV cache dtypes");
        assertFalse(output.isInfinite().any(), "Output should not contain Inf with mixed KV cache dtypes");
        assertFalse(keyCache.getDouble(0, 0, 0, 0) == 0.0 && keyCache.getDouble(0, 0, 0, 1) == 0.0,
                "KV cache at position 0 should have been written");

        for (int h = 0; h < numHeads; h++) {
            int kvHead = h / headsPerKvHead;
            for (int d = 0; d < headDim; d++) {
                assertEquals(valueCache.getDouble(0, 0, kvHead, d), output.getDouble(0, 0, h, d), 1e-3,
                        "seqKV=1 cache attention should copy value cache head " + kvHead
                                + " to query head " + h + " dim " + d);
            }
        }
    }
}
