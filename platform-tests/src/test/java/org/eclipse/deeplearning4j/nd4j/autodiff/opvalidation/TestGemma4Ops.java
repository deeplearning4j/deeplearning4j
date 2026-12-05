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
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DualRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PerLayerEmbedding;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SharedKvAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.HashMap;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for Gemma 4 custom ops (per_layer_embedding, shared_kv_attention, dual_rope).
 *
 * Op tests run with both INDArray direct execution and SameDiff graph execution on small
 * synthetic tensors; no model is downloaded or imported. Full-model GGUF download/import
 * lives in org.eclipse.deeplearning4j.ggml.TestGemma4GgufImport.
 *
 * Run examples:
 *   cd platform-tests && mvn test -Dbackend.artifactId=nd4j-native -Dtest=TestGemma4Ops 2>&1 | tee /tmp/gemma4-ops.log
 *   cd platform-tests && mvn test -Dbackend.artifactId=nd4j-native -Dtest='TestGemma4Ops#testDualRoPE*' 2>&1 | tee /tmp/dual-rope.log
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TestGemma4Ops extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    @AfterEach
    public void cleanup() {
        Nd4j.getMemoryManager().purgeCaches();
        System.gc();
    }

    // ==================== per_layer_embedding ====================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("per_layer_embedding: INDArray execution")
    public void testPerLayerEmbeddingINDArray(Nd4jBackend backend) {
        int batch = 2, seqLen = 4, hiddenDim = 8, vocabSize = 16;

        INDArray hiddenStates = Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenDim);
        INDArray pleWeight = Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim);
        INDArray tokenIds = Nd4j.createFromArray(new int[][]{{0, 3, 7, 1}, {2, 5, 11, 4}})
                .castTo(DataType.INT);

        double scale = 0.5;

        // Execute op
        PerLayerEmbedding op = new PerLayerEmbedding(hiddenStates, pleWeight, tokenIds, scale);
        INDArray[] results = Nd4j.exec(op);

        assertNotNull(results);
        assertEquals(1, results.length);
        INDArray output = results[0];

        // Verify shape: same as hiddenStates
        assertArrayEquals(new long[]{batch, seqLen, hiddenDim}, output.shape(),
                "Output shape must match hiddenStates shape");

        // Verify correctness: output = hiddenStates + scale * pleWeight[tokenIds]
        for (int b = 0; b < batch; b++) {
            for (int s = 0; s < seqLen; s++) {
                int tokenId = tokenIds.getInt(b, s);
                for (int d = 0; d < hiddenDim; d++) {
                    float expected = hiddenStates.getFloat(b, s, d) +
                            (float)(scale * pleWeight.getFloat(tokenId, d));
                    float actual = output.getFloat(b, s, d);
                    assertEquals(expected, actual, 1e-4f,
                            String.format("Mismatch at [%d,%d,%d]", b, s, d));
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("per_layer_embedding: SameDiff execution")
    public void testPerLayerEmbeddingSameDiff(Nd4jBackend backend) {
        int batch = 2, seqLen = 4, hiddenDim = 8, vocabSize = 16;

        SameDiff sd = SameDiff.create();
        SDVariable hidden = sd.placeHolder("hidden", DataType.FLOAT, batch, seqLen, hiddenDim);
        SDVariable weight = sd.var("ple_weight", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim));
        SDVariable ids = sd.placeHolder("token_ids", DataType.INT, batch, seqLen);

        SDVariable result = sd.nn.perLayerEmbedding(hidden, weight, ids, 1.0);
        sd.setOutputs(result.name());

        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("hidden", Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenDim));
        inputs.put("token_ids", Nd4j.createFromArray(new int[][]{{0, 3, 7, 1}, {2, 5, 11, 4}})
                .castTo(DataType.INT));

        Map<String, INDArray> out = sd.output(inputs, result.name());
        INDArray output = out.get(result.name());

        assertNotNull(output);
        assertArrayEquals(new long[]{batch, seqLen, hiddenDim}, output.shape());

        sd.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("per_layer_embedding: scale=1.0 (default)")
    public void testPerLayerEmbeddingDefaultScale(Nd4jBackend backend) {
        int batch = 1, seqLen = 2, hiddenDim = 4, vocabSize = 8;

        INDArray hiddenStates = Nd4j.zeros(DataType.FLOAT, batch, seqLen, hiddenDim);
        INDArray pleWeight = Nd4j.ones(DataType.FLOAT, vocabSize, hiddenDim);
        INDArray tokenIds = Nd4j.createFromArray(new int[][]{{0, 3}}).castTo(DataType.INT);

        PerLayerEmbedding op = new PerLayerEmbedding(hiddenStates, pleWeight, tokenIds);
        INDArray[] results = Nd4j.exec(op);

        INDArray output = results[0];
        // hiddenStates = 0, pleWeight = 1, scale = 1 → output should be all 1s
        INDArray expected = Nd4j.ones(DataType.FLOAT, batch, seqLen, hiddenDim);
        assertEquals(expected, output, "With zero hidden and ones weight, output should be all 1s");
    }

    // ==================== shared_kv_attention ====================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("shared_kv_attention: INDArray execution basic shape")
    public void testSharedKvAttentionINDArray(Nd4jBackend backend) {
        int batch = 1, numHeads = 4, numKvHeads = 2, seqLen = 8, headDim = 16;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, headDim);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);

        double scale = 1.0 / Math.sqrt(headDim);

        SharedKvAttention op = new SharedKvAttention(query, key, value,
                numHeads, numKvHeads, 1, 0, scale);
        INDArray[] results = Nd4j.exec(op);

        assertNotNull(results);
        assertEquals(1, results.length);
        INDArray output = results[0];

        // Output shape must match query shape
        assertArrayEquals(query.shape(), output.shape(),
                "Output shape must match query shape [batch, numHeads, seqLen, headDim]");

        // Output should not be all zeros
        assertNotEquals(0.0, output.sumNumber().doubleValue(), 1e-10,
                "Output should not be all zeros");

        // Check for NaN/Inf
        assertFalse(Double.isNaN(output.sumNumber().doubleValue()), "Output contains NaN");
        assertFalse(Double.isInfinite(output.sumNumber().doubleValue()), "Output contains Inf");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("shared_kv_attention: with mask")
    public void testSharedKvAttentionWithMask(Nd4jBackend backend) {
        int batch = 1, numHeads = 2, numKvHeads = 2, seqLen = 4, headDim = 8;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, headDim);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);

        // Causal mask: upper triangle = -inf, lower triangle = 0
        INDArray mask = Nd4j.zeros(DataType.FLOAT, batch, 1, seqLen, seqLen);
        for (int i = 0; i < seqLen; i++) {
            for (int j = i + 1; j < seqLen; j++) {
                mask.putScalar(new int[]{0, 0, i, j}, -3.4028235e+38f);
            }
        }

        double scale = 1.0 / Math.sqrt(headDim);

        SharedKvAttention op = new SharedKvAttention(query, key, value, mask,
                numHeads, numKvHeads, 0, 0, scale);
        INDArray[] results = Nd4j.exec(op);

        assertNotNull(results);
        INDArray output = results[0];
        assertArrayEquals(query.shape(), output.shape());
        assertFalse(Double.isNaN(output.sumNumber().doubleValue()), "Output with mask contains NaN");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("shared_kv_attention: SameDiff execution")
    public void testSharedKvAttentionSameDiff(Nd4jBackend backend) {
        int batch = 1, numHeads = 4, numKvHeads = 2, seqLen = 6, headDim = 16;

        SameDiff sd = SameDiff.create();
        SDVariable q = sd.placeHolder("q", DataType.FLOAT, batch, numHeads, seqLen, headDim);
        SDVariable k = sd.placeHolder("k", DataType.FLOAT, batch, numKvHeads, seqLen, headDim);
        SDVariable v = sd.placeHolder("v", DataType.FLOAT, batch, numKvHeads, seqLen, headDim);

        double scale = 1.0 / Math.sqrt(headDim);
        SDVariable result = sd.nn.sharedKvAttention(q, k, v, numHeads, numKvHeads);
        sd.setOutputs(result.name());

        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("q", Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, headDim));
        inputs.put("k", Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim));
        inputs.put("v", Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim));

        Map<String, INDArray> out = sd.output(inputs, result.name());
        INDArray output = out.get(result.name());

        assertNotNull(output);
        assertArrayEquals(new long[]{batch, numHeads, seqLen, headDim}, output.shape());

        sd.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("shared_kv_attention: GQA head repeat correctness")
    public void testSharedKvAttentionGQARepeat(Nd4jBackend backend) {
        // With numHeads=4, numKvHeads=1, all query heads should attend to the same K/V
        int batch = 1, numHeads = 4, numKvHeads = 1, seqLen = 2, headDim = 4;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, numHeads, seqLen, headDim);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);

        double scale = 1.0 / Math.sqrt(headDim);

        SharedKvAttention op = new SharedKvAttention(query, key, value,
                numHeads, numKvHeads, 0, 0, scale);
        INDArray[] results = Nd4j.exec(op);
        INDArray output = results[0];

        assertArrayEquals(new long[]{batch, numHeads, seqLen, headDim}, output.shape());
        assertFalse(Double.isNaN(output.sumNumber().doubleValue()), "GQA output contains NaN");
    }

    // ==================== dual_rope ====================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("dual_rope: local attention (type=0)")
    public void testDualRoPELocal(Nd4jBackend backend) {
        int batch = 1, seqLen = 4, numHeads = 2, headDim = 8;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);

        DualRoPE op = new DualRoPE(input,
                DualRoPE.ATTENTION_TYPE_LOCAL, 0,
                10000.0, 1000000.0, 1.0, 1.0);
        INDArray[] results = Nd4j.exec(op);

        assertNotNull(results);
        assertEquals(1, results.length);
        INDArray output = results[0];

        // Shape must be preserved
        assertArrayEquals(input.shape(), output.shape(),
                "RoPE output shape must match input");

        // RoPE should modify the values (not identity)
        assertNotEquals(input, output,
                "RoPE output should differ from input");

        // No NaN/Inf
        assertFalse(Double.isNaN(output.sumNumber().doubleValue()), "RoPE output contains NaN");
        assertFalse(Double.isInfinite(output.sumNumber().doubleValue()), "RoPE output contains Inf");

        // RoPE preserves L2 norm of each head vector (rotation)
        for (int b = 0; b < batch; b++) {
            for (int s = 0; s < seqLen; s++) {
                for (int h = 0; h < numHeads; h++) {
                    double inputNorm = 0, outputNorm = 0;
                    for (int d = 0; d < headDim; d++) {
                        float iv = input.getFloat(b, s, h, d);
                        float ov = output.getFloat(b, s, h, d);
                        inputNorm += iv * iv;
                        outputNorm += ov * ov;
                    }
                    assertEquals(Math.sqrt(inputNorm), Math.sqrt(outputNorm), 1e-3,
                            String.format("RoPE should preserve norm at [%d,%d,%d]", b, s, h));
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("dual_rope: global attention (type=1)")
    public void testDualRoPEGlobal(Nd4jBackend backend) {
        int batch = 1, seqLen = 4, numHeads = 2, headDim = 8;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim);

        DualRoPE localOp = new DualRoPE(input.dup(),
                DualRoPE.ATTENTION_TYPE_LOCAL, 0,
                10000.0, 1000000.0, 1.0, 1.0);
        INDArray[] localResults = Nd4j.exec(localOp);

        DualRoPE globalOp = new DualRoPE(input.dup(),
                DualRoPE.ATTENTION_TYPE_GLOBAL, 0,
                10000.0, 1000000.0, 1.0, 1.0);
        INDArray[] globalResults = Nd4j.exec(globalOp);

        INDArray localOut = localResults[0];
        INDArray globalOut = globalResults[0];

        // Both should have same shape
        assertArrayEquals(localOut.shape(), globalOut.shape());

        // Local and global should differ (different freq_base)
        assertNotEquals(localOut, globalOut,
                "Local and global RoPE should produce different results due to different freq_base");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("dual_rope: SameDiff execution")
    public void testDualRoPESameDiff(Nd4jBackend backend) {
        int batch = 1, seqLen = 4, numHeads = 2, headDim = 8;

        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, batch, seqLen, numHeads, headDim);

        SDVariable result = sd.nn.dualRoPE(input, DualRoPE.ATTENTION_TYPE_LOCAL);
        sd.setOutputs(result.name());

        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("input", Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim));

        Map<String, INDArray> out = sd.output(inputs, result.name());
        INDArray output = out.get(result.name());

        assertNotNull(output);
        assertArrayEquals(new long[]{batch, seqLen, numHeads, headDim}, output.shape());

        sd.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("dual_rope: position 0 identity for zero input")
    public void testDualRoPEZeroInput(Nd4jBackend backend) {
        int batch = 1, seqLen = 1, numHeads = 1, headDim = 4;

        INDArray input = Nd4j.zeros(DataType.FLOAT, batch, seqLen, numHeads, headDim);

        DualRoPE op = new DualRoPE(input,
                DualRoPE.ATTENTION_TYPE_LOCAL, 0,
                10000.0, 1000000.0, 1.0, 1.0);
        INDArray[] results = Nd4j.exec(op);

        INDArray output = results[0];
        // RoPE on zero input should produce zero output (rotation of zero vector is zero)
        INDArray expected = Nd4j.zeros(DataType.FLOAT, batch, seqLen, numHeads, headDim);
        assertEquals(expected, output, "RoPE of zero vector should be zero");
    }

    private static Stream<Arguments> dualRoPEPositionDtypeCases() {
        DataType[] dataTypes = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        DataType[] positionTypes = {DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
                DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64,
                DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        List<Arguments> rows = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS) {
            for (DataType dataType : dataTypes) {
                for (DataType positionType : positionTypes) {
                    rows.add(Arguments.of(backend, dataType, positionType));
                }
            }
        }
        return rows.stream();
    }

    /**
     * The rotation in double for one base position: theta_i = base^(-2i/headDim) * scale,
     * angle = (basePosition + s) * theta_i, pairs (2i, 2i + 1) rotated.
     */
    private static INDArray dualRoPEReference(INDArray input, long basePosition, double base, double scale) {
        long[] shape = input.shape();
        int seqLen = (int) shape[1], numHeads = (int) shape[2], headDim = (int) shape[3];
        double[] x = input.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] z = new double[x.length];
        for (int b = 0; b < shape[0]; b++) {
            for (int s = 0; s < seqLen; s++) {
                for (int h = 0; h < numHeads; h++) {
                    int row = ((b * seqLen + s) * numHeads + h) * headDim;
                    for (int i = 0; i < headDim / 2; i++) {
                        double theta = Math.pow(base, -2.0 * i / headDim) * scale;
                        double angle = (double) (basePosition + s) * theta;
                        double c = Math.cos(angle), sn = Math.sin(angle);
                        double x0 = x[row + 2 * i], x1 = x[row + 2 * i + 1];
                        z[row + 2 * i] = x0 * c - x1 * sn;
                        z[row + 2 * i + 1] = x0 * sn + x1 * c;
                    }
                }
            }
        }
        return Nd4j.createFromArray(z).reshape(shape);
    }

    private static double unitRoundoff(DataType dataType) {
        switch (dataType) {
            case HALF: return Math.ulp(1.0f) * (1 << 13);      // 2^-10
            case BFLOAT16: return Math.ulp(1.0f) * (1 << 16);  // 2^-7
            case FLOAT: return Math.ulp(1.0f);
            case DOUBLE: return Math.ulp(1.0);
            default: throw new IllegalArgumentException("not a floating data type: " + dataType);
        }
    }

    private static void assertCloseToReference(INDArray expected, INDArray actual, DataType dataType, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(dataType, actual.dataType(), what + ": output dtype follows the data");
        double[] e = expected.dup('c').data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        // Narrow data rounds once at the store; FLOAT/DOUBLE also carry the compute
        // type's pow/cos/sin rounding.
        double factor = dataType == DataType.HALF || dataType == DataType.BFLOAT16 ? 2.0 : 64.0;
        for (int k = 0; k < e.length; k++) {
            double tolerance = factor * unitRoundoff(dataType) * Math.max(1.0, Math.abs(e[k]));
            assertEquals(e[k], a[k], tolerance, what + ": element " + k);
        }
    }

    @ParameterizedTest(name = "{1} data, {2} position")
    @MethodSource("dualRoPEPositionDtypeCases")
    @DisplayName("dual_rope: every floating data type with every integer and floating position type")
    public void testDualRoPEPositionDtypes(Nd4jBackend backend, DataType dataType, DataType positionType) {
        int batch = 1, seqLen = 3, numHeads = 2, headDim = 8;
        double localBase = 10000.0, globalBase = 500000.0, localScale = 1.0, globalScale = 0.5;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seqLen, numHeads, headDim).castTo(dataType);
        // A floating position truncates to the integer before the angle (5.75 -> 5);
        // 5.75 is exact in HALF and BFLOAT16.
        INDArray position = positionType.isFPType()
                ? Nd4j.scalar(DataType.DOUBLE, 5.75).castTo(positionType)
                : Nd4j.scalar(DataType.INT64, 5L).castTo(positionType);
        INDArray expected = dualRoPEReference(input, 5L, globalBase, globalScale);

        INDArray eager = Nd4j.exec(new DualRoPE(input, position, DualRoPE.ATTENTION_TYPE_GLOBAL, 0,
                localBase, globalBase, localScale, globalScale))[0];
        assertCloseToReference(expected, eager, dataType, "eager " + dataType + "/" + positionType);

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("input", dataType, batch, seqLen, numHeads, headDim);
        SDVariable pos = sd.placeHolder("position", positionType);
        SDVariable rotated = sd.nn.dualRoPE(in, pos, DualRoPE.ATTENTION_TYPE_GLOBAL,
                localBase, globalBase, localScale, globalScale);
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("input", input);
        placeholders.put("position", position);
        INDArray graph = sd.output(placeholders, rotated.name()).get(rotated.name());
        assertCloseToReference(expected, graph, dataType, "SameDiff " + dataType + "/" + positionType);
        sd.close();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("dual_rope: a 64-bit iArg offset reaches the angle untruncated")
    public void testDualRoPESixtyFourBitOffset(Nd4jBackend backend) {
        // Past 2^31: an int-narrowed offset would wrap to -1294967296 and rotate by a different angle.
        long offset = 3_000_000_000L;
        INDArray input = Nd4j.randn(DataType.DOUBLE, 1, 2, 2, 4);

        INDArray fromIArg = Nd4j.exec(new DualRoPE(input, DualRoPE.ATTENTION_TYPE_LOCAL, offset,
                10000.0, 1000000.0, 1.0, 1.0))[0];
        INDArray fromTensor = Nd4j.exec(new DualRoPE(input, Nd4j.scalar(DataType.INT64, offset),
                DualRoPE.ATTENTION_TYPE_LOCAL, 0, 10000.0, 1000000.0, 1.0, 1.0))[0];
        assertEquals(fromTensor, fromIArg, "the iArg offset and an INT64 position tensor read the same position");

        // Angles near 3e9 carry the double rounding of the angle itself, ~ulp(3e9) = 4.8e-7.
        double[] e = dualRoPEReference(input, offset, 10000.0, 1.0).dup('c').data().asDouble();
        double[] a = fromIArg.dup('c').data().asDouble();
        for (int k = 0; k < e.length; k++) {
            assertEquals(e[k], a[k], 1e-5, "element " + k);
        }
    }

    // ==================== Combined op pipeline ====================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Gemma4 pipeline: PLE → DualRoPE → SharedKvAttn")
    public void testGemma4OpsPipeline(Nd4jBackend backend) {
        int batch = 1, seqLen = 4, hiddenDim = 32, vocabSize = 16;
        int numHeads = 4, numKvHeads = 2, headDim = hiddenDim / numHeads;

        // Step 1: Per-layer embedding
        INDArray hiddenStates = Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenDim);
        INDArray pleWeight = Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.01);
        INDArray tokenIds = Nd4j.createFromArray(new int[][]{{1, 5, 3, 9}}).castTo(DataType.INT);

        PerLayerEmbedding pleOp = new PerLayerEmbedding(hiddenStates, pleWeight, tokenIds, 1.0);
        INDArray pleOutput = Nd4j.exec(pleOp)[0];
        assertArrayEquals(new long[]{batch, seqLen, hiddenDim}, pleOutput.shape());

        // Step 2: Reshape for attention: [B, S, D] → [B, S, H, headDim] → [B, H, S, headDim]
        INDArray reshaped = pleOutput.reshape(batch, seqLen, numHeads, headDim);
        INDArray qInput = reshaped.permute(0, 2, 1, 3);  // [B, H, S, headDim]

        // Step 3: DualRoPE on query
        // RoPE expects [B, S, H, D] so permute back
        DualRoPE ropeOp = new DualRoPE(reshaped,
                DualRoPE.ATTENTION_TYPE_LOCAL, 0,
                10000.0, 1000000.0, 1.0, 1.0);
        INDArray ropeOutput = Nd4j.exec(ropeOp)[0];
        assertArrayEquals(reshaped.shape(), ropeOutput.shape());

        // Permute for attention: [B, S, H, D] → [B, H, S, D]
        INDArray query = ropeOutput.permute(0, 2, 1, 3).dup();

        // Step 4: Shared KV attention (use random K/V as "donor" layer)
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, numKvHeads, seqLen, headDim);

        double scale = 1.0 / Math.sqrt(headDim);
        SharedKvAttention attnOp = new SharedKvAttention(query, key, value,
                numHeads, numKvHeads, 1, 0, scale);
        INDArray attnOutput = Nd4j.exec(attnOp)[0];

        assertArrayEquals(new long[]{batch, numHeads, seqLen, headDim}, attnOutput.shape());
        assertFalse(Double.isNaN(attnOutput.sumNumber().doubleValue()), "Pipeline output has NaN");
        assertFalse(Double.isInfinite(attnOutput.sumNumber().doubleValue()), "Pipeline output has Inf");

        log.info("Gemma4 pipeline test passed: PLE→DualRoPE→SharedKvAttn");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("Gemma3n per-layer head counts: dualRoPE + KV reshape under DSP decode shapes")
    public void testPerLayerHeadsDSPReshape(Nd4jBackend backend) {
        // Reproduces DSP slot 577/582: layers where q/k projections have HALF the
        // width of the global config (Gemma 3n per-layer head variation). The graph
        // must reshape q/k by their ACTUAL per-layer widths, not global config.
        int headDim = 8;
        int kvHeads = 2;

        // Two layers: layer 0 = wide (4 q heads), layer 1 = narrow (2 q heads)
        int[][] layerHeads = {{4, 2}, {2, 2}};
        int hidden = 32;

        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        // Position as FLOAT: int positions are exact in float32 up to 2^24 (>> any context
        // window). The INT64 form hits a dual_rope registration quirk (per-input
        // DECLARE_TYPES entry not honored on all registration paths) — tracked separately.
        SDVariable positionOffset = sd.placeHolder("position_offset", DataType.INT64);
        SDVariable cachePosition = sd.placeHolder("cache_position", DataType.INT64);
        SDVariable causalMask = sd.placeHolder("_causal_mask", DataType.FLOAT, -1, -1, -1, -1);

        Map<String, SDVariable> keyCaches = new HashMap<>();
        Map<String, SDVariable> valueCaches = new HashMap<>();
        List<String> outputNames = new ArrayList<>();

        for (int layer = 0; layer < 2; layer++) {
            int qHeads = layerHeads[layer][0];
            int layerKvHeads = layerHeads[layer][1];
            SDVariable keyCache = sd.placeHolder("past_key_values." + layer + ".key",
                    DataType.FLOAT, -1, -1, layerKvHeads, headDim);
            SDVariable valueCache = sd.placeHolder("past_key_values." + layer + ".value",
                    DataType.FLOAT, -1, -1, layerKvHeads, headDim);
            keyCaches.put("past_key_values." + layer + ".key", keyCache);
            valueCaches.put("past_key_values." + layer + ".value", valueCache);

            // Hidden input: [batch, seq, hidden]
            SDVariable hiddenIn = sd.placeHolder("hidden_" + layer, DataType.FLOAT, -1, -1, hidden);

            // Q projection: [batch, seq, qHeads*headDim] -> reshape to heads
            SDVariable wq = sd.var("wq_" + layer, Nd4j.randn(Nd4j.defaultFloatingPointType(), hidden, qHeads * headDim).muli(0.05));
            SDVariable q = sd.mmul("q_" + layer, hiddenIn, wq);
            SDVariable qShape = sd.stack("q_shape_" + layer, 0,
                    sd.sizeAt(hiddenIn, 0), sd.sizeAt(hiddenIn, 1),
                    sd.constant(Nd4j.scalar((long) qHeads)),
                    sd.constant(Nd4j.scalar((long) headDim)));
            q = sd.reshape("q_heads_" + layer, q, qShape);
            q = sd.nn().dualRoPE("q_rope_" + layer, q, positionOffset, 0, 10000.0, 10000.0, 1.0, 1.0);

            // K projection: [batch, seq, kvHeads*headDim]
            SDVariable wk = sd.var("wk_" + layer, Nd4j.randn(Nd4j.defaultFloatingPointType(), hidden, layerKvHeads * headDim).muli(0.05));
            SDVariable k = sd.mmul("k_" + layer, hiddenIn, wk);
            SDVariable kvShape = sd.stack("kv_shape_" + layer, 0,
                    sd.sizeAt(hiddenIn, 0), sd.sizeAt(hiddenIn, 1),
                    sd.constant(Nd4j.scalar((long) layerKvHeads)),
                    sd.constant(Nd4j.scalar((long) headDim)));
            k = sd.reshape("k_heads_" + layer, k, kvShape);
            k = sd.nn().dualRoPE("k_rope_" + layer, k, positionOffset, 0, 10000.0, 10000.0, 1.0, 1.0);

            SDVariable wv = sd.var("wv_" + layer, Nd4j.randn(Nd4j.defaultFloatingPointType(), hidden, layerKvHeads * headDim).muli(0.05));
            SDVariable v = sd.mmul("v_" + layer, hiddenIn, wv);
            v = sd.reshape("v_heads_" + layer, v, kvShape);

            SDVariable attnOut = sd.nn.dotProductAttentionV2(
                    "attn_out_" + layer, q, v, k, null, null,
                    keyCache, valueCache, cachePosition, causalMask,
                    0.0, 0.0, false, false);

            SDVariable outFlat = sd.reshape("attn_flat_" + layer, attnOut,
                    sd.stack("attn_flat_shape_" + layer, 0,
                            sd.sizeAt(hiddenIn, 0), sd.sizeAt(hiddenIn, 1),
                            sd.constant(Nd4j.scalar((long) (qHeads * headDim)))));
            outputNames.add("k_rope_" + layer);
            outputNames.add("v_heads_" + layer);
        }
        // Final output so the graph has a scalar-free terminal
        outputNames.add("hidden_1");
        sd.setOutputs(outputNames);

        // Prefill shapes: batch=1, seq=5; decode shapes: batch=1, seq=1
        for (int seq : new int[]{5, 1}) {
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("input_ids", Nd4j.ones(DataType.INT64, 1, seq));
            placeholders.put("position_offset", Nd4j.scalar(DataType.INT64, seq == 5 ? 0L : 5L));
            placeholders.put("cache_position", Nd4j.scalar(DataType.INT64, seq == 5 ? 0L : 5L));
            placeholders.put("hidden_0", Nd4j.randn(DataType.FLOAT, 1, seq, hidden));
            placeholders.put("hidden_1", Nd4j.randn(DataType.FLOAT, 1, seq, hidden));
            placeholders.put("_causal_mask", Nd4j.zeros(DataType.FLOAT, 1, 1, seq, 32));

            for (int layer = 0; layer < 2; layer++) {
                int layerKvHeads = layerHeads[layer][1];
                String kn = "past_key_values." + layer + ".key";
                String vn = "past_key_values." + layer + ".value";
                placeholders.put(kn, Nd4j.zeros(DataType.FLOAT, 1, 32, layerKvHeads, headDim));
                placeholders.put(vn, Nd4j.zeros(DataType.FLOAT, 1, 32, layerKvHeads, headDim));
            }

            Map<String, INDArray> outMap = sd.output(placeholders, outputNames);
            INDArray[] out = outputNames.stream().map(outMap::get).toArray(INDArray[]::new);
            assertNotNull(out);
            for (INDArray o : out) {
                assertNotNull(o);
                assertFalse(o.isNaN().any());
            }
        }
    }


}
