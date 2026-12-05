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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.AwqMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ColumnParallelLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DecoderMaskedMha;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fp8Matmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedNormQuantize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeGate;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RowParallelLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SelectiveScan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SmoothQuant;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for TRT-LLM feature parity ops using the SameDiff API.
 *
 * Each test builds a SameDiff graph with the op, executes it, and verifies
 * the output shapes and, where the op has a closed form for its inputs, the
 * output values.
 *
 * These ops correspond to TensorRT-LLM kernel fusions and quantized inference
 * patterns: FP8 matmul, SmoothQuant, AWQ, GPU sampling, decoder MHA,
 * SwiGLU, fused norm+quantize, MoE gating, selective scan (Mamba),
 * multi-LoRA, and tensor-parallel linear layers.
 */
public class TRTLLMFeatureParityOpsTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private boolean isCudaBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    @Test
    public void testFp8Matmul() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // FP8 matmul over E4M3 operands with per-tensor scales
        // C = (A_fp8 @ B_fp8) * scaleA * scaleB
        SameDiff sd = SameDiff.create();

        int M = 4, K = 8, N = 6;
        float scaleAValue = 0.1f, scaleBValue = 0.2f;
        SDVariable a = sd.var("a", Nd4j.ones(DataType.FLOAT, M, K).castTo(DataType.FLOAT8));
        SDVariable b = sd.var("b", Nd4j.ones(DataType.FLOAT, K, N).castTo(DataType.FLOAT8));
        SDVariable scaleA = sd.var("scaleA", Nd4j.scalar(DataType.FLOAT, scaleAValue));
        SDVariable scaleB = sd.var("scaleB", Nd4j.scalar(DataType.FLOAT, scaleBValue));

        SDVariable output = new Fp8Matmul(sd, a, b, scaleA, scaleB).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "FP8 matmul output should not be null");
        assertArrayEquals(new long[]{M, N}, result.shape(),
                "FP8 matmul output shape should be [M, N]");
        assertEquals(DataType.FLOAT, result.dataType(), "FP8 matmul output should take the type of scaleA");
        // Each element sums K products of ones, then scales by both scales.
        INDArray expected = Nd4j.valueArrayOf(new long[]{M, N}, K * scaleAValue * scaleBValue, DataType.FLOAT);
        assertTrue(expected.equalsWithEps(result, 1e-5),
                "FP8 matmul should equal K * scaleA * scaleB everywhere, got " + result);
    }

    @Test
    public void testSmoothQuant() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // SmoothQuant W8A8: Y = deq(quant(X * diag(s)^-1) @ quant(diag(s) * W))
        SameDiff sd = SameDiff.create();

        int batch = 2, inFeatures = 16, outFeatures = 8;
        SDVariable x = sd.var("x", Nd4j.rand(DataType.FLOAT, batch, inFeatures));
        SDVariable wQuantized = sd.var("wQuantized", Nd4j.ones(DataType.INT8, outFeatures, inFeatures));
        SDVariable smoothScale = sd.var("smoothScale", Nd4j.ones(DataType.FLOAT, inFeatures));
        SDVariable actScale = sd.var("actScale", Nd4j.scalar(DataType.FLOAT, 1.0f));
        SDVariable weightScale = sd.var("weightScale", Nd4j.ones(DataType.FLOAT, outFeatures));

        SDVariable output = new SmoothQuant(
                sd, x, wQuantized, smoothScale, actScale, weightScale).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "SmoothQuant output should not be null");
        assertArrayEquals(new long[]{batch, outFeatures}, result.shape(),
                "SmoothQuant output shape should be [batch, outFeatures]");
        // With unit scales each activation rounds (ties to even) to its INT8 code, and the
        // weight codes of one sum every code of the row into each output channel.
        INDArray xValues = x.getArr();
        for (int m = 0; m < batch; m++) {
            double rowSum = 0;
            for (int k = 0; k < inFeatures; k++) {
                rowSum += Math.rint(xValues.getDouble(m, k));
            }
            for (int n = 0; n < outFeatures; n++) {
                assertEquals(rowSum, result.getDouble(m, n), 1e-5,
                        "SmoothQuant output [" + m + ", " + n + "] should sum the rounded activations");
            }
        }
    }

    @Test
    public void testAwqMatmul() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // AWQ: output = input @ dequant(weightPacked, scales, zeros)
        SameDiff sd = SameDiff.create();

        int M = 2, K = 32, N = 16;
        int groupSize = 16;
        // packed weights: [K/2, N] since 4-bit packing
        SDVariable input = sd.var("input", Nd4j.rand(DataType.FLOAT, M, K));
        SDVariable weightPacked = sd.var("weightPacked", Nd4j.ones(DataType.INT8, K / 2, N));
        SDVariable scales = sd.var("scales", Nd4j.ones(DataType.FLOAT, K / groupSize, N));
        SDVariable zeros = sd.var("zeros", Nd4j.zeros(DataType.FLOAT, K / groupSize, N));

        SDVariable output = new AwqMatmul(sd, input, weightPacked, scales, zeros,
                null, groupSize, 4).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "AWQ matmul output should not be null");
        assertArrayEquals(new long[]{M, N}, result.shape(),
                "AWQ matmul output shape should be [M, N]");
        // Each packed byte 0x01 holds code 1 for the even row (low nibble) and code 0 for the
        // odd row (high nibble); with zero points of 0 and scales of 1, W[k, n] = 1 - k % 2,
        // so every output channel sums the even channels of the input row.
        INDArray inputValues = input.getArr();
        for (int m = 0; m < M; m++) {
            double evenSum = 0;
            for (int k = 0; k < K; k += 2) {
                evenSum += inputValues.getDouble(m, k);
            }
            for (int n = 0; n < N; n++) {
                assertEquals(evenSum, result.getDouble(m, n), 1e-4,
                        "AWQ matmul output [" + m + ", " + n + "] should sum the even input channels");
            }
        }
    }

    @Test
    public void testAwqMatmulZerosOfAnotherFloatType() {
        // The dequantization reads the zero points in the scales' type, so zeros stored at another floating type
        // convert to it instead of being rejected.
        int M = 2, K = 32, N = 16;
        int groupSize = 16;
        Nd4j.getRandom().setSeed(1234L);

        INDArray input = Nd4j.rand(DataType.FLOAT, M, K);
        // Every packed byte 0x01 holds code 1 for the even rows (low nibble) and code 0 for the odd rows.
        INDArray packed = Nd4j.ones(DataType.INT8, K / 2, N);
        INDArray scales = Nd4j.ones(DataType.FLOAT, K / groupSize, N);
        INDArray zerosAsFloat = Nd4j.ones(DataType.FLOAT, K / groupSize, N);          // zero point 1 in every group
        INDArray zerosAsDouble = zerosAsFloat.castTo(DataType.DOUBLE);

        INDArray sameType = Nd4j.exec(new AwqMatmul(input, packed, scales, zerosAsFloat, null, null, groupSize, 4))[0];
        INDArray otherType = Nd4j.exec(new AwqMatmul(input, packed, scales, zerosAsDouble, null, null, groupSize, 4))[0];

        assertArrayEquals(new long[]{M, N}, otherType.shape(), "AWQ matmul output shape");
        assertTrue(sameType.equalsWithEps(otherType, 1e-6),
                "zeros of another floating type must give the result of zeros of the scales' type");
        // W[k, n] = (code - 1) * 1: 0 for the even rows and -1 for the odd ones, so every output channel is minus the
        // sum of the odd input channels.
        for (int m = 0; m < M; m++) {
            double oddSum = 0;
            for (int k = 1; k < K; k += 2) {
                oddSum += input.getDouble(m, k);
            }
            for (int n = 0; n < N; n++) {
                assertEquals(-oddSum, otherType.getDouble(m, n), 1e-4,
                        "AWQ matmul output [" + m + ", " + n + "] should be minus the sum of the odd input channels");
            }
        }
    }

    // ---- awq_matmul on INT32 words in the AutoAWQ GEMM layout ----

    /**
     * AutoAWQ's AWQ_ORDER (awq/utils/packing_utils.py, the order_map of pack_awq): nibble i of a packed word holds the
     * code of output channel AUTO_AWQ_ORDER[i] of the eight the word covers.
     */
    private static final int[] AUTO_AWQ_ORDER = {0, 2, 4, 6, 1, 3, 5, 7};

    /**
     * AutoAWQ's pack_awq(intweight, reorder=True) for 4 bits: [rows, cols] codes in [0, 16) become INT32 words
     * [rows, cols / 8], word (r, c) holding in bits [4 * i, 4 * i + 4) the code of column c * 8 + AUTO_AWQ_ORDER[i].
     * This is written from AutoAWQ's source, independently of the native nibble formula under test.
     */
    private static INDArray packAutoAwq(int[][] codes) {
        int rows = codes.length, cols = codes[0].length;
        int[][] words = new int[rows][cols / 8];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols / 8; c++)
                for (int i = 0; i < 8; i++)
                    words[r][c] |= codes[r][c * 8 + AUTO_AWQ_ORDER[i]] << (i * 4);
        return Nd4j.createFromArray(words);
    }

    private static double[][] toDoubles(int[][] values) {
        double[][] result = new double[values.length][values[0].length];
        for (int r = 0; r < values.length; r++)
            for (int c = 0; c < values[0].length; c++)
                result[r][c] = values[r][c];
        return result;
    }

    /**
     * input @ W in double for W[k, n] = (codes[k][n] - zero) * scales[k / groupSize][n], the zero point
     * zeroCodes[k / groupSize][n], or 8 (the middle of the 4-bit range) when zeroCodes is null.
     */
    private static INDArray awqReference(INDArray input, int[][] codes, double[][] scales, int[][] zeroCodes,
                                         int groupSize) {
        int rows = (int) input.size(0), depth = codes.length, columns = codes[0].length;
        double[][] out = new double[rows][columns];
        for (int m = 0; m < rows; m++)
            for (int n = 0; n < columns; n++) {
                double sum = 0.0;
                for (int k = 0; k < depth; k++) {
                    int zero = zeroCodes == null ? 8 : zeroCodes[k / groupSize][n];
                    sum += input.getDouble(m, k) * (codes[k][n] - zero) * scales[k / groupSize][n];
                }
                out[m][n] = sum;
            }
        return Nd4j.createFromArray(out);
    }

    private static double maxAbsDiff(INDArray expected, INDArray actual) {
        return expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE)).amaxNumber().doubleValue();
    }

    @Test
    public void testAwqMatmulAutoAwqWordFixture() {
        // Two rows of eight output channels. Row 0 holds the codes 0..7 in channel order and row 1 the codes 7..0.
        // AutoAWQ stores channel {0, 2, 4, 6, 1, 3, 5, 7}[i] in nibble i, so row 0 is the word 0x75316420 (nibbles 7..0
        // are 7 5 3 1 6 4 2 0) and row 1 the word 0x02461357 (nibbles 7..0 are 0 2 4 6 1 3 5 7). These two constants are
        // worked out by hand from that order, not produced by any packing code.
        int groupSize = 2;
        INDArray words = Nd4j.createFromArray(new int[][]{{0x75316420}, {0x02461357}});
        INDArray scales = Nd4j.ones(DataType.FLOAT, 1, 8);
        // X selects each row of W in turn
        INDArray input = Nd4j.createFromArray(new float[][]{{1f, 0f}, {0f, 1f}});

        // Without zeros the zero point is 8: W[0, n] = n - 8 and W[1, n] = (7 - n) - 8
        INDArray noZeros = Nd4j.exec(new AwqMatmul(input, words, scales, null, null, null, groupSize, 4))[0];
        assertArrayEquals(new long[]{2, 8}, noZeros.shape(), "the output has one channel per output channel of a word");
        for (int n = 0; n < 8; n++) {
            assertEquals(n - 8.0, noZeros.getDouble(0, n), 0.0, "row 0, output channel " + n);
            assertEquals((7.0 - n) - 8.0, noZeros.getDouble(1, n), 0.0, "row 1, output channel " + n);
        }

        // AutoAWQ's qzeros for one group whose zero point of channel n is n: the same word as row 0 of the weights
        INDArray zeroWords = Nd4j.createFromArray(new int[][]{{0x75316420}});
        INDArray withZeroWords = Nd4j.exec(new AwqMatmul(input, words, scales, zeroWords, null, null, groupSize, 4))[0];
        for (int n = 0; n < 8; n++) {
            assertEquals(0.0, withZeroWords.getDouble(0, n), 0.0, "row 0 minus its own codes, channel " + n);
            assertEquals((7.0 - n) - n, withZeroWords.getDouble(1, n), 0.0, "row 1, channel " + n);
        }
    }

    @Test
    public void testAwqMatmulOnAutoAwqWordsMatchesTheUnpackedCodes() {
        int rows = 3, depth = 64, columns = 24, groupSize = 16, groups = depth / groupSize;
        Random random = new Random(1234L);
        Nd4j.getRandom().setSeed(1234L);
        int[][] codes = new int[depth][columns];
        for (int k = 0; k < depth; k++)
            for (int n = 0; n < columns; n++)
                codes[k][n] = random.nextInt(16);
        int[][] zeroCodes = new int[groups][columns];
        double[][] scaleValues = new double[groups][columns];
        for (int g = 0; g < groups; g++)
            for (int n = 0; n < columns; n++) {
                zeroCodes[g][n] = random.nextInt(16);
                scaleValues[g][n] = Math.pow(2.0, -2 - random.nextInt(6)); // a power of two: exact in every float type
            }
        INDArray input = Nd4j.rand(DataType.FLOAT, rows, depth);
        INDArray scales = Nd4j.createFromArray(scaleValues).castTo(DataType.FLOAT);
        // AutoAWQ's own tensors: qweight [K, N / 8], qzeros [K / group, N / 8], scales [K / group, N]
        INDArray qweight = packAutoAwq(codes);
        INDArray qzeros = packAutoAwq(zeroCodes);
        INDArray zerosFloat = Nd4j.createFromArray(toDoubles(zeroCodes)).castTo(DataType.FLOAT);
        assertEquals(DataType.INT32, qweight.dataType());
        assertArrayEquals(new long[]{depth, columns / 8}, qweight.shape());

        INDArray expected = awqReference(input, codes, scaleValues, zeroCodes, groupSize);
        INDArray withZeroWords = Nd4j.exec(new AwqMatmul(input, qweight, scales, qzeros, null, null, groupSize, 4))[0];
        INDArray withFloatZeros = Nd4j.exec(new AwqMatmul(input, qweight, scales, zerosFloat, null, null, groupSize, 4))[0];
        assertArrayEquals(new long[]{rows, columns}, withZeroWords.shape(), "output shape");
        assertTrue(maxAbsDiff(expected, withZeroWords) <= 2e-3,
                "INT32 words with qzeros differ from the unpacked codes by " + maxAbsDiff(expected, withZeroWords));
        assertTrue(maxAbsDiff(expected, withFloatZeros) <= 2e-3,
                "INT32 words with floating zeros differ from the unpacked codes by "
                        + maxAbsDiff(expected, withFloatZeros));

        // without zeros the zero point is the middle of the 4-bit code range
        INDArray noZeros = Nd4j.exec(new AwqMatmul(input, qweight, scales, null, null, null, groupSize, 4))[0];
        INDArray expectedNoZeros = awqReference(input, codes, scaleValues, null, groupSize);
        assertTrue(maxAbsDiff(expectedNoZeros, noZeros) <= 2e-3,
                "INT32 words without zeros differ from the unpacked codes by " + maxAbsDiff(expectedNoZeros, noZeros));

        // the same codes in the byte layout (rows of K in pairs, the even row in the low nibble) give the same result
        byte[][] bytes = new byte[depth / 2][columns];
        for (int c = 0; c < depth / 2; c++)
            for (int n = 0; n < columns; n++)
                bytes[c][n] = (byte) (codes[2 * c][n] | (codes[2 * c + 1][n] << 4));
        INDArray fromBytes = Nd4j.exec(new AwqMatmul(input, Nd4j.createFromArray(bytes), scales, zerosFloat, null, null,
                groupSize, 4))[0];
        assertTrue(maxAbsDiff(withFloatZeros, fromBytes) <= 1e-6,
                "the byte layout of the same codes must give the result of the INT32 words");
    }

    @Test
    public void testAwqMatmulOnAutoAwqWordsRejectsWhatTheLayoutCannotHold() {
        int depth = 16, columns = 16, groupSize = 16;
        int[][] codes = new int[depth][columns];
        INDArray input = Nd4j.rand(DataType.FLOAT, 2, depth);
        INDArray words = packAutoAwq(codes);
        INDArray scales = Nd4j.ones(DataType.FLOAT, 1, columns);

        // an AutoAWQ word holds eight 4-bit codes
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new AwqMatmul(input, words, scales, null, null, null, groupSize, 8)),
                "INT32 words need numBits = 4");
        // N comes from the words, eight output channels each: scales of another width do not fit
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new AwqMatmul(input, words, Nd4j.ones(DataType.FLOAT, 1, columns + 1), null, null, null,
                        groupSize, 4)),
                "scales must have eight channels per word");
        // the words have one row per input channel, not one per pair
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new AwqMatmul(Nd4j.rand(DataType.FLOAT, 2, depth + 2), words,
                        Nd4j.ones(DataType.FLOAT, 2, columns), null, null, null, groupSize, 4)),
                "the words must have one row per input channel");
        // AutoAWQ zero words must be [groups, N / 8]
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new AwqMatmul(input, words, scales, Nd4j.createFromArray(new int[][]{{0}}), null, null,
                        groupSize, 4)),
                "zero words must cover every output channel");
        // zero words only go with word-packed weights: byte-packed codes take floating zeros
        INDArray packedBytes = Nd4j.ones(DataType.INT8, depth / 2, columns);
        assertThrows(RuntimeException.class,
                () -> Nd4j.exec(new AwqMatmul(input, packedBytes, scales, packAutoAwq(new int[1][columns]), null, null,
                        groupSize, 4)),
                "INT32 zero words need INT32 packed weights");
    }

    @Test
    public void testGpuTopKSampleGivesAMinusInfinityLogitNoWeight() {
        // A -inf logit has softmax weight exactly 0, so the draw u = 0 (the first token of positive weight in
        // vocabulary order) passes over token 0 and picks token 1; the kept tokens are 1 and 2, with weights 1 and
        // exp(1 - 3), so token 1 has probability 1 / (1 + exp(-2)) under the kept, renormalized distribution.
        INDArray logits = Nd4j.createFromArray(new float[][]{{Float.NEGATIVE_INFINITY, 3.0f, 1.0f}});
        INDArray uniforms = Nd4j.createFromArray(new float[]{0.0f});

        INDArray[] out = Nd4j.exec(new GpuTopKSample(logits, uniforms, 3, 1.0));

        assertEquals(DataType.INT64, out[0].dataType(), "Token IDs should be INT64");
        assertEquals(1L, out[0].getLong(0), "a -inf logit must never be drawn, not even at u = 0");
        assertEquals(1.0 / (1.0 + Math.exp(-2.0)), out[1].getDouble(0), 1e-5,
                "probability of the drawn token under the kept distribution");
    }

    @Test
    public void testGpuTopKSample() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // GPU top-K sampling: logits -> top-K filter -> softmax -> multinomial
        SameDiff sd = SameDiff.create();

        int batch = 1, vocabSize = 100;
        SDVariable logits = sd.var("logits", Nd4j.rand(DataType.FLOAT, batch, vocabSize));

        int k = 10;
        GpuTopKSample op = new GpuTopKSample(sd, logits, k, 1.0, 42);
        SDVariable[] outputs = op.outputVariables();

        Map<String, INDArray> results = sd.outputAll(null);

        // Output 0: sampled token IDs [batch]
        INDArray tokenIds = results.get(outputs[0].name());
        assertNotNull(tokenIds, "Top-K sampled token IDs should not be null");
        assertEquals(1, tokenIds.rank(), "Token IDs should be rank 1");
        assertEquals(batch, tokenIds.shape()[0], "Token IDs batch dimension should match");

        // Output 1: sampled probabilities [batch]
        INDArray probs = results.get(outputs[1].name());
        assertNotNull(probs, "Top-K sampled probabilities should not be null");
        assertEquals(batch, probs.shape()[0], "Probabilities batch dimension should match");

        // The drawn token is one of the k most likely: fewer than k logits rank above it.
        INDArray logitValues = logits.getArr();
        assertEquals(DataType.INT64, tokenIds.dataType(), "Token IDs should be INT64");
        long token = tokenIds.getLong(0);
        assertTrue(token >= 0 && token < vocabSize, "Sampled token " + token + " should be in the vocabulary");
        double sampledLogit = logitValues.getDouble(0, token);
        int ranked = 0;
        for (int v = 0; v < vocabSize; v++) {
            if (logitValues.getDouble(0, v) > sampledLogit) ranked++;
        }
        assertTrue(ranked < k, "Sampled token " + token + " ranks below " + ranked + " tokens, outside the top " + k);
        double probability = probs.getDouble(0);
        assertTrue(probability > 0 && probability <= 1,
                "The probability of the sampled token should be in (0, 1], got " + probability);
    }

    @Test
    public void testGpuTopPSample() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // GPU top-P (nucleus) sampling: logits -> softmax -> sort -> cumsum -> nucleus filter -> sample
        SameDiff sd = SameDiff.create();

        int batch = 1, vocabSize = 100;
        SDVariable logits = sd.var("logits", Nd4j.rand(DataType.FLOAT, batch, vocabSize));

        double p = 0.9;
        GpuTopPSample op = new GpuTopPSample(sd, logits, p, 1.0, 42);
        SDVariable[] outputs = op.outputVariables();

        Map<String, INDArray> results = sd.outputAll(null);

        // Output 0: sampled token IDs [batch]
        INDArray tokenIds = results.get(outputs[0].name());
        assertNotNull(tokenIds, "Top-P sampled token IDs should not be null");
        assertEquals(1, tokenIds.rank(), "Token IDs should be rank 1");
        assertEquals(batch, tokenIds.shape()[0], "Token IDs batch dimension should match");

        // Output 1: sampled probabilities [batch]
        INDArray probs = results.get(outputs[1].name());
        assertNotNull(probs, "Top-P sampled probabilities should not be null");
        assertEquals(batch, probs.shape()[0], "Probabilities batch dimension should match");

        // The drawn token lies in the nucleus: the tokens more likely than it hold less than p of
        // the softmax (temperature 1), up to the float accumulation of the kernel.
        INDArray logitValues = logits.getArr();
        assertEquals(DataType.INT64, tokenIds.dataType(), "Token IDs should be INT64");
        long token = tokenIds.getLong(0);
        assertTrue(token >= 0 && token < vocabSize, "Sampled token " + token + " should be in the vocabulary");
        double maxLogit = logitValues.maxNumber().doubleValue();
        double sampledLogit = logitValues.getDouble(0, token);
        double total = 0, above = 0;
        for (int v = 0; v < vocabSize; v++) {
            double logit = logitValues.getDouble(0, v);
            double weight = Math.exp(logit - maxLogit);
            total += weight;
            if (logit > sampledLogit) above += weight;
        }
        assertTrue(above / total < p + 1e-6,
                "Sampled token " + token + " lies outside the nucleus: " + (above / total) + " of the mass ranks above it");
        double probability = probs.getDouble(0);
        assertTrue(probability > 0 && probability <= 1,
                "The probability of the sampled token should be in (0, 1], got " + probability);
    }

    @Test
    public void testDecoderMaskedMha() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // Decoder masked multi-head attention with KV cache
        // Inputs: hidden [B,1,H], QKV weight [H,3H], out weight [H,H], past KV
        SameDiff sd = SameDiff.create();

        int B = 1, H = 64, numHeads = 4, headDim = H / numHeads; // headDim=16
        int pastSeqLen = 5;

        SDVariable hidden = sd.var("hidden", Nd4j.rand(DataType.FLOAT, B, 1, H));
        SDVariable qkvWeight = sd.var("qkvWeight", Nd4j.rand(DataType.FLOAT, H, 3 * H));
        SDVariable outWeight = sd.var("outWeight", Nd4j.rand(DataType.FLOAT, H, H));
        SDVariable pastKey = sd.var("pastKey", Nd4j.rand(DataType.FLOAT, B, numHeads, pastSeqLen, headDim));
        SDVariable pastValue = sd.var("pastValue", Nd4j.rand(DataType.FLOAT, B, numHeads, pastSeqLen, headDim));

        DecoderMaskedMha op = new DecoderMaskedMha(sd, hidden, qkvWeight, outWeight, pastKey, pastValue,
                numHeads, numHeads, headDim, 0, 10000, -3.4028235e+38f);
        SDVariable[] outputs = op.outputVariables();

        Map<String, INDArray> results = sd.outputAll(null);

        // Output 0: attention output [B, 1, H]
        INDArray attnOutput = results.get(outputs[0].name());
        assertNotNull(attnOutput, "Decoder MHA output should not be null");
        assertArrayEquals(new long[]{B, 1, H}, attnOutput.shape(),
                "Attention output shape should be [B, 1, H]");

        // Output 1: present key [B, heads, seq+1, dim]
        INDArray presentKey = results.get(outputs[1].name());
        assertNotNull(presentKey, "Present key should not be null");
        assertEquals(pastSeqLen + 1, presentKey.shape()[2],
                "Present key seq length should be pastSeqLen + 1");

        // Output 2: present value [B, heads, seq+1, dim]
        INDArray presentValue = results.get(outputs[2].name());
        assertNotNull(presentValue, "Present value should not be null");
        assertEquals(pastSeqLen + 1, presentValue.shape()[2],
                "Present value seq length should be pastSeqLen + 1");

        // The present cache starts with the past cache unchanged.
        INDArrayIndex[] past = {NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, pastSeqLen),
                NDArrayIndex.all()};
        assertEquals(pastKey.getArr(), presentKey.get(past).dup(), "Present key should start with the past key");
        assertEquals(pastValue.getArr(), presentValue.get(past).dup(), "Present value should start with the past value");
    }

    @Test
    public void testFusedGemmSwiglu() {
        // Fused GEMM + SwiGLU: output = (input @ wGate) * silu(input @ wUp)
        SameDiff sd = SameDiff.create();

        int M = 2, K = 32, N = 16;
        SDVariable input = sd.var("input", Nd4j.rand(DataType.FLOAT, M, K));
        SDVariable wGate = sd.var("wGate", Nd4j.rand(DataType.FLOAT, K, N));
        SDVariable wUp = sd.var("wUp", Nd4j.rand(DataType.FLOAT, K, N));

        SDVariable output = new FusedGemmSwiglu(sd, input, wGate, wUp).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "FusedGemmSwiglu output should not be null");
        assertArrayEquals(new long[]{M, N}, result.shape(),
                "FusedGemmSwiglu output shape should be [M, N]");
    }

    @Test
    public void testFusedNormQuantize() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // Fused normalization + quantization: RMSNorm -> INT8 quantize
        SameDiff sd = SameDiff.create();

        int B = 2, H = 64;
        SDVariable input = sd.var("input", Nd4j.rand(DataType.FLOAT, B, H));
        SDVariable weight = sd.var("weight", Nd4j.ones(DataType.FLOAT, H));

        FusedNormQuantize op = new FusedNormQuantize(sd, input, weight);
        SDVariable[] outputs = op.outputVariables();

        Map<String, INDArray> results = sd.outputAll(null);

        // Output 0: quantized [B, H] INT8
        INDArray quantized = results.get(outputs[0].name());
        assertNotNull(quantized, "FusedNormQuantize quantized output should not be null");
        assertArrayEquals(new long[]{B, H}, quantized.shape(),
                "Quantized output shape should be [B, H]");
        assertEquals(DataType.INT8, quantized.dataType(),
                "Quantized output should be INT8");

        // Output 1: scale [B] FLOAT32
        INDArray scale = results.get(outputs[1].name());
        assertNotNull(scale, "FusedNormQuantize scale output should not be null");
        assertEquals(DataType.FLOAT, scale.dataType(),
                "Scale output should be FLOAT");
        assertArrayEquals(new long[]{B}, scale.shape(), "Scale output shape should be [B]");

        // Each row normalizes to x / sqrt(mean(x^2) + eps) (unit gamma) and quantizes onto the
        // INT8 grid with scale = max|row| / 127: the codes reconstruct the row to within half a
        // step, and the largest magnitude takes the code 127.
        INDArray inputValues = input.getArr();
        for (int row = 0; row < B; row++) {
            double meanSquare = 0;
            for (int h = 0; h < H; h++) {
                double v = inputValues.getDouble(row, h);
                meanSquare += v * v;
            }
            double inv = 1.0 / Math.sqrt(meanSquare / H + FusedNormQuantize.DEFAULT_EPSILON);
            double rowScale = scale.getDouble(row);
            assertTrue(rowScale > 0, "Row " + row + " should have a positive scale, got " + rowScale);
            long maxCode = 0;
            for (int h = 0; h < H; h++) {
                long code = quantized.getLong(row, h);
                maxCode = Math.max(maxCode, Math.abs(code));
                double normalized = inputValues.getDouble(row, h) * inv;
                assertEquals(normalized, code * rowScale, rowScale * 0.5 + 1e-5,
                        "Code " + code + " at [" + row + ", " + h + "] should reconstruct " + normalized);
            }
            assertEquals(127, maxCode, "The largest magnitude of row " + row + " should take the code 127");
        }
    }

    @Test
    public void testMoeGate() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // MoE gating: top-K expert routing with load-balancing loss
        SameDiff sd = SameDiff.create();

        int T = 4, H = 32, E = 8;
        int topK = 2;
        SDVariable hidden = sd.var("hidden", Nd4j.rand(DataType.FLOAT, T, H));
        SDVariable gateWeight = sd.var("gateWeight", Nd4j.rand(DataType.FLOAT, H, E));

        MoeGate op = new MoeGate(sd, hidden, gateWeight, topK, E, 0.01f);
        SDVariable[] outputs = op.outputVariables();

        Map<String, INDArray> results = sd.outputAll(null);

        // Output 0: expert indices [T, K] INT64
        INDArray expertIndices = results.get(outputs[0].name());
        assertNotNull(expertIndices, "MoE expert indices should not be null");
        assertArrayEquals(new long[]{T, topK}, expertIndices.shape(),
                "Expert indices shape should be [T, topK]");
        assertEquals(DataType.INT64, expertIndices.dataType(),
                "Expert indices should be INT64");

        // Output 1: gate weights [T, K]
        INDArray gateWeights = results.get(outputs[1].name());
        assertNotNull(gateWeights, "MoE gate weights should not be null");
        assertArrayEquals(new long[]{T, topK}, gateWeights.shape(),
                "Gate weights shape should be [T, topK]");

        // Output 2: aux loss [1] scalar
        INDArray auxLoss = results.get(outputs[2].name());
        assertNotNull(auxLoss, "MoE auxiliary loss should not be null");
    }

    @Test
    public void testSelectiveScan() {
        // Selective scan (Mamba S6): h_t = A_t * h_{t-1} + B_t * x_t; y_t = C_t * h_t + D * x_t
        SameDiff sd = SameDiff.create();

        int B = 1, L = 10, D = 16, S = 4;
        SDVariable x = sd.var("x", Nd4j.rand(DataType.FLOAT, B, L, D));
        SDVariable a = sd.var("a", Nd4j.rand(DataType.FLOAT, B, L, S));
        SDVariable b = sd.var("b", Nd4j.rand(DataType.FLOAT, B, L, S));
        SDVariable c = sd.var("c", Nd4j.rand(DataType.FLOAT, B, L, S));
        SDVariable d = sd.var("d", Nd4j.rand(DataType.FLOAT, D));

        SDVariable output = new SelectiveScan(sd, x, a, b, c, d).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "Selective scan output should not be null");
        assertArrayEquals(new long[]{B, L, D}, result.shape(),
                "Selective scan output shape should be [B, L, D]");
    }

    @Test
    public void testMultiLoraMatmul() {
        Assumptions.assumeTrue(isCudaBackend(), "Test requires CUDA backend");
        // Multi-LoRA: output[i] = input[i] @ baseWeight + alpha * input[i] @ loraA[id] @ loraB[id]
        SameDiff sd = SameDiff.create();

        int batchSize = 3, I = 32, O = 16, numAdapters = 2, R = 4;
        SDVariable input = sd.var("input", Nd4j.rand(DataType.FLOAT, batchSize, I));
        SDVariable baseWeight = sd.var("baseWeight", Nd4j.rand(DataType.FLOAT, I, O));
        SDVariable loraA = sd.var("loraA", Nd4j.rand(DataType.FLOAT, numAdapters, I, R));
        SDVariable loraB = sd.var("loraB", Nd4j.rand(DataType.FLOAT, numAdapters, R, O));
        // Adapter IDs: assign samples to adapters 0, 1, 0
        SDVariable adapterIds = sd.var("adapterIds", Nd4j.createFromArray(new long[]{0, 1, 0}));

        SDVariable output = new MultiLoraMatmul(sd, input, baseWeight, loraA, loraB, adapterIds, 1.0f)
                .outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "Multi-LoRA output should not be null");
        assertArrayEquals(new long[]{batchSize, O}, result.shape(),
                "Multi-LoRA output shape should be [batch, O]");
    }

    @Test
    public void testColumnParallelLinear() {
        // Column-parallel: output_shard = input @ weightShard
        // With tpSize=1, this is just a standard matmul
        SameDiff sd = SameDiff.create();

        int B = 2, I = 32, O_shard = 8;
        SDVariable input = sd.var("input", Nd4j.rand(DataType.FLOAT, B, I));
        SDVariable weightShard = sd.var("weightShard", Nd4j.rand(DataType.FLOAT, I, O_shard));

        SDVariable output = new ColumnParallelLinear(sd, input, weightShard).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "Column-parallel linear output should not be null");
        // With tpSize=1 and gatherOutput=1 (default), output is [B, O_shard]
        assertArrayEquals(new long[]{B, O_shard}, result.shape(),
                "Column-parallel linear output shape should be [B, O/tp]");
    }

    @Test
    public void testRowParallelLinear() {
        // Row-parallel: partial = inputShard @ weightShard
        // With tpSize=1, this is just a standard matmul
        SameDiff sd = SameDiff.create();

        int B = 2, I_shard = 8, O = 16;
        SDVariable inputShard = sd.var("inputShard", Nd4j.rand(DataType.FLOAT, B, I_shard));
        SDVariable weightShard = sd.var("weightShard", Nd4j.rand(DataType.FLOAT, I_shard, O));

        SDVariable output = new RowParallelLinear(sd, inputShard, weightShard).outputVariable();

        Map<String, INDArray> results = sd.outputAll(null);
        INDArray result = results.get(output.name());

        assertNotNull(result, "Row-parallel linear output should not be null");
        assertArrayEquals(new long[]{B, O}, result.shape(),
                "Row-parallel linear output shape should be [B, O]");
    }

    @Test
    public void testFP8DataType() {
        // Verify DataType.FLOAT8 enum exists and has correct properties
        DataType fp8 = DataType.FLOAT8;
        assertNotNull(fp8, "DataType.FLOAT8 should exist");

        // toInt() should return 2
        assertEquals(2, fp8.toInt(), "FLOAT8 toInt() should return 2");

        // fromInt(2) should return FLOAT8
        assertEquals(DataType.FLOAT8, DataType.fromInt(2),
                "DataType.fromInt(2) should return FLOAT8");

        // isFPType should be true
        assertTrue(fp8.isFPType(), "FLOAT8 should be a floating point type");

        // width should be 1 byte
        assertEquals(1, fp8.width(), "FLOAT8 width should be 1 byte");

        // FP8 alias should work
        assertEquals(DataType.FLOAT8, DataType.FP8, "DataType.FP8 alias should equal FLOAT8");
    }
}
