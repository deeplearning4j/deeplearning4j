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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedRoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Isolation tests for the fusedGQADecodeKernel in FlashAttentionHelper.cu.
 *
 * The GQA decode kernel is dispatched when:
 * - supportedType / floatQuery (FLOAT32/DOUBLE/HALF/BFLOAT16 -- FlashAttentionHelper.cpp:1338-1339;
 *   BFLOAT16 is admitted here even though it is excluded from the separate, narrower
 *   supportedType gate that forward3D's single-head fusedAttentionCuda path uses)
 * - !noGQA (numQHeads != numKvHeads)
 * - isDecode (seqQ == 1)
 * - !needScores && !needLogits
 *
 * These tests verify correctness against a reference computation by comparing
 * the kernel output with manually-computed attention for known inputs.
 *
 * Key configurations tested:
 * - SmolDocling shapes: 9 Q heads, 3 KV heads, headDim=64
 * - Qwen3.5 shapes: 14 Q heads, 2 KV heads, headDim=128
 * - Non-contiguous KV (BHSD→BSHD permuted views) — the production path
 * - Attention bias with masked positions (large negative values)
 * - Full-buffer iteration with sparse valid positions (decode after prefill)
 */
public class TestFusedGQADecodeKernel {

    /**
     * Test GQA decode with SmolDocling-like shapes and contiguous KV.
     * batch=1, numQHeads=9, numKvHeads=3, headDim=64, seqKV=10
     *
     * Uses small seqKV so we can manually verify the attention computation.
     */
    @Test
    @DisplayName("GQA decode - SmolDocling shapes, contiguous KV, no bias")
    public void testGqaDecodeSmolDoclingContiguousNoBias() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64, seqKV = 10;
        int qHidden = numQHeads * headDim;  // 576
        int kvHidden = numKvHeads * headDim; // 192

        // Create inputs in the shape onnx_multi_head_attention expects: [batch, seq, hidden]
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);

        // Run via onnx_multi_head_attention (dispatches to fusedGQADecodeKernel on CUDA)
        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numQHeads, 0.0, false));
        INDArray attnOutput = result[0]; // [batch, 1, qHidden]

        // Reference computation: manual GQA attention
        INDArray reference = computeReferenceGQA(query, key, value, null,
                batch, numQHeads, numKvHeads, headDim, seqKV);

        // Compare
        assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());
        double maxDiff = attnOutput.sub(reference).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "GQA decode output differs from reference by " + maxDiff + " (threshold 1e-3)");
    }

    /**
     * Test GQA decode with non-contiguous KV (BHSD→BSHD permuted view).
     * This is the PRODUCTION path for in-place KV write mode in SmolDocling.
     *
     * Compares: running onnx_mha with past_key (triggers BHSD→BSHD permute internally)
     * vs: running onnx_mha with the same data as contiguous KV (no past_key).
     *
     * Both should produce the same attention output since the underlying data is identical.
     */
    @Test
    @DisplayName("GQA decode - non-contiguous BHSD→BSHD KV view vs contiguous")
    public void testGqaDecodeNonContiguousKV() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64;
        int pastSeq = 10;  // Past KV positions
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        // Create query: [batch, 1, qHidden]
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);

        // Create KV data: [batch, pastSeq, kvHidden] — the actual key/value data
        INDArray pastKvDataBSHD = Nd4j.randn(DataType.FLOAT, batch, pastSeq, kvHidden).muli(0.1);
        INDArray pastVvDataBSHD = Nd4j.randn(DataType.FLOAT, batch, pastSeq, kvHidden).muli(0.1);
        INDArray currentKey = Nd4j.randn(DataType.FLOAT, batch, 1, kvHidden).muli(0.1);
        INDArray currentValue = Nd4j.randn(DataType.FLOAT, batch, 1, kvHidden).muli(0.1);

        // Path 1: contiguous KV (concatenate past + current as flat BSHD array)
        INDArray fullKey = Nd4j.concat(1, pastKvDataBSHD, currentKey);    // [batch, pastSeq+1, kvHidden]
        INDArray fullValue = Nd4j.concat(1, pastVvDataBSHD, currentValue); // [batch, pastSeq+1, kvHidden]

        INDArray[] contiguousResult = Nd4j.exec(new OnnxMultiHeadAttention(query, fullKey, fullValue,
                null, null, null, numQHeads, 0.0, false));
        INDArray contiguousOutput = contiguousResult[0];

        // Path 2: past KV in BHSD format (triggers internal permute to non-contiguous BSHD view)
        // pastKey expected as [batch, numKvHeads, pastSeq, headDim] (BHSD)
        INDArray pastKeyBHSD = pastKvDataBSHD.reshape(batch, pastSeq, numKvHeads, headDim)
                .permute(0, 2, 1, 3).dup();  // dup to ensure contiguous BHSD
        INDArray pastValueBHSD = pastVvDataBSHD.reshape(batch, pastSeq, numKvHeads, headDim)
                .permute(0, 2, 1, 3).dup();

        INDArray[] pastResult = Nd4j.exec(new OnnxMultiHeadAttention(query, currentKey, currentValue,
                null, pastKeyBHSD, pastValueBHSD, numQHeads, 0.0, false));
        INDArray pastOutput = pastResult[0];

        // Both paths should produce the same attention output
        assertArrayEquals(new long[]{batch, 1, qHidden}, pastOutput.shape());
        double maxDiff = pastOutput.sub(contiguousOutput).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "Non-contiguous KV path output differs from contiguous path by " + maxDiff + " (threshold 1e-3)");
    }

    /**
     * Test GQA decode with attention bias (masked positions).
     * Simulates the decode-after-prefill scenario where most of the KV buffer is masked.
     */
    @Test
    @DisplayName("GQA decode - SmolDocling shapes with attention bias masking")
    public void testGqaDecodeWithBiasMasking() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64;
        int totalSeqKV = 100;  // Total KV positions in buffer
        int validPositions = 20;  // Only 20 tokens are valid (rest masked)
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        // Full KV: [batch, totalSeqKV, kvHidden] — positions beyond valid are random noise
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, totalSeqKV, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, totalSeqKV, kvHidden).muli(0.1);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);

        // Bias: 0 for valid positions [0..validPositions-1], -65504 for masked [validPositions..totalSeqKV-1]
        float[] biasData = new float[totalSeqKV];
        for (int i = validPositions; i < totalSeqKV; i++) {
            biasData[i] = -65504.0f;
        }
        INDArray attnBias = Nd4j.create(biasData, new long[]{1, 1, 1, totalSeqKV});

        // Run with full buffer + bias masking
        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, attnBias,
                null, null, numQHeads, 0.0, false));
        INDArray attnOutput = result[0];

        // Reference: compute with ONLY the valid positions (no masking needed)
        INDArray keyValid = key.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validPositions), NDArrayIndex.all());
        INDArray valueValid = value.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validPositions), NDArrayIndex.all());
        INDArray reference = computeReferenceGQA(query, keyValid, valueValid, null,
                batch, numQHeads, numKvHeads, headDim, validPositions);

        assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());
        double maxDiff = attnOutput.sub(reference).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "Masked GQA decode output differs from unmasked reference by " + maxDiff + " (threshold 1e-3)");
    }

    /**
     * Test GQA decode with FP16 inputs — SmolDocling uses HALF precision.
     * Verifies that the kernel handles FP16 accumulation correctly.
     */
    @Test
    @DisplayName("GQA decode - FP16 with attention bias")
    public void testGqaDecodeFP16WithBias() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64;
        int totalSeqKV = 50;
        int validPositions = 15;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        // Create FP16 inputs
        INDArray query = Nd4j.randn(DataType.HALF, batch, 1, qHidden).muli(0.1);
        INDArray key = Nd4j.randn(DataType.HALF, batch, totalSeqKV, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.HALF, batch, totalSeqKV, kvHidden).muli(0.1);

        // Bias in HALF (this is what SmolDocling does)
        float[] biasData = new float[totalSeqKV];
        for (int i = validPositions; i < totalSeqKV; i++) {
            biasData[i] = -65504.0f;
        }
        INDArray attnBias = Nd4j.create(biasData, new long[]{1, 1, 1, totalSeqKV}).castTo(DataType.HALF);

        // Run with FP16
        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, attnBias,
                null, null, numQHeads, 0.0, false));
        INDArray attnOutput = result[0];

        // Reference: same computation in FP32 for numerical accuracy
        INDArray queryF32 = query.castTo(DataType.FLOAT);
        INDArray keyValidF32 = key.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validPositions), NDArrayIndex.all())
                .castTo(DataType.FLOAT);
        INDArray valueValidF32 = value.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validPositions), NDArrayIndex.all())
                .castTo(DataType.FLOAT);
        INDArray reference = computeReferenceGQA(queryF32, keyValidF32, valueValidF32, null,
                batch, numQHeads, numKvHeads, headDim, validPositions);
        INDArray referenceHalf = reference.castTo(DataType.HALF);

        assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());
        // FP16 has lower precision — allow larger tolerance
        double maxDiff = attnOutput.castTo(DataType.FLOAT).sub(referenceHalf.castTo(DataType.FLOAT))
                .amaxNumber().doubleValue();
        assertTrue(maxDiff < 0.05,
                "FP16 GQA decode output differs from reference by " + maxDiff + " (threshold 0.05)");
    }

    /**
     * Test GQA decode matches MHA (non-GQA) when numQHeads == numKvHeads.
     * When headsPerKvHead == 1, the GQA kernel is NOT dispatched (noGQA=true),
     * so this verifies the fallback path. Useful as a sanity check.
     */
    @Test
    @DisplayName("Non-GQA decode - same path as reference commit (cuBLAS fallback)")
    public void testNonGqaDecodeFallback() {
        int batch = 1, numHeads = 4, headDim = 64, seqKV = 20;
        int hidden = numHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, hidden).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, hidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, hidden).muli(0.1);

        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numHeads, 0.0, false));
        INDArray attnOutput = result[0];

        // Reference computation (same as GQA with headsPerKvHead=1)
        INDArray reference = computeReferenceGQA(query, key, value, null,
                batch, numHeads, numHeads, headDim, seqKV);

        assertArrayEquals(new long[]{batch, 1, hidden}, attnOutput.shape());
        double maxDiff = attnOutput.sub(reference).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-4,
                "Non-GQA decode output differs from reference by " + maxDiff + " (threshold 1e-4)");
    }

    /**
     * Test GQA decode with Qwen3.5 shapes: 14 Q heads, 2 KV heads, headDim=128.
     */
    @Test
    @DisplayName("GQA decode - Qwen3.5 shapes (14 Q heads, 2 KV heads, dim=128)")
    public void testGqaDecodeQwenShapes() {
        int batch = 1, numQHeads = 14, numKvHeads = 2, headDim = 128, seqKV = 30;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);

        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numQHeads, 0.0, false));
        INDArray attnOutput = result[0];

        INDArray reference = computeReferenceGQA(query, key, value, null,
                batch, numQHeads, numKvHeads, headDim, seqKV);

        assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());
        double maxDiff = attnOutput.sub(reference).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "Qwen GQA decode output differs from reference by " + maxDiff + " (threshold 1e-3)");
    }

    /**
     * Stress test: large seqKV with many masked positions (mimics SmolDocling production).
     * maxSeqLen ~1400, only 27 positions valid after prefill.
     */
    @Test
    @DisplayName("GQA decode - production-scale buffer (1400 seqKV, 27 valid)")
    public void testGqaDecodeProductionScale() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64;
        int maxSeqLen = 1400;
        int validPositions = 27;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);
        // Full buffer — noise everywhere (simulates stale/uninitialized data beyond valid range)
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, maxSeqLen, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, maxSeqLen, kvHidden).muli(0.1);

        // Mask: 0 for valid, -65504 for invalid
        float[] biasData = new float[maxSeqLen];
        for (int i = validPositions; i < maxSeqLen; i++) {
            biasData[i] = -65504.0f;
        }
        INDArray attnBias = Nd4j.create(biasData, new long[]{1, 1, 1, maxSeqLen});

        // Full buffer execution with masking
        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, attnBias,
                null, null, numQHeads, 0.0, false));
        INDArray attnOutput = result[0];

        // Reference: only valid positions (no masking needed)
        INDArray keyValid = key.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validPositions), NDArrayIndex.all());
        INDArray valueValid = value.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validPositions), NDArrayIndex.all());
        INDArray reference = computeReferenceGQA(query, keyValid, valueValid, null,
                batch, numQHeads, numKvHeads, headDim, validPositions);

        assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());
        double maxDiff = attnOutput.sub(reference).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "Production-scale GQA decode output differs from reference by " + maxDiff + " (threshold 1e-3)");
    }

    /**
     * Test that GQA decode with full-buffer + bias masking produces the same output
     * as GQA decode with only the valid positions (no masking needed).
     *
     * This tests the core invariant: masking positions with -65504 bias should make
     * them contribute zero to the attention output, equivalent to not having them.
     *
     * Uses only the no-past-KV path (direct K/V input) to avoid concat path differences.
     */
    @Test
    @DisplayName("GQA decode - full buffer + masking equals valid-only (no past KV)")
    public void testGqaDecodeFullBufferMaskingEqualsValidOnly() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64;
        int maxSeqLen = 100;
        int validLen = 21;  // Tokens 0..20 are valid
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);

        // Full buffer: [batch, maxSeqLen, kvHidden] — random data everywhere
        INDArray keyFull = Nd4j.randn(DataType.FLOAT, batch, maxSeqLen, kvHidden).muli(0.1);
        INDArray valueFull = Nd4j.randn(DataType.FLOAT, batch, maxSeqLen, kvHidden).muli(0.1);

        // Valid-only slice: [batch, validLen, kvHidden]
        INDArray keyValid = keyFull.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen), NDArrayIndex.all()).dup();
        INDArray valueValid = valueFull.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen), NDArrayIndex.all()).dup();

        // Path 1: valid only (no masking needed)
        INDArray[] validResult = Nd4j.exec(new OnnxMultiHeadAttention(query, keyValid, valueValid,
                null, null, null, numQHeads, 0.0, false));
        INDArray validOutput = validResult[0];

        // Path 2: full buffer with bias masking
        float[] biasData = new float[maxSeqLen];
        for (int i = validLen; i < maxSeqLen; i++) {
            biasData[i] = -65504.0f;
        }
        INDArray attnBias = Nd4j.create(biasData, new long[]{1, 1, 1, maxSeqLen});

        INDArray[] maskedResult = Nd4j.exec(new OnnxMultiHeadAttention(query, keyFull, valueFull,
                attnBias, null, null, numQHeads, 0.0, false));
        INDArray maskedOutput = maskedResult[0];

        // Both should produce the same output
        assertArrayEquals(new long[]{batch, 1, qHidden}, maskedOutput.shape());
        double maxDiff = maskedOutput.sub(validOutput).amaxNumber().doubleValue();
        assertTrue(maxDiff < 1e-3,
                "Full-buffer+masked output differs from valid-only by " + maxDiff + " (threshold 1e-3)");
    }

    /**
     * Test basic output sanity: GQA decode should NOT produce all-zeros,
     * should NOT produce NaN/Inf, and token probabilities should be reasonable.
     */
    @Test
    @DisplayName("GQA decode - sanity checks (no NaN, no zeros, bounded output)")
    public void testGqaDecodeSanity() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64, seqKV = 30;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);

        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numQHeads, 0.0, false));
        INDArray attnOutput = result[0];

        // Sync to host for checks
        float[] outputData = attnOutput.data().asFloat();

        // No NaN or Inf
        for (int i = 0; i < outputData.length; i++) {
            assertFalse(Float.isNaN(outputData[i]), "Output contains NaN at index " + i);
            assertFalse(Float.isInfinite(outputData[i]), "Output contains Inf at index " + i);
        }

        // Not all zeros
        double maxAbs = attnOutput.amaxNumber().doubleValue();
        assertTrue(maxAbs > 1e-6, "Output is all zeros (max abs = " + maxAbs + ")");

        // Output should be bounded (attention output is a weighted average of V values)
        double valueMax = value.amaxNumber().doubleValue();
        assertTrue(maxAbs <= valueMax * 2.0,
                "Output max (" + maxAbs + ") exceeds 2x max value (" + valueMax + ") — suspicious");
    }

    /**
     * Test multi-step decode: verify that output changes between steps
     * (i.e., the kernel is actually reading updated KV cache positions).
     */
    @Test
    @DisplayName("GQA decode - multi-step produces different outputs per step")
    public void testGqaDecodeMultiStep() {
        int batch = 1, numQHeads = 9, numKvHeads = 3, headDim = 64;
        int seqKV = 10;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, qHidden).muli(0.1);
        INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);
        INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, kvHidden).muli(0.1);

        // Step 1: attend over seqKV positions
        INDArray[] result1 = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numQHeads, 0.0, false));

        // Step 2: add one more KV position (different data)
        INDArray newKV = Nd4j.randn(DataType.FLOAT, batch, 1, kvHidden).muli(0.5); // larger magnitude
        INDArray keyExtended = Nd4j.concat(1, key, newKV);
        INDArray valueExtended = Nd4j.concat(1, value, newKV);

        INDArray[] result2 = Nd4j.exec(new OnnxMultiHeadAttention(query, keyExtended, valueExtended,
                null, null, null, numQHeads, 0.0, false));

        // Outputs should differ
        double diff = result1[0].sub(result2[0]).amaxNumber().doubleValue();
        assertTrue(diff > 1e-4, "Multi-step outputs are identical (diff=" + diff + ") — kernel may not read new KV");
    }

    /**
     * Every row of a speculative target window must match the same Q/K/V rows
     * evaluated as chained scalar target steps. This exercises the exact Qwen3.5
     * cache-form contract: rank-4 BSHD GQA, a live static KV cache, tensor cache
     * positions, and rank-4 additive causal masks.
     */
    @Test
    @DisplayName("GQA cache window - all rows match chained scalar target evaluation")
    public void testGqaCacheWindowMatchesChainedScalar() {
        int batch = 1;
        int window = 5;
        int numQHeads = 8;
        int numKvHeads = 2;
        int headDim = 256;
        int maxKvLength = 91;
        int basePosition = 18;

        Nd4j.getRandom().setSeed(123456L);
        INDArray queryWindow = Nd4j.randn(DataType.FLOAT,
                batch, window, numQHeads, headDim).muli(0.1);
        INDArray keyWindow = Nd4j.randn(DataType.FLOAT,
                batch, window, numKvHeads, headDim).muli(0.1);
        INDArray valueWindow = Nd4j.randn(DataType.FLOAT,
                batch, window, numKvHeads, headDim).muli(0.1);

        INDArray initialKeyCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray initialValueCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray scalarKeyCache = initialKeyCache.dup();
        INDArray scalarValueCache = initialValueCache.dup();
        INDArray windowKeyCache = initialKeyCache.dup();
        INDArray windowValueCache = initialValueCache.dup();

        float[] windowBiasData = new float[window * maxKvLength];
        for (int q = 0; q < window; q++) {
            for (int k = 0; k < maxKvLength; k++) {
                windowBiasData[q * maxKvLength + k] =
                        k <= basePosition + q ? 0.0f : -1.0e9f;
            }
        }
        INDArray windowBias = Nd4j.create(windowBiasData,
                new long[]{1, 1, window, maxKvLength});

        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);
        INDArray windowOutput = Nd4j.exec(new DotProductAttentionV2(
                queryWindow, valueWindow, keyWindow,
                emptyQueryMask, emptyValueMask, windowKeyCache, windowValueCache,
                Nd4j.scalar(DataType.INT64, basePosition),
                windowBias, 0.0, 0.0, false, false))[0];

        for (int q = 0; q < window; q++) {
            INDArray queryScalar = queryWindow.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();
            INDArray keyScalar = keyWindow.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();
            INDArray valueScalar = valueWindow.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();

            float[] scalarBiasData = new float[maxKvLength];
            for (int k = 0; k < maxKvLength; k++) {
                scalarBiasData[k] = k <= basePosition + q ? 0.0f : -1.0e9f;
            }
            INDArray scalarBias = Nd4j.create(scalarBiasData,
                    new long[]{1, 1, 1, maxKvLength});
            INDArray scalarOutput = Nd4j.exec(new DotProductAttentionV2(
                    queryScalar, valueScalar, keyScalar,
                    emptyQueryMask, emptyValueMask, scalarKeyCache, scalarValueCache,
                    Nd4j.scalar(DataType.INT64, basePosition + q),
                    scalarBias, 0.0, 0.0, false, false))[0];
            INDArray windowRow = windowOutput.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();

            double maxDiff = scalarOutput.sub(windowRow).amaxNumber().doubleValue();
            double l1Diff = scalarOutput.sub(windowRow).norm1Number().doubleValue();
            assertTrue(maxDiff == 0.0,
                    "Window row " + q + " differs from chained scalar output: maxDiff="
                            + maxDiff + ", l1Diff=" + l1Diff);
        }
    }

    /**
     * A rejected speculative suffix remains physically present in the static cache until the
     * next target window overwrites it. Before row 0 of that next window attends to its newly
     * written position, every overlapping cache row must contain the new window's K/V rather
     * than the rejected rows from the previous call.
     */
    @Test
    @DisplayName("GQA cache window - overlapping rejected suffix is overwritten")
    public void testGqaOverlappingWindowOverwritesRejectedSuffix() {
        int batch = 1;
        int window = 5;
        int numQHeads = 8;
        int numKvHeads = 2;
        int headDim = 256;
        int maxKvLength = 91;
        int firstBasePosition = 18;
        int secondBasePosition = firstBasePosition + 1;

        Nd4j.getRandom().setSeed(246810L);
        INDArray firstQuery = Nd4j.randn(DataType.FLOAT,
                batch, window, numQHeads, headDim).muli(0.1);
        INDArray firstKey = Nd4j.randn(DataType.FLOAT,
                        batch, numKvHeads, window, headDim)
                .permute(0, 2, 1, 3);
        INDArray firstValue = Nd4j.randn(DataType.FLOAT,
                        batch, numKvHeads, window, headDim)
                .permute(0, 2, 1, 3);
        INDArray secondQuery = Nd4j.randn(DataType.FLOAT,
                batch, window, numQHeads, headDim).muli(0.1);
        INDArray secondKey = Nd4j.randn(DataType.FLOAT,
                        batch, numKvHeads, window, headDim)
                .permute(0, 2, 1, 3);
        INDArray secondValue = Nd4j.randn(DataType.FLOAT,
                        batch, numKvHeads, window, headDim)
                .permute(0, 2, 1, 3);

        INDArray initialKeyCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray initialValueCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray overlappingKeyCache = initialKeyCache.dup();
        INDArray overlappingValueCache = initialValueCache.dup();
        INDArray scalarKeyCache = initialKeyCache.dup();
        INDArray scalarValueCache = initialValueCache.dup();
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        float[] firstBiasData = new float[window * maxKvLength];
        float[] secondBiasData = new float[window * maxKvLength];
        for (int q = 0; q < window; q++) {
            for (int k = 0; k < maxKvLength; k++) {
                firstBiasData[q * maxKvLength + k] =
                        k <= firstBasePosition + q ? 0.0f : -1.0e9f;
                secondBiasData[q * maxKvLength + k] =
                        k <= secondBasePosition + q ? 0.0f : -1.0e9f;
            }
        }
        INDArray firstBias = Nd4j.create(firstBiasData,
                new long[]{1, 1, window, maxKvLength});
        INDArray secondBias = Nd4j.create(secondBiasData,
                new long[]{1, 1, window, maxKvLength});

        Nd4j.exec(new DotProductAttentionV2(
                firstQuery, firstValue, firstKey,
                emptyQueryMask, emptyValueMask,
                overlappingKeyCache, overlappingValueCache,
                Nd4j.scalar(DataType.INT64, firstBasePosition),
                firstBias, 0.0, 0.0, false, false));

        INDArray overlappingOutput = Nd4j.exec(new DotProductAttentionV2(
                secondQuery, secondValue, secondKey,
                emptyQueryMask, emptyValueMask,
                overlappingKeyCache, overlappingValueCache,
                Nd4j.scalar(DataType.INT64, secondBasePosition),
                secondBias, 0.0, 0.0, false, false))[0];

        INDArray firstQueryRow = firstQuery.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray firstKeyRow = firstKey.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray firstValueRow = firstValue.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray secondQueryRow = secondQuery.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray secondKeyRow = secondKey.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray secondValueRow = secondValue.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();

        INDArray firstScalarBias = firstBias.get(
                NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all()).dup();
        INDArray secondScalarBias = secondBias.get(
                NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all()).dup();
        Nd4j.exec(new DotProductAttentionV2(
                firstQueryRow, firstValueRow, firstKeyRow,
                emptyQueryMask, emptyValueMask,
                scalarKeyCache, scalarValueCache,
                Nd4j.scalar(DataType.INT64, firstBasePosition),
                firstScalarBias, 0.0, 0.0, false, false));
        INDArray scalarOutput = Nd4j.exec(new DotProductAttentionV2(
                secondQueryRow, secondValueRow, secondKeyRow,
                emptyQueryMask, emptyValueMask,
                scalarKeyCache, scalarValueCache,
                Nd4j.scalar(DataType.INT64, secondBasePosition),
                secondScalarBias, 0.0, 0.0, false, false))[0];

        INDArray overlappingRowZero = overlappingOutput.get(
                NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        double maxDiff = scalarOutput.sub(overlappingRowZero).amaxNumber().doubleValue();
        double l1Diff = scalarOutput.sub(overlappingRowZero).norm1Number().doubleValue();
        assertEquals(0.0, maxDiff,
                "Second window row 0 retained rejected K/V from the first window; l1=" + l1Diff);
    }

    /**
     * The cache-form op must scatter logical BSHD rows, not flat physical spans. Qwen's
     * RoPE/reshape chain can supply BSHD views whose sequence and head strides are swapped;
     * row 1 must still observe row 0's newly-written key during the same target window.
     */
    @Test
    @DisplayName("GQA cache window - non-contiguous KV rows match chained scalar evaluation")
    public void testGqaCacheWindowNonContiguousKvMatchesChainedScalar() {
        int batch = 1;
        int window = 2;
        int numQHeads = 8;
        int numKvHeads = 2;
        int headDim = 256;
        int maxKvLength = 91;
        int basePosition = 18;

        Nd4j.getRandom().setSeed(654321L);
        INDArray queryWindow = Nd4j.randn(DataType.FLOAT,
                batch, window, numQHeads, headDim).muli(0.1);
        INDArray keyWindow = Nd4j.randn(DataType.FLOAT,
                        batch, numKvHeads, window, headDim)
                .permute(0, 2, 1, 3);
        INDArray valueWindow = Nd4j.randn(DataType.FLOAT,
                        batch, numKvHeads, window, headDim)
                .permute(0, 2, 1, 3);
        assertEquals(headDim, keyWindow.stride(1),
                "Fixture must retain the non-contiguous BHSD-to-BSHD sequence stride");
        assertEquals(window * headDim, keyWindow.stride(2),
                "Fixture must retain the non-contiguous BHSD-to-BSHD head stride");

        INDArray initialKeyCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray initialValueCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray scalarKeyCache = initialKeyCache.dup();
        INDArray scalarValueCache = initialValueCache.dup();
        INDArray windowKeyCache = initialKeyCache.dup();
        INDArray windowValueCache = initialValueCache.dup();

        float[] windowBiasData = new float[window * maxKvLength];
        for (int q = 0; q < window; q++) {
            for (int k = 0; k < maxKvLength; k++) {
                windowBiasData[q * maxKvLength + k] =
                        k <= basePosition + q ? 0.0f : -1.0e9f;
            }
        }
        INDArray windowBias = Nd4j.create(windowBiasData,
                new long[]{1, 1, window, maxKvLength});
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        INDArray windowOutput = Nd4j.exec(new DotProductAttentionV2(
                queryWindow, valueWindow, keyWindow,
                emptyQueryMask, emptyValueMask, windowKeyCache, windowValueCache,
                Nd4j.scalar(DataType.INT64, basePosition),
                windowBias, 0.0, 0.0, false, false))[0];
        windowOutput.getDouble(0);

        for (int q = 0; q < window; q++) {
            INDArray queryScalar = queryWindow.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();
            INDArray keyScalar = keyWindow.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();
            INDArray valueScalar = valueWindow.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();

            float[] scalarBiasData = new float[maxKvLength];
            for (int k = 0; k < maxKvLength; k++) {
                scalarBiasData[k] = k <= basePosition + q ? 0.0f : -1.0e9f;
            }
            INDArray scalarBias = Nd4j.create(scalarBiasData,
                    new long[]{1, 1, 1, maxKvLength});
            INDArray scalarOutput = Nd4j.exec(new DotProductAttentionV2(
                    queryScalar, valueScalar, keyScalar,
                    emptyQueryMask, emptyValueMask, scalarKeyCache, scalarValueCache,
                    Nd4j.scalar(DataType.INT64, basePosition + q),
                    scalarBias, 0.0, 0.0, false, false))[0];
            INDArray windowRow = windowOutput.get(
                    NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup();

            double maxDiff = scalarOutput.sub(windowRow).amaxNumber().doubleValue();
            double l1Diff = scalarOutput.sub(windowRow).norm1Number().doubleValue();
            assertEquals(0.0, maxDiff,
                    "Non-contiguous window row " + q + " differs from chained scalar output; l1=" + l1Diff);
        }
    }

    @Test
    @DisplayName("GQA auxiliary outputs - nonzero array offsets match dense inputs")
    public void testGqaAuxiliaryOutputsHonorArrayOffsets() {
        int batch = 1;
        int window = 1;
        int numQHeads = 8;
        int numKvHeads = 2;
        int headDim = 256;
        int maxKvLength = 91;
        int basePosition = 18;

        Nd4j.getRandom().setSeed(890123L);
        INDArray queryBacking = Nd4j.randn(DataType.FLOAT,
                batch, window + 1, numQHeads, headDim).muli(0.1);
        INDArray keyBacking = Nd4j.randn(DataType.FLOAT,
                batch, window + 1, numKvHeads, headDim).muli(0.1);
        INDArray valueBacking = Nd4j.randn(DataType.FLOAT,
                batch, window + 1, numKvHeads, headDim).muli(0.1);
        INDArray keyCacheBacking = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength + 1, numKvHeads, headDim).muli(0.1);
        INDArray valueCacheBacking = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength + 1, numKvHeads, headDim).muli(0.1);
        INDArray biasBacking = Nd4j.valueArrayOf(
                new long[]{1, 1, window + 1, maxKvLength}, -1.0e9).castTo(DataType.FLOAT);

        INDArray query = queryBacking.get(
                NDArrayIndex.all(), NDArrayIndex.interval(1, window + 1),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray key = keyBacking.get(
                NDArrayIndex.all(), NDArrayIndex.interval(1, window + 1),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray value = valueBacking.get(
                NDArrayIndex.all(), NDArrayIndex.interval(1, window + 1),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray keyCache = keyCacheBacking.get(
                NDArrayIndex.all(), NDArrayIndex.interval(1, maxKvLength + 1),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray valueCache = valueCacheBacking.get(
                NDArrayIndex.all(), NDArrayIndex.interval(1, maxKvLength + 1),
                NDArrayIndex.all(), NDArrayIndex.all());
        INDArray bias = biasBacking.get(
                NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(1, window + 1), NDArrayIndex.all());
        bias.get(
                NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.all(),
                NDArrayIndex.interval(0, basePosition + 1)).assign(0.0);

        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);
        INDArray cachePosition = Nd4j.scalar(DataType.INT64, basePosition);
        INDArray[] expected = Nd4j.exec(new DotProductAttentionV2(
                query.dup(), value.dup(), key.dup(),
                emptyQueryMask, emptyValueMask, keyCache.dup(), valueCache.dup(),
                cachePosition, bias.dup(), 0.0, 0.0, false, false));
        INDArray[] actual = Nd4j.exec(new DotProductAttentionV2(
                query, value, key,
                emptyQueryMask, emptyValueMask, keyCache, valueCache,
                cachePosition, bias, 0.0, 0.0, false, false));

        assertEquals(3, actual.length);
        for (int output = 0; output < actual.length; output++) {
            assertArrayExactMatchingInfinities(expected[output], actual[output],
                    "Offset view DPA output " + output + " differs from dense input");
        }
    }

    @Test
    @DisplayName("GQA Split-KV wide-head 512 and asymmetric MLA (576, 512) / (128, 512) decode parity")
    public void testGqaSplitKvWideHead512AndAsymmetricMlaDecode() {
        int batch = 1;
        int seqKV = 1024;
        int numQHeads = 8;
        int numKvHeads = 2;

        // Covers: (1) Gemma-4 512x512 symmetric (FLOAT, BFLOAT16, DOUBLE -> widened Split-KV path),
        // (2) DeepSeek MLA asymmetric (576, 512) and FA4 beta46 (128, 512) -> widened Split-KV path.
        int[][] dimPairs = {
                {512, 512},
                {576, 512},
                {128, 512}
        };
        DataType[] dtypes = {DataType.FLOAT, DataType.BFLOAT16, DataType.DOUBLE};

        INDArray emptyMask = Nd4j.empty(DataType.FLOAT);
        for (int[] dims : dimPairs) {
            int headDim = dims[0];
            int valueDim = dims[1];
            for (DataType dt : dtypes) {
                Nd4j.getRandom().setSeed(12345L + headDim * 31L + valueDim * 7L + dt.ordinal());
                INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, numQHeads, headDim).muli(0.08).castTo(dt);
                INDArray key = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, headDim).muli(0.08).castTo(dt);
                INDArray value = Nd4j.randn(DataType.FLOAT, batch, seqKV, numKvHeads, valueDim).muli(0.08).castTo(dt);

                INDArray output = Nd4j.exec(new DotProductAttentionV2(
                        query, value, key,
                        emptyMask, emptyMask,
                        null, null, null, null,
                        0.0, 0.0, false, false))[0];

                assertArrayEquals(new long[]{batch, 1, numQHeads, valueDim}, output.shape(),
                        "Shape mismatch for dims=(" + headDim + "," + valueDim + "), dtype=" + dt);

                INDArray reference = computeReferenceAsymmetricGQA(
                        query, key, value, batch, numQHeads, numKvHeads, headDim, valueDim, seqKV);

                INDArray outF64 = output.castTo(DataType.DOUBLE);
                double maxDiff = outF64.sub(reference).amaxNumber().doubleValue();
                double tol = (dt == DataType.BFLOAT16) ? 1.5e-2 : 1e-3;
                assertTrue(maxDiff < tol,
                        "Split-KV wide/MLA mismatch for dims=(" + headDim + "," + valueDim + "), dtype=" + dt
                                + ": maxDiff=" + maxDiff + " (tol=" + tol + ")");
            }
        }
    }

    /** Manual double-precision reference for asymmetric GQA/MLA decode [B, 1, numQHeads, headDim] x [B, seqKV, numKvHeads, headDim/valueDim]. */
    private static INDArray computeReferenceAsymmetricGQA(
            INDArray query, INDArray key, INDArray value,
            int batch, int numQHeads, int numKvHeads, int headDim, int valueDim, int seqKV) {
        double scale = 1.0 / Math.sqrt(headDim);
        int headsPerKv = numQHeads / numKvHeads;
        double[] qData = query.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        double[] kData = key.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        double[] vData = value.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        double[] outData = new double[batch * numQHeads * valueDim];
        double[] scores = new double[seqKV];

        for (int b = 0; b < batch; b++) {
            for (int qh = 0; qh < numQHeads; qh++) {
                int kvh = qh / headsPerKv;
                int qBase = (b * numQHeads + qh) * headDim;
                double maxScore = Double.NEGATIVE_INFINITY;
                for (int s = 0; s < seqKV; s++) {
                    int kBase = ((b * seqKV + s) * numKvHeads + kvh) * headDim;
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) {
                        dot += qData[qBase + d] * kData[kBase + d];
                    }
                    double sc = dot * scale;
                    scores[s] = sc;
                    if (sc > maxScore) {
                        maxScore = sc;
                    }
                }
                double sumExp = 0.0;
                for (int s = 0; s < seqKV; s++) {
                    scores[s] = Math.exp(scores[s] - maxScore);
                    sumExp += scores[s];
                }
                int oBase = (b * numQHeads + qh) * valueDim;
                for (int d = 0; d < valueDim; d++) {
                    double acc = 0.0;
                    for (int s = 0; s < seqKV; s++) {
                        int vBase = ((b * seqKV + s) * numKvHeads + kvh) * valueDim;
                        acc += (scores[s] / sumExp) * vData[vBase + d];
                    }
                    outData[oBase + d] = acc;
                }
            }
        }
        return Nd4j.create(outData, new long[]{batch, 1, numQHeads, valueDim}, DataType.DOUBLE);
    }

    /** Exact float comparison that treats equal infinities (-Inf == -Inf for masked logits) as 0 diff. */
    private static void assertArrayExactMatchingInfinities(INDArray expected, INDArray actual, String message) {
        assertArrayEquals(expected.shape(), actual.shape(), message + ": shape mismatch");
        float[] e = expected.dup('c').castTo(DataType.FLOAT).data().asFloat();
        float[] a = actual.dup('c').castTo(DataType.FLOAT).data().asFloat();
        double maxDiff = 0.0;
        double l1Diff = 0.0;
        for (int i = 0; i < e.length; i++) {
            if (Float.isInfinite(e[i]) && Float.isInfinite(a[i]) && e[i] == a[i]) {
                continue;
            }
            double diff = Math.abs((double) e[i] - (double) a[i]);
            if (Double.isNaN(diff) || diff > maxDiff) maxDiff = diff;
            l1Diff += diff;
        }
        assertEquals(0.0, maxDiff, message + "; l1=" + l1Diff);
    }

    /**
     * Combines the two contracts that the eager cache-window test and the generic
     * DSP attention tests cover separately: a non-contiguous GQA target window and
     * repeated execution after DSP shape freeze. Fused RoPE produces Q/K immediately
     * before DPA, reproducing the Triton-island-to-native-gap boundary in Qwen. All
     * three DPA outputs are fetched so the test follows the same native fallback.
     */
    @Test
    @DisplayName("GQA cache window - fused RoPE frozen DSP all outputs match eager")
    public void testGqaCacheWindowFusedRopeFrozenDspMatchesEager() {
        runGqaCacheWindowFusedRopeFrozenDsp(true, false);
    }

    @Test
    @DisplayName("GQA cache window - fused RoPE frozen DSP output-only matches eager")
    public void testGqaCacheWindowFusedRopeFrozenDspOutputOnlyMatchesEager() {
        runGqaCacheWindowFusedRopeFrozenDsp(false, false);
    }

    @Test
    @DisplayName("GQA cache window - frozen DSP consumes current replay K/V")
    public void testGqaCacheWindowChangingKvFrozenDspMatchesEager() {
        runGqaCacheWindowFusedRopeFrozenDsp(true, true);
    }

    private void runGqaCacheWindowFusedRopeFrozenDsp(
            boolean fetchAuxOutputs, boolean varyKvAcrossReplays) {
        int batch = 1;
        int window = 5;
        int numQHeads = 8;
        int numKvHeads = 2;
        int headDim = 256;
        int maxKvLength = 91;
        int basePosition = 18;
        double freqBase = 10_000_000.0;

        Nd4j.getRandom().setSeed(789012L);
        INDArray queryWindow = Nd4j.randn(DataType.FLOAT,
                batch, window, numQHeads, headDim).muli(0.1);
        INDArray keyPhysical = Nd4j.randn(DataType.FLOAT,
                batch, numKvHeads, window, headDim).muli(0.1);
        INDArray valuePhysical = Nd4j.randn(DataType.FLOAT,
                batch, numKvHeads, window, headDim).muli(0.1);
        INDArray keyWindow = keyPhysical.permute(0, 2, 1, 3);
        INDArray valueWindow = valuePhysical.permute(0, 2, 1, 3);
        INDArray initialKeyCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray initialValueCache = Nd4j.randn(DataType.FLOAT,
                batch, maxKvLength, numKvHeads, headDim).muli(0.1);
        INDArray cachePosition = Nd4j.scalar(DataType.INT64, basePosition);

        float[] biasData = new float[window * maxKvLength];
        for (int q = 0; q < window; q++) {
            for (int k = 0; k < maxKvLength; k++) {
                biasData[q * maxKvLength + k] =
                        k <= basePosition + q ? 0.0f : -1.0e9f;
            }
        }
        INDArray attentionBias = Nd4j.create(biasData,
                new long[]{1, 1, window, maxKvLength});
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        String previousDspProperty = System.getProperty(
                ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = SameDiff.create();
        try {
            System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
            InferenceSession.setDynamicShapePlanEnabled(true);

            SDVariable query = sd.placeHolder("query", DataType.FLOAT,
                    batch, window, numQHeads, headDim);
            SDVariable keyInput = sd.placeHolder("key_physical", DataType.FLOAT,
                    batch, numKvHeads, window, headDim);
            SDVariable valueInput = sd.placeHolder("value_physical", DataType.FLOAT,
                    batch, numKvHeads, window, headDim);
            SDVariable keyView = keyInput.permute(0, 2, 1, 3);
            SDVariable value = valueInput.permute(0, 2, 1, 3);
            SDVariable keyCache = sd.placeHolder("key_cache", DataType.FLOAT,
                    batch, maxKvLength, numKvHeads, headDim);
            SDVariable valueCache = sd.placeHolder("value_cache", DataType.FLOAT,
                    batch, maxKvLength, numKvHeads, headDim);
            SDVariable position = sd.placeHolder("cache_position", DataType.INT64);
            SDVariable bias = sd.placeHolder("attention_bias", DataType.FLOAT,
                    1, 1, window, maxKvLength);
            SDVariable queryRopeVar = new FusedRoPE(
                    sd, query, position, FusedRoPE.ROPE_TYPE_NEOX,
                    freqBase, 1.0, headDim).outputVariable();
            SDVariable keyRopeVar = new FusedRoPE(
                    sd, keyView, position, FusedRoPE.ROPE_TYPE_NEOX,
                    freqBase, 1.0, headDim).outputVariable();
            DotProductAttentionV2 op = new DotProductAttentionV2(
                    sd, queryRopeVar, value, keyRopeVar, null, null,
                    keyCache, valueCache, position, bias,
                    0.0, 0.0, false, false);
            SDVariable[] outputVariables = op.outputVariables();
            String[] outputNames = fetchAuxOutputs
                    ? new String[]{
                            outputVariables[0].name(),
                            outputVariables[1].name(),
                            outputVariables[2].name(),
                            queryRopeVar.name(),
                            keyRopeVar.name()
                    }
                    : new String[]{
                            outputVariables[0].name(),
                            queryRopeVar.name(),
                            keyRopeVar.name()
                    };

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("query", queryWindow);
            inputs.put("key_physical", keyPhysical);
            inputs.put("value_physical", valuePhysical);
            inputs.put("key_cache", initialKeyCache.dup());
            inputs.put("value_cache", initialValueCache.dup());
            inputs.put("cache_position", cachePosition);
            inputs.put("attention_bias", attentionBias);

            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int execution = 0; execution < 8; execution++) {
                if (varyKvAcrossReplays && execution > 0) {
                    // Keep every shape and cache allocation fixed while making the current
                    // replay distinguishable from the cache contents left by its predecessor.
                    // A read of last replay's freshly-scattered window must therefore fail.
                    keyPhysical.addi(0.03125f);
                    valuePhysical.muli(0.875f).addi(0.015625f);
                }
                Map<String, INDArray> actual = sd.output(inputs, outputNames);
                INDArray replayQuery = actual.get(queryRopeVar.name());
                INDArray replayKey = actual.get(keyRopeVar.name());
                assertNotNull(replayQuery, "Missing replayed fused-RoPE query");
                assertNotNull(replayKey, "Missing replayed fused-RoPE key");
                INDArray[] expected = Nd4j.exec(new DotProductAttentionV2(
                        replayQuery, valueWindow, replayKey,
                        emptyQueryMask, emptyValueMask,
                        initialKeyCache.dup(), initialValueCache.dup(),
                        cachePosition, attentionBias, 0.0, 0.0, false, false));
                assertEquals(3, expected.length);

                int dpaOutputsToCompare = fetchAuxOutputs ? 3 : 1;
                for (int output = 0; output < dpaOutputsToCompare; output++) {
                    INDArray actualOutput = actual.get(outputNames[output]);
                    assertNotNull(actualOutput,
                            "Missing DPA output " + output + " at execution " + execution);
                    assertArrayExactMatchingInfinities(expected[output], actualOutput,
                            "Frozen DSP execution " + execution + " DPA output " + output + " differs from eager");
                }
            }
        } finally {
            sd.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
            if (previousDspProperty == null) {
                System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
            } else {
                System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED,
                        previousDspProperty);
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Raw-bit online-vs-deferred-normalize overflow boundary. Gates FlashNormalizeBeforePv<T>
    // (FlashAttentionHelper.cu:108-115): default true (online normalize, rescale-as-you-go) for
    // every T except float16 (false -- deferred to one division at the very end, safe only
    // because HALF's own storage max, 65504, leaves enormous headroom under AccT=float's
    // range). BFLOAT16 dispatches through this same decode kernel: forward4D's floatQuery gate
    // (FlashAttentionHelper.cpp:1338-1339) is FLOAT32||DOUBLE||HALF||BFLOAT16 -- wider than this
    // class's own javadoc above ("supportedType (FLOAT32/FLOAT64/HALF)"), which predates the GQA
    // BF16 admission and is stale for this kernel.
    //
    // Every K row within a batch/kvHead is set IDENTICAL across all seqKV positions, so every
    // kv position's raw logit ties exactly -- softmax weight is the exact uniform 1/seqKV,
    // independent of rounding. V rows are likewise identical at vMagnitude, so:
    //   - a correct, normalized accumulation reduces to exactly vMagnitude (weights sum to 1).
    //   - a buggy *unnormalized* accumulation (e.g. FlashNormalizeBeforePv regressed to "defer"
    //     for FLOAT32/BFLOAT16, whose own storage max sits right next to AccT=float's) sums
    //     seqKV * vMagnitude before any division -- deterministically exceeding dtype range.
    // FLOAT32/BFLOAT16 use vMagnitude=2.5e38 with seqKV=2 (2.5e38 is finite in both -- FLOAT32
    // max ~3.4028e38, BFLOAT16 max ~3.3895e38 -- but 2x it, 5.0e38, overflows both). HALF is a
    // control, not an overflow case: FlashNormalizeBeforePv<float16> being "false" (deferred) is
    // correct, so vMagnitude is pinned near HALF's own max (65504) with seqKV=8 -- an
    // unnormalized HALF-typed sum (240000) would itself overflow HALF, yet the real accumulator
    // is AccT=float, so the correct, expected result stays exactly vMagnitude with no regression.
    // ─────────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("Raw-bit overflow boundary, GQA decode, FLOAT32, vMagnitude=2.5e38 seqKV=2")
    public void testGqaDecodeOverflowBoundaryFloat32() {
        runGqaDecodeOverflow(DataType.FLOAT, 2.5e38, 2, "testGqaDecodeOverflowBoundaryFloat32");
    }

    @Test
    @DisplayName("Raw-bit overflow boundary, GQA decode, BFLOAT16, vMagnitude=2.5e38 seqKV=2")
    public void testGqaDecodeOverflowBoundaryBfloat16() {
        runGqaDecodeOverflow(DataType.BFLOAT16, 2.5e38, 2, "testGqaDecodeOverflowBoundaryBfloat16");
    }

    @Test
    @DisplayName("Gemma-4 global layer D=512 GQA decode (32Q/4KV, seqKV=1024, BFLOAT16 MultiQSplit)")
    public void testGqaDecodeHeadDim512Gemma4MultiQSplitBfloat16() {
        int batch = 1, numQHeads = 32, numKvHeads = 4, headDim = 512, seqKV = 1024;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        Random r = new Random(40512L);
        float[] qData = new float[batch * qHidden];
        float[] kData = new float[batch * seqKV * kvHidden];
        float[] vData = new float[batch * seqKV * kvHidden];
        for (int i = 0; i < qData.length; i++) qData[i] = (float) ((r.nextDouble() - 0.5) * 0.2);
        for (int i = 0; i < kData.length; i++) kData[i] = (float) ((r.nextDouble() - 0.5) * 0.2);
        for (int i = 0; i < vData.length; i++) vData[i] = (float) ((r.nextDouble() - 0.5) * 0.5);

        try (INDArray query = Nd4j.create(qData, new long[]{batch, 1, qHidden}).castTo(DataType.BFLOAT16);
             INDArray key = Nd4j.create(kData, new long[]{batch, seqKV, kvHidden}).castTo(DataType.BFLOAT16);
             INDArray value = Nd4j.create(vData, new long[]{batch, seqKV, kvHidden}).castTo(DataType.BFLOAT16)) {
            INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                    numQHeads, 0.0, false));
            INDArray attnOutput = result[0];
            assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());

            INDArray reference = computeReferenceGQA(query.castTo(DataType.FLOAT), key.castTo(DataType.FLOAT),
                    value.castTo(DataType.FLOAT), null, batch, numQHeads, numKvHeads, headDim, seqKV);
            float[] refFlat = reference.dup('c').data().asFloat();
            float[] gotFlat = attnOutput.castTo(DataType.FLOAT).dup('c').data().asFloat();
            assertEquals(refFlat.length, gotFlat.length);
            double maxErr = 0.0;
            for (int i = 0; i < refFlat.length; i++) {
                assertTrue(Float.isFinite(gotFlat[i]), "Non-finite output at element " + i);
                double err = Math.abs(refFlat[i] - gotFlat[i]);
                if (err > maxErr) maxErr = err;
                assertEquals(refFlat[i], gotFlat[i], 2e-2,
                        "D=512 MultiQSplit mismatch at element " + i + " (d=" + (i % headDim) + ")");
            }
            assertTrue(maxErr < 2e-2, "Unexpected max error on D=512 BF16 MultiQSplit: " + maxErr);
        }
    }

    @Test
    @DisplayName("Raw-bit overflow boundary control, GQA decode, HALF, vMagnitude=30000 seqKV=8")
    public void testGqaDecodeOverflowBoundaryHalfControl() {
        runGqaDecodeOverflow(DataType.HALF, 30000.0, 8, "testGqaDecodeOverflowBoundaryHalfControl");
    }

    /**
     * Fixed GQA decode shape (batch=1, numQHeads=4, numKvHeads=2, headDim=64 --
     * headsPerKvHead=2 &gt; 1, seqQ=1 -- the exact conditions FlashAttentionHelper.cpp:1606 and
     * :1623 both require), identical K rows per (batch, kvHead) across every seqKV position
     * (exact score ties, independent of Q), identical V rows at {@code vMagnitude}.
     */
    private void runGqaDecodeOverflow(DataType dtype, double vMagnitude, int seqKV, String label) {
        int batch = 1, numQHeads = 4, numKvHeads = 2, headDim = 64;
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;

        Random r = new Random(6001L);
        float[] qData = new float[batch * qHidden];
        for (int i = 0; i < qData.length; i++) qData[i] = (float) ((r.nextDouble() - 0.5) * 0.1);

        // One K row per kvHead, reused verbatim at every seqKV position -- guarantees exact
        // score ties for a given query row/head regardless of Q's actual values.
        float[][] kRow = new float[numKvHeads][headDim];
        for (float[] row : kRow) {
            for (int d = 0; d < headDim; d++) row[d] = (float) ((r.nextDouble() - 0.5) * 0.1);
        }
        float[] kData = new float[batch * seqKV * kvHidden];
        float[] vData = new float[batch * seqKV * kvHidden];
        for (int j = 0; j < seqKV; j++) {
            for (int kv = 0; kv < numKvHeads; kv++) {
                for (int d = 0; d < headDim; d++) {
                    int idx = (j * numKvHeads + kv) * headDim + d;
                    kData[idx] = kRow[kv][d];
                    vData[idx] = (float) vMagnitude;
                }
            }
        }

        INDArray query = Nd4j.create(qData, new long[]{batch, 1, qHidden}).castTo(dtype);
        INDArray key = Nd4j.create(kData, new long[]{batch, seqKV, kvHidden}).castTo(dtype);
        INDArray value = Nd4j.create(vData, new long[]{batch, seqKV, kvHidden}).castTo(dtype);

        INDArray[] result = Nd4j.exec(new OnnxMultiHeadAttention(query, key, value, null, null, null,
                numQHeads, 0.0, false));
        INDArray attnOutput = result[0];
        assertArrayEquals(new long[]{batch, 1, qHidden}, attnOutput.shape());

        // Oracle sanity: computeReferenceGQA normalizes before accumulating (expScores[k] /=
        // sumExp precedes the weighted-V loop), so with every K row (hence every weight) tied
        // and every V row identical, it must reduce to exactly the V magnitude as STORED in dtype
        // (BFLOAT16 rounds 2.5e38 to 2.4989e38). If this fails, the test's own construction is
        // broken, not the op under test.
        INDArray valueAsFloat = value.castTo(DataType.FLOAT);
        double storedMagnitude = valueAsFloat.getDouble(0);
        INDArray reference = computeReferenceGQA(query.castTo(DataType.FLOAT), key.castTo(DataType.FLOAT),
                valueAsFloat, null, batch, numQHeads, numKvHeads, headDim, seqKV);
        float[] refFlat = reference.dup('c').data().asFloat();
        for (float o : refFlat) {
            assertTrue(Float.isFinite(o), label + ": oracle itself is non-finite -- test construction bug");
            assertEquals(storedMagnitude, o, Math.max(1.0, Math.abs(storedMagnitude)) * 1e-6,
                    label + ": oracle (correctly normalized) should reduce tied identical-row V to the stored "
                            + dtype + " magnitude " + storedMagnitude + " (requested " + vMagnitude + ")");
        }

        float[] gotFlat = attnOutput.castTo(DataType.FLOAT).dup('c').data().asFloat();
        double tol = dtype == DataType.HALF ? 6e-3 : (dtype == DataType.BFLOAT16 ? 3e-2 : 1e-4);
        for (int i = 0; i < gotFlat.length; i++) {
            assertTrue(Float.isFinite(gotFlat[i]),
                    label + ": element " + i + " = " + gotFlat[i] + " (unnormalized/deferred P@V overflow -- "
                            + "FlashNormalizeBeforePv regression)");
            assertEquals(refFlat[i], gotFlat[i], tol * Math.max(1.0, Math.abs(refFlat[i])),
                    label + ": element " + i + " vs oracle");
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Reference implementation: manual GQA attention computation
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * Computes reference GQA attention output using explicit Java loops.
     * This is the ground truth — no CUDA kernel involved.
     *
     * Q: [batch, 1, qHidden] → reshape to [batch, 1, numQHeads, headDim]
     * K: [batch, seqKV, kvHidden] → reshape to [batch, seqKV, numKvHeads, headDim]
     * V: same as K
     *
     * For each query head h, the corresponding KV head is h / headsPerKvHead.
     * score[h, k] = Q[h, :] · K[kvHead, k, :] * scale
     * attn[h, :] = softmax(score + bias) @ V[kvHead, :, :]
     */
    private INDArray computeReferenceGQA(INDArray query, INDArray key, INDArray value,
                                          INDArray bias,
                                          int batch, int numQHeads, int numKvHeads,
                                          int headDim, int seqKV) {
        int qHidden = numQHeads * headDim;
        int kvHidden = numKvHeads * headDim;
        int headsPerKvHead = numQHeads / numKvHeads;
        float scale = (float) (1.0 / Math.sqrt(headDim));

        // Reshape to 4D: [batch, seq, heads, dim]
        INDArray qReshaped = query.reshape(batch, 1, numQHeads, headDim);
        INDArray kReshaped = key.reshape(batch, seqKV, numKvHeads, headDim);
        INDArray vReshaped = value.reshape(batch, seqKV, numKvHeads, headDim);

        // Output: [batch, 1, numQHeads, headDim]
        INDArray output = Nd4j.zeros(DataType.FLOAT, batch, 1, numQHeads, headDim);

        for (int b = 0; b < batch; b++) {
            for (int qHead = 0; qHead < numQHeads; qHead++) {
                int kvHead = qHead / headsPerKvHead;

                // Compute scores: Q[b, 0, qHead, :] · K[b, k, kvHead, :]^T for all k
                float[] scores = new float[seqKV];
                for (int k = 0; k < seqKV; k++) {
                    float dot = 0.0f;
                    for (int d = 0; d < headDim; d++) {
                        float q = qReshaped.getFloat(b, 0, qHead, d);
                        float kv = kReshaped.getFloat(b, k, kvHead, d);
                        dot += q * kv;
                    }
                    scores[k] = dot * scale;

                    // Add bias if present
                    if (bias != null) {
                        // Bias may be broadcast — handle common shapes
                        long[] biasShape = bias.shape();
                        float biasVal;
                        if (biasShape.length == 4) {
                            // [batch, heads, seqQ, seqKV] or broadcastable variant
                            int bIdx = (int) Math.min(b, biasShape[0] - 1);
                            int hIdx = (int) Math.min(qHead, biasShape[1] - 1);
                            int sIdx = (int) Math.min(0, biasShape[2] - 1);
                            int kIdx = (int) Math.min(k, biasShape[3] - 1);
                            biasVal = bias.getFloat(bIdx, hIdx, sIdx, kIdx);
                        } else {
                            biasVal = 0.0f;
                        }
                        scores[k] += biasVal;
                    }
                }

                // Softmax
                float maxScore = Float.NEGATIVE_INFINITY;
                for (float s : scores) maxScore = Math.max(maxScore, s);
                float sumExp = 0.0f;
                float[] expScores = new float[seqKV];
                for (int k = 0; k < seqKV; k++) {
                    expScores[k] = (float) Math.exp(scores[k] - maxScore);
                    sumExp += expScores[k];
                }
                for (int k = 0; k < seqKV; k++) {
                    expScores[k] /= sumExp;
                }

                // Weighted sum of V: attn_weights @ V
                for (int d = 0; d < headDim; d++) {
                    float acc = 0.0f;
                    for (int k = 0; k < seqKV; k++) {
                        acc += expScores[k] * vReshaped.getFloat(b, k, kvHead, d);
                    }
                    output.putScalar(new int[]{b, 0, qHead, d}, acc);
                }
            }
        }

        // Reshape back to [batch, 1, qHidden]
        return output.reshape(batch, 1, qHidden);
    }

    /**
     * Isolation for the Qwen3.5 K=1 MTP "SPEC RERUN NON-FINITE GUARD" NaN
     * (autoregressive_decode.cu: fillWindowMaskKernel / WINDOW_MASK_FILL).
     *
     * During a speculative-decode rerun after a partial (rejected-draft)
     * acceptance, the window substrate re-executes the SAME fixed-width
     * [batch, windowMax, numHeads, headDim] plan with activeWindow reduced
     * below the physical window width. Rows at or beyond activeWindow are
     * marked entirely masked (every KV column set to WINDOW_MASK_FILL =
     * -3.4028235e+38f, a FLOAT32 near-min value) rather than left partially
     * causal. dot_product_attention_v2 casts that additive bias down to the
     * query dtype (HALF here, matching Qwen3.5's FP16 attention compute)
     * before the fused GQA kernel ever sees it. -3.4028235e+38f overflows
     * HALF's finite range (max magnitude 65504) and becomes an actual IEEE
     * -Infinity, so the fully-masked row's own softmax reduces
     * globalMax=-Infinity and every in-range logit computes
     * (-Infinity) - (-Infinity) = NaN inside fusedGQAAttentionWithScores4DKernel.
     *
     * This test runs a physical 2-row window (row 0 = active/committed,
     * mirroring K=1 MTP's [pending, draft] layout) with row 1 fully masked
     * exactly as fillWindowMaskKernel produces it, in HALF precision with a
     * live KV cache. It asserts BOTH that row 0 (the row the NON-FINITE
     * GUARD inspects) stays finite AND that it is numerically IDENTICAL to
     * the same row computed with no second row present at all — row 0 must
     * be provably independent of whatever garbage row 1 produces.
     */
    @Test
    @DisplayName("GQA window - fully-masked inactive row must not poison the active row (HALF, WINDOW_MASK_FILL)")
    public void testFullyMaskedWindowRowDoesNotPoisonActiveRowHalfPrecision() {
        org.junit.jupiter.api.Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(),
                "requires CUDA native attention path");

        final int batch = 1;
        final int numQHeads = 8;
        final int numKvHeads = 2;
        final int headDim = 16;
        final int maxKvLength = 16;
        final int basePosition = 5;
        // The exact fill value autoregressive_decode.cu's fillWindowMaskKernel uses
        // for masked/inactive window positions (WINDOW_MASK_FILL).
        final float windowMaskFill = -3.4028235e+38f;

        Nd4j.getRandom().setSeed(778899L);
        INDArray queryWindow = Nd4j.rand(DataType.HALF, batch, 2, numQHeads, headDim)
                .subi(0.5).muli(0.1);
        INDArray keyWindow = Nd4j.rand(DataType.HALF, batch, 2, numKvHeads, headDim)
                .subi(0.5).muli(0.1);
        INDArray valueWindow = Nd4j.rand(DataType.HALF, batch, 2, numKvHeads, headDim)
                .subi(0.5).muli(0.1);
        INDArray initialKeyCache = Nd4j.rand(DataType.HALF, batch, maxKvLength, numKvHeads, headDim)
                .subi(0.5).muli(0.1);
        INDArray initialValueCache = Nd4j.rand(DataType.HALF, batch, maxKvLength, numKvHeads, headDim)
                .subi(0.5).muli(0.1);

        // Full 2-row window bias: row 0 causal up to basePosition, row 1 (the
        // rejected/inactive draft slot) marked ENTIRELY masked regardless of
        // column — exactly fillWindowMaskKernel's `w >= activeWindow` branch.
        float[] windowBiasData = new float[2 * maxKvLength];
        for (int k = 0; k < maxKvLength; k++) {
            windowBiasData[k] = k <= basePosition ? 0.0f : windowMaskFill;       // row 0
            windowBiasData[maxKvLength + k] = windowMaskFill;                    // row 1 (inactive)
        }
        INDArray windowBias = Nd4j.create(windowBiasData, new long[]{1, 1, 2, maxKvLength});

        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        INDArray windowKeyCache = initialKeyCache.dup();
        INDArray windowValueCache = initialValueCache.dup();
        INDArray windowOutput = Nd4j.exec(new DotProductAttentionV2(
                queryWindow, valueWindow, keyWindow,
                emptyQueryMask, emptyValueMask, windowKeyCache, windowValueCache,
                Nd4j.scalar(DataType.INT64, basePosition),
                windowBias, 0.0, 0.0, true, false))[0];

        INDArray row0 = windowOutput.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray row1 = windowOutput.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 2),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();

        assertFalse(row0.isNaN().any(),
                "active row 0 (the row the SPEC RERUN NON-FINITE GUARD inspects) must stay finite; got "
                        + row0.dup().castTo(DataType.FLOAT));
        assertFalse(row0.isInfinite().any(), "active row 0 must not be infinite; got "
                + row0.dup().castTo(DataType.FLOAT));

        // Reference: row 0 alone, no second (inactive) row in the physical
        // window at all. If row 0 is truly independent of row 1's masked
        // computation, this must match the windowed row 0 EXACTLY.
        INDArray soloQuery = queryWindow.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray soloKey = keyWindow.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        INDArray soloValue = valueWindow.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 1),
                NDArrayIndex.all(), NDArrayIndex.all()).dup();
        float[] soloBiasData = new float[maxKvLength];
        for (int k = 0; k < maxKvLength; k++) soloBiasData[k] = k <= basePosition ? 0.0f : windowMaskFill;
        INDArray soloBias = Nd4j.create(soloBiasData, new long[]{1, 1, 1, maxKvLength});
        INDArray soloKeyCache = initialKeyCache.dup();
        INDArray soloValueCache = initialValueCache.dup();
        INDArray soloOutput = Nd4j.exec(new DotProductAttentionV2(
                soloQuery, soloValue, soloKey,
                emptyQueryMask, emptyValueMask, soloKeyCache, soloValueCache,
                Nd4j.scalar(DataType.INT64, basePosition),
                soloBias, 0.0, 0.0, true, false))[0];

        double maxDiff = soloOutput.castTo(DataType.FLOAT).sub(row0.castTo(DataType.FLOAT))
                .amaxNumber().doubleValue();
        assertEquals(0.0, maxDiff, 0.0,
                "row 0 must be numerically independent of the fully-masked row 1: maxDiff=" + maxDiff);

        // Row 1 (the discarded/inactive row) is never committed, but it must
        // still not manufacture NaN/Inf — a masked-empty softmax row has a
        // well-defined (harmless) finite result, not NaN.
        assertFalse(row1.isNaN().any(), "inactive row 1 must not produce NaN even though it is fully masked; got "
                + row1.dup().castTo(DataType.FLOAT));
        assertFalse(row1.isInfinite().any(), "inactive row 1 must not produce Infinity; got "
                + row1.dup().castTo(DataType.FLOAT));
    }

    @Test
    @DisplayName("GQA multi-Q split-KV - totalQ 36..64 (kMaxSlots 3 and 4) matches chained scalar evaluation")
    public void testGqaMultiQSplitHighTotalQMatchesChainedScalar() {
        // Exercises fusedGQADecodeMultiQSplitKernel for totalQ = headsPerKvHead * seqQ in (32, 64]:
        // - Qwen3.8-27B geometry (24 Q / 4 KV, headDim=256, G=6) at seqQ=6,7,8 => totalQ=36,42,48 (kMaxSlots=3)
        // - G=8 geometry (32 Q / 4 KV, headDim=128 and 256) at seqQ=7,8 => totalQ=56,64 (kMaxSlots=4)
        // Both pure causal (no bias) and shared-head additive bias paths are verified.
        int[][] cases = new int[][]{
                // {numQHeads, numKvHeads, headDim, window, maxKvLength, basePosition, withBias}
                {24, 4, 256, 5, 640, 512, 1},  // totalQ=30 (Qwen3.8-27B K=4, kMaxSlots=2), shared-head bias
                {24, 4, 256, 6, 640, 512, 0},  // totalQ=36 (partial kMaxSlots=3), pure causal
                {24, 4, 256, 7, 640, 512, 1},  // totalQ=42 (partial kMaxSlots=3), shared-head bias
                {24, 4, 256, 8, 640, 512, 0},  // totalQ=48 (full kMaxSlots=3), pure causal
                {32, 4, 128, 7, 640, 512, 1},  // totalQ=56 (partial kMaxSlots=4), headDim=128, bias
                {32, 4, 256, 8, 640, 512, 0},  // totalQ=64 (full kMaxSlots=4), headDim=256, pure causal
        };
        DataType[] dtypes = new DataType[]{DataType.FLOAT, DataType.BFLOAT16};
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        for (DataType dt : dtypes) {
            double tol = dt == DataType.FLOAT ? 1e-4 : 2e-2;
            for (int cIdx = 0; cIdx < cases.length; cIdx++) {
                int numQHeads = cases[cIdx][0];
                int numKvHeads = cases[cIdx][1];
                int headDim = cases[cIdx][2];
                int window = cases[cIdx][3];
                int maxKvLength = cases[cIdx][4];
                int basePosition = cases[cIdx][5];
                boolean withBias = cases[cIdx][6] != 0;

                Nd4j.getRandom().setSeed(20261220L + cIdx * 31L + (dt == DataType.BFLOAT16 ? 7L : 0L));
                INDArray queryWindow = Nd4j.randn(DataType.FLOAT, 1, window, numQHeads, headDim)
                        .muli(0.15).castTo(dt);
                INDArray keyWindow = Nd4j.randn(DataType.FLOAT, 1, window, numKvHeads, headDim)
                        .muli(0.15).castTo(dt);
                INDArray valueWindow = Nd4j.randn(DataType.FLOAT, 1, window, numKvHeads, headDim)
                        .muli(0.15).castTo(dt);
                INDArray initialKeyCache = Nd4j.randn(DataType.FLOAT, 1, maxKvLength, numKvHeads, headDim)
                        .muli(0.15).castTo(dt);
                INDArray initialValueCache = Nd4j.randn(DataType.FLOAT, 1, maxKvLength, numKvHeads, headDim)
                        .muli(0.15).castTo(dt);

                INDArray windowKeyCache = initialKeyCache.dup();
                INDArray windowValueCache = initialValueCache.dup();
                INDArray scalarKeyCache = initialKeyCache.dup();
                INDArray scalarValueCache = initialValueCache.dup();

                INDArray windowBias = null;
                if (withBias) {
                    float[] biasData = new float[window * maxKvLength];
                    for (int q = 0; q < window; q++) {
                        for (int k = 0; k < maxKvLength; k++) {
                            biasData[q * maxKvLength + k] = k <= basePosition + q ? 0.0f : -1.0e9f;
                        }
                    }
                    windowBias = Nd4j.create(biasData, new long[]{1, 1, window, maxKvLength});
                }

                INDArray windowOutput = Nd4j.exec(new DotProductAttentionV2(
                        queryWindow, valueWindow, keyWindow,
                        emptyQueryMask, emptyValueMask, windowKeyCache, windowValueCache,
                        Nd4j.scalar(DataType.INT64, basePosition),
                        windowBias, 0.0, 0.0, !withBias, false))[0];

                assertFalse(windowOutput.isNaN().any(), "NaN in multi-Q output for case " + cIdx + " dt=" + dt);
                assertFalse(windowOutput.isInfinite().any(), "Inf in multi-Q output for case " + cIdx + " dt=" + dt);

                for (int q = 0; q < window; q++) {
                    INDArray queryScalar = queryWindow.get(
                            NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup();
                    INDArray keyScalar = keyWindow.get(
                            NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup();
                    INDArray valueScalar = valueWindow.get(
                            NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup();
                    INDArray scalarBias = null;
                    if (withBias) {
                        float[] scalarBiasData = new float[maxKvLength];
                        for (int k = 0; k < maxKvLength; k++) {
                            scalarBiasData[k] = k <= basePosition + q ? 0.0f : -1.0e9f;
                        }
                        scalarBias = Nd4j.create(scalarBiasData, new long[]{1, 1, 1, maxKvLength});
                    }
                    INDArray scalarOutput = Nd4j.exec(new DotProductAttentionV2(
                            queryScalar, valueScalar, keyScalar,
                            emptyQueryMask, emptyValueMask, scalarKeyCache, scalarValueCache,
                            Nd4j.scalar(DataType.INT64, basePosition + q),
                            scalarBias, 0.0, 0.0, !withBias, false))[0];
                    INDArray windowRow = windowOutput.get(
                            NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                            NDArrayIndex.all(), NDArrayIndex.all()).dup();

                    double maxDiff = scalarOutput.castTo(DataType.FLOAT)
                            .sub(windowRow.castTo(DataType.FLOAT))
                            .amaxNumber().doubleValue();
                    assertTrue(maxDiff <= tol,
                            "Case " + cIdx + " (" + dt + ", Q=" + numQHeads + ", KV=" + numKvHeads
                                    + ", D=" + headDim + ", W=" + window + ", bias=" + withBias
                                    + ") row " + q + " maxDiff=" + maxDiff + " > " + tol);
                }
            }
        }
    }

    @Test
    @DisplayName("GQA seqQ=1 high G*vCols (24 Q / 4 KV, headDim=256) matches manual FP32 reference")
    public void testGqaSeq1HighGroupVColsMatchesReference() {
        // Exercises the seqQ=1 GQA-grouped MultiQ Split-KV route (G=6, headDim=256 => G*vCols=48 > 32,
        // used by Qwen3.8-27B MTP draft and K=0 decode) against an independent manual FP32 reference.
        int numQHeads = 24;
        int numKvHeads = 4;
        int headDim = 256;
        int maxKvLength = 640;
        int basePosition = 512;
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        for (DataType dt : new DataType[]{DataType.FLOAT, DataType.BFLOAT16}) {
            double tol = dt == DataType.FLOAT ? 1e-4 : 2e-2;
            for (boolean withBias : new boolean[]{false, true}) {
                Nd4j.getRandom().setSeed(20261221L + (dt == DataType.BFLOAT16 ? 13L : 0L) + (withBias ? 1L : 0L));
                INDArray query = Nd4j.randn(DataType.FLOAT, 1, 1, numQHeads, headDim).muli(0.15).castTo(dt);
                INDArray curKey = Nd4j.randn(DataType.FLOAT, 1, 1, numKvHeads, headDim).muli(0.15).castTo(dt);
                INDArray curVal = Nd4j.randn(DataType.FLOAT, 1, 1, numKvHeads, headDim).muli(0.15).castTo(dt);
                INDArray keyCache = Nd4j.randn(DataType.FLOAT, 1, maxKvLength, numKvHeads, headDim).muli(0.15).castTo(dt);
                INDArray valCache = Nd4j.randn(DataType.FLOAT, 1, maxKvLength, numKvHeads, headDim).muli(0.15).castTo(dt);

                INDArray bias = null;
                if (withBias) {
                    float[] biasData = new float[maxKvLength];
                    for (int k = 0; k < maxKvLength; k++) {
                        biasData[k] = k <= basePosition ? 0.0f : -1.0e9f;
                    }
                    bias = Nd4j.create(biasData, new long[]{1, 1, 1, maxKvLength});
                }

                INDArray actual = Nd4j.exec(new DotProductAttentionV2(
                        query, curVal, curKey,
                        emptyQueryMask, emptyValueMask, keyCache, valCache,
                        Nd4j.scalar(DataType.INT64, basePosition),
                        bias, 0.0, 0.0, !withBias, false))[0];

                assertFalse(actual.isNaN().any(), "NaN in seqQ=1 output dt=" + dt + " bias=" + withBias);
                assertFalse(actual.isInfinite().any(), "Inf in seqQ=1 output dt=" + dt + " bias=" + withBias);

                int validLen = basePosition + 1;
                INDArray refQ = query.castTo(DataType.FLOAT).reshape(1, 1, numQHeads * headDim);
                INDArray refK = keyCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen),
                        NDArrayIndex.all(), NDArrayIndex.all()).dup().castTo(DataType.FLOAT)
                        .reshape(1, validLen, numKvHeads * headDim);
                INDArray refV = valCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen),
                        NDArrayIndex.all(), NDArrayIndex.all()).dup().castTo(DataType.FLOAT)
                        .reshape(1, validLen, numKvHeads * headDim);
                INDArray expected = computeReferenceGQA(refQ, refK, refV, null,
                        1, numQHeads, numKvHeads, headDim, validLen)
                        .reshape(1, 1, numQHeads, headDim);

                double maxDiff = actual.castTo(DataType.FLOAT).sub(expected).amaxNumber().doubleValue();
                assertTrue(maxDiff <= tol,
                        "seqQ=1 G=6 D=256 (" + dt + ", bias=" + withBias + ") maxDiff=" + maxDiff + " > " + tol);
            }
        }
    }

    @Test
    @DisplayName("Round 168: EXAONE-32B M=4 DSplit D128Q32 (40Q/8KV, totalQ=20) & EXAONE-7.8B GqaSplit 4-row burst (32Q/8KV, FP16) parity")
    public void testRound168ExaoneD128Q32AndGqaSplitBurst4Parity() {
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        // 1. EXAONE-3.5-32B DRAFT K=3 verify shape: 40 Q heads, 8 KV heads (G=5), seqQ=4 (totalQ=20 in 17..32), D=128, BF16
        {
            int numQHeads = 40, numKvHeads = 8, headDim = 128, seqQ = 4, maxKv = 2048, basePos = 1536;
            Nd4j.getRandom().setSeed(168001L);
            INDArray query = Nd4j.randn(DataType.FLOAT, 1, seqQ, numQHeads, headDim).muli(0.15).castTo(DataType.BFLOAT16);
            INDArray curKey = Nd4j.randn(DataType.FLOAT, 1, seqQ, numKvHeads, headDim).muli(0.15).castTo(DataType.BFLOAT16);
            INDArray curVal = Nd4j.randn(DataType.FLOAT, 1, seqQ, numKvHeads, headDim).muli(0.15).castTo(DataType.BFLOAT16);
            INDArray keyCache = Nd4j.randn(DataType.FLOAT, 1, maxKv, numKvHeads, headDim).muli(0.15).castTo(DataType.BFLOAT16);
            INDArray valCache = Nd4j.randn(DataType.FLOAT, 1, maxKv, numKvHeads, headDim).muli(0.15).castTo(DataType.BFLOAT16);

            INDArray actual = Nd4j.exec(new DotProductAttentionV2(
                    query, curVal, curKey,
                    emptyQueryMask, emptyValueMask, keyCache, valCache,
                    Nd4j.scalar(DataType.INT64, basePos),
                    null, 0.0, 0.0, true, false))[0];
            assertFalse(actual.isNaN().any(), "NaN in Round 168 D128Q32 output");
            assertFalse(actual.isInfinite().any(), "Inf in Round 168 D128Q32 output");

            // Check every query row q in [0, seqQ) against manual FP32 reference
            INDArray kFull = keyCache.castTo(DataType.FLOAT);
            INDArray vFull = valCache.castTo(DataType.FLOAT);
            INDArray kCurF = curKey.castTo(DataType.FLOAT);
            INDArray vCurF = curVal.castTo(DataType.FLOAT);
            for (int q = 0; q < seqQ; q++) {
                kFull.get(NDArrayIndex.point(0), NDArrayIndex.point(basePos + q), NDArrayIndex.all(), NDArrayIndex.all())
                        .assign(kCurF.get(NDArrayIndex.point(0), NDArrayIndex.point(q), NDArrayIndex.all(), NDArrayIndex.all()));
                vFull.get(NDArrayIndex.point(0), NDArrayIndex.point(basePos + q), NDArrayIndex.all(), NDArrayIndex.all())
                        .assign(vCurF.get(NDArrayIndex.point(0), NDArrayIndex.point(q), NDArrayIndex.all(), NDArrayIndex.all()));
            }
            for (int q = 0; q < seqQ; q++) {
                int validLen = basePos + q + 1;
                INDArray refQ = query.get(NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                        NDArrayIndex.all(), NDArrayIndex.all()).dup().castTo(DataType.FLOAT)
                        .reshape(1, 1, numQHeads * headDim);
                INDArray refK = kFull.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen),
                        NDArrayIndex.all(), NDArrayIndex.all()).dup().reshape(1, validLen, numKvHeads * headDim);
                INDArray refV = vFull.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen),
                        NDArrayIndex.all(), NDArrayIndex.all()).dup().reshape(1, validLen, numKvHeads * headDim);
                INDArray expRow = computeReferenceGQA(refQ, refK, refV, null, 1, numQHeads, numKvHeads, headDim, validLen)
                        .reshape(1, 1, numQHeads, headDim);
                INDArray gotRow = actual.get(NDArrayIndex.all(), NDArrayIndex.interval(q, q + 1),
                        NDArrayIndex.all(), NDArrayIndex.all()).dup().castTo(DataType.FLOAT);
                double maxDiff = gotRow.sub(expRow).amaxNumber().doubleValue();
                assertTrue(maxDiff <= 2e-2, "Round 168 D128Q32 q=" + q + " maxDiff=" + maxDiff);
            }
        }

        // 2. EXAONE-3.5-7.8B draft shape: 32 Q heads, 8 KV heads (G=4), seqQ=1, D=128, FP32 Q + FP16 KV, long seqKV=5424
        {
            int numQHeads = 32, numKvHeads = 8, headDim = 128, maxKv = 6144, basePos = 5423;
            Nd4j.getRandom().setSeed(168002L);
            INDArray query = Nd4j.randn(DataType.FLOAT, 1, 1, numQHeads, headDim).muli(0.15);
            INDArray curKey = Nd4j.randn(DataType.FLOAT, 1, 1, numKvHeads, headDim).muli(0.15);
            INDArray curVal = Nd4j.randn(DataType.FLOAT, 1, 1, numKvHeads, headDim).muli(0.15);
            INDArray keyCache = Nd4j.randn(DataType.FLOAT, 1, maxKv, numKvHeads, headDim).muli(0.15).castTo(DataType.HALF);
            INDArray valCache = Nd4j.randn(DataType.FLOAT, 1, maxKv, numKvHeads, headDim).muli(0.15).castTo(DataType.HALF);

            INDArray actual = Nd4j.exec(new DotProductAttentionV2(
                    query, curVal, curKey,
                    emptyQueryMask, emptyValueMask, keyCache, valCache,
                    Nd4j.scalar(DataType.INT64, basePos),
                    null, 0.0, 0.0, true, false))[0];
            assertFalse(actual.isNaN().any(), "NaN in Round 168 GqaSplit burst4 output");
            assertFalse(actual.isInfinite().any(), "Inf in Round 168 GqaSplit burst4 output");

            int validLen = basePos + 1;
            INDArray refK = keyCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup().castTo(DataType.FLOAT);
            INDArray refV = valCache.get(NDArrayIndex.all(), NDArrayIndex.interval(0, validLen),
                    NDArrayIndex.all(), NDArrayIndex.all()).dup().castTo(DataType.FLOAT);
            refK.get(NDArrayIndex.point(0), NDArrayIndex.point(basePos), NDArrayIndex.all(), NDArrayIndex.all())
                    .assign(curKey.castTo(DataType.HALF).castTo(DataType.FLOAT).get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all()));
            refV.get(NDArrayIndex.point(0), NDArrayIndex.point(basePos), NDArrayIndex.all(), NDArrayIndex.all())
                    .assign(curVal.castTo(DataType.HALF).castTo(DataType.FLOAT).get(NDArrayIndex.point(0), NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all()));
            INDArray expected = computeReferenceGQA(
                    query.reshape(1, 1, numQHeads * headDim),
                    refK.reshape(1, validLen, numKvHeads * headDim),
                    refV.reshape(1, validLen, numKvHeads * headDim),
                    null, 1, numQHeads, numKvHeads, headDim, validLen).reshape(1, 1, numQHeads, headDim);
            double maxDiff = actual.castTo(DataType.FLOAT).sub(expected).amaxNumber().doubleValue();
            assertTrue(maxDiff <= 2e-3, "Round 168 GqaSplit burst4 maxDiff=" + maxDiff);
        }
    }

    @Test
    @DisplayName("Captured GQA decode CUDA graph survives subsequent Split-KV scratch growth on same thread")
    public void testCapturedGqaDecodeGraphSurvivesSplitScratchGrowth() {
        // Reproduces Gemma-4 31B SwayBench Turn-2 CUDA 700 IMA:
        // 1. Capture a seqQ=1 GQA decode CUDA graph (G=2, headDim=256, HALF) that bakes
        //    ensureGqaSplitScratch's thread-local device scratch pointer into
        //    fusedGQADecodeGqaSplitKernel.
        // 2. Run larger non-capturing multi-Q Split-KV calls on the same thread that force
        //    ensureGqaSplitScratch to grow past its initial 2 MiB allocation and retire the
        //    prior pointer.
        // 3. Replay the captured decode CUDA graph and verify no illegal memory access and
        //    numerically exact parity with eager execution.
        int batch = 1;
        int numQHeads = 32;
        int numKvHeads = 16;
        int headDim = 256;
        int maxKvLength = 1024;
        int basePosition = 514;

        Nd4j.getRandom().setSeed(20270102L);
        INDArray query = Nd4j.randn(DataType.FLOAT, batch, 1, numQHeads, headDim).muli(0.15).castTo(DataType.HALF);
        INDArray curKey = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.15).castTo(DataType.HALF);
        INDArray curVal = Nd4j.randn(DataType.FLOAT, batch, 1, numKvHeads, headDim).muli(0.15).castTo(DataType.HALF);
        INDArray keyCache = Nd4j.randn(DataType.FLOAT, batch, maxKvLength, numKvHeads, headDim).muli(0.15).castTo(DataType.HALF);
        INDArray valCache = Nd4j.randn(DataType.FLOAT, batch, maxKvLength, numKvHeads, headDim).muli(0.15).castTo(DataType.HALF);
        INDArray cachePosition = Nd4j.scalar(DataType.INT64, basePosition);
        INDArray emptyQueryMask = Nd4j.empty(DataType.FLOAT);
        INDArray emptyValueMask = Nd4j.empty(DataType.FLOAT);

        String previousDspProperty = System.getProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        SameDiff sd = SameDiff.create();
        try {
            System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
            InferenceSession.setDynamicShapePlanEnabled(true);

            SDVariable qVar = sd.placeHolder("query", DataType.HALF, batch, 1, numQHeads, headDim);
            SDVariable kVar = sd.placeHolder("cur_key", DataType.HALF, batch, 1, numKvHeads, headDim);
            SDVariable vVar = sd.placeHolder("cur_val", DataType.HALF, batch, 1, numKvHeads, headDim);
            SDVariable kCacheVar = sd.placeHolder("k_cache", DataType.HALF, batch, maxKvLength, numKvHeads, headDim);
            SDVariable vCacheVar = sd.placeHolder("v_cache", DataType.HALF, batch, maxKvLength, numKvHeads, headDim);
            SDVariable posVar = sd.placeHolder("cache_pos", DataType.INT64);
            SDVariable qMaskVar = sd.placeHolder("q_mask", DataType.FLOAT, 0);
            SDVariable vMaskVar = sd.placeHolder("v_mask", DataType.FLOAT, 0);

            SDVariable[] dpaOut = new DotProductAttentionV2(
                    sd, qVar, vVar, kVar, qMaskVar, vMaskVar, kCacheVar, vCacheVar, posVar,
                    null, 0.0, 0.0, true, false).outputVariables();
            String outName = dpaOut[0].name();

            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("query", query);
            inputs.put("cur_key", curKey);
            inputs.put("cur_val", curVal);
            inputs.put("k_cache", keyCache);
            inputs.put("v_cache", valCache);
            inputs.put("cache_pos", cachePosition);
            inputs.put("q_mask", emptyQueryMask);
            inputs.put("v_mask", emptyValueMask);

            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            // Step 1: Warm up and capture the seqQ=1 decode CUDA graph (reaches REPLAYING).
            INDArray capturedBaseline = null;
            for (int step = 0; step < 6; step++) {
                Map<String, INDArray> out = sd.output(inputs, outName);
                capturedBaseline = out.get(outName).dup();
                assertFalse(capturedBaseline.isNaN().any(), "NaN during decode warmup/capture step " + step);
            }

            // Step 2: Force ensureGqaSplitScratch growth on the SAME thread (non-capturing)
            // across multiple larger multi-Q Split-KV shapes (> 2 MiB, > 8 MiB).
            int[][] growShapes = new int[][]{
                    {1, 4, 32, 16, 256, 2048, 1536},
                    {1, 8, 32, 16, 256, 2048, 1536},
                    {2, 8, 32, 16, 256, 2048, 1536},
            };
            for (int[] s : growShapes) {
                INDArray gq = Nd4j.randn(DataType.FLOAT, s[0], s[1], s[2], s[4]).muli(0.1).castTo(DataType.HALF);
                INDArray gk = Nd4j.randn(DataType.FLOAT, s[0], s[1], s[3], s[4]).muli(0.1).castTo(DataType.HALF);
                INDArray gv = Nd4j.randn(DataType.FLOAT, s[0], s[1], s[3], s[4]).muli(0.1).castTo(DataType.HALF);
                INDArray gkc = Nd4j.randn(DataType.FLOAT, s[0], s[5], s[3], s[4]).muli(0.1).castTo(DataType.HALF);
                INDArray gvc = Nd4j.randn(DataType.FLOAT, s[0], s[5], s[3], s[4]).muli(0.1).castTo(DataType.HALF);
                INDArray gOut = Nd4j.exec(new DotProductAttentionV2(
                        gq, gv, gk, emptyQueryMask, emptyValueMask, gkc, gvc,
                        Nd4j.scalar(DataType.INT64, s[6]), null, 0.0, 0.0, true, false))[0];
                assertFalse(gOut.isNaN().any(), "NaN in scratch-growth multi-Q call");
            }

            // Step 3: Replay the ALREADY-CAPTURED seqQ=1 decode CUDA graph.
            // Without capture-refcounted scratch retirement, this writes to a freed device
            // pointer and fails with cudaErrorIllegalAddress (err=700).
            INDArray eagerRef = Nd4j.exec(new DotProductAttentionV2(
                    query, curVal, curKey, emptyQueryMask, emptyValueMask,
                    keyCache.dup(), valCache.dup(), cachePosition, null, 0.0, 0.0, true, false))[0];
            for (int replay = 0; replay < 5; replay++) {
                Map<String, INDArray> out = sd.output(inputs, outName);
                INDArray actual = out.get(outName);
                assertNotNull(actual, "Missing replayed output at replay " + replay);
                assertFalse(actual.isNaN().any(), "NaN on replay " + replay);
                assertFalse(actual.isInfinite().any(), "Inf on replay " + replay);
                double maxDiff = actual.castTo(DataType.FLOAT)
                        .sub(eagerRef.castTo(DataType.FLOAT)).amaxNumber().doubleValue();
                assertTrue(maxDiff <= 1e-2,
                        "Post-growth captured GQA replay " + replay + " diverged from eager: maxDiff=" + maxDiff);
            }
        } finally {
            sd.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
            if (previousDspProperty == null) {
                System.clearProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED);
            } else {
                System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, previousDspProperty);
            }
        }
    }
}
