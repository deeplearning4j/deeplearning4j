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

package org.eclipse.deeplearning4j.llm.generation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import org.eclipse.deeplearning4j.llm.generation.sampling.SamplerUtils;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

@NativeTag
@Tag(TagNames.SAMEDIFF)
public class SamplerUtilsTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgmax(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, 3.0f, 2.0f, 0.5f});
        int idx = SamplerUtils.argmax(logits);
        assertEquals(1, idx);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testArgmaxBatch(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[][]{
                {1.0f, 3.0f, 2.0f},
                {5.0f, 1.0f, 2.0f}
        });
        int[] result = SamplerUtils.argmaxBatch(logits);
        assertEquals(2, result.length);
        assertEquals(1, result[0]);
        assertEquals(0, result[1]);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSoftmaxSumsToOne(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, 2.0f, 3.0f, 4.0f});
        INDArray probs = SamplerUtils.softmax(logits);

        double sum = probs.sumNumber().doubleValue();
        assertEquals(1.0, sum, 1e-5);

        for (int i = 0; i < 4; i++) {
            assertTrue(probs.getFloat(i) > 0);
        }

        assertEquals(3, SamplerUtils.argmax(probs));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSoftmax2D(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[][]{{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
        INDArray probs = SamplerUtils.softmax(logits);

        assertEquals(2, probs.rank());
        assertEquals(1.0, probs.getRow(0).sumNumber().doubleValue(), 1e-5);
        assertEquals(1.0, probs.getRow(1).sumNumber().doubleValue(), 1e-5);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKFilter(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, 5.0f, 3.0f, 2.0f, 4.0f});
        INDArray filtered = SamplerUtils.topKFilter(logits, 2);

        int nonInfCount = 0;
        for (int i = 0; i < 5; i++) {
            float val = filtered.getFloat(i);
            if (!Float.isInfinite(val)) {
                nonInfCount++;
            }
        }
        assertEquals(2, nonInfCount);
        assertEquals(5.0f, filtered.getFloat(1), 1e-6);
        assertEquals(4.0f, filtered.getFloat(4), 1e-6);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKFilterDisabled(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, 2.0f, 3.0f});
        INDArray filtered = SamplerUtils.topKFilter(logits, 0);
        assertSame(logits, filtered);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNativeSeedPositiveAndReproducible(Nd4jBackend backend) {
        // Temperature is no longer a host divide: the host decode chain hands the raw row to the
        // native token_sample, seeded from the caller's Random. The seed must be strictly
        // positive (seed <= 0 asks the native sampler for a wall-clock stream) and a function of
        // the Random state alone.
        Random a = new Random(7);
        Random b = new Random(7);
        for (int i = 0; i < 1000; i++) {
            long seedA = SamplerUtils.nativeSeed(a);
            assertTrue(seedA > 0, "native seed must be positive, got " + seedA);
            assertEquals(seedA, SamplerUtils.nativeSeed(b));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testSampleCandidatesBatchSeeded(Nd4jBackend backend) {
        // One token_sample launch for a [B, V] batch; same seed -> same tokens, every id in range.
        INDArray logits = Nd4j.createFromArray(new float[][]{
                {1.0f, 3.0f, 2.0f, 0.5f},
                {5.0f, 1.0f, 2.0f, -1.0f}
        });
        int[] first = SamplerUtils.sampleCandidates(logits, 0.7, 0, 0.0, 99L, "SamplerUtilsTest", 0);
        int[] second = SamplerUtils.sampleCandidates(logits, 0.7, 0, 0.0, 99L, "SamplerUtilsTest", 0);
        assertArrayEquals(first, second);
        assertEquals(2, first.length);
        for (int token : first) {
            assertTrue(token >= 0 && token < 4, "token out of range: " + token);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testIsValidDistribution(Nd4jBackend backend) {
        INDArray valid = Nd4j.createFromArray(new float[]{0.25f, 0.25f, 0.25f, 0.25f});
        assertTrue(SamplerUtils.isValidDistribution(valid, 1e-5));

        INDArray invalid = Nd4j.createFromArray(new float[]{0.5f, 0.5f, 0.5f});
        assertFalse(SamplerUtils.isValidDistribution(invalid, 1e-5));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testEntropy(Nd4jBackend backend) {
        INDArray uniform = Nd4j.createFromArray(new float[]{0.25f, 0.25f, 0.25f, 0.25f});
        double uniformEntropy = SamplerUtils.entropy(uniform);

        INDArray peaked = Nd4j.createFromArray(new float[]{0.97f, 0.01f, 0.01f, 0.01f});
        double peakedEntropy = SamplerUtils.entropy(peaked);

        assertTrue(uniformEntropy > peakedEntropy);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRepetitionPenalty(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
        int[] generated = {1, 3};
        INDArray penalized = SamplerUtils.applyRepetitionPenalty(logits, generated, 2.0);

        assertEquals(1.0f, penalized.getFloat(0), 1e-6);
        assertEquals(1.0f, penalized.getFloat(1), 1e-6); // 2.0 / 2.0
        assertEquals(3.0f, penalized.getFloat(2), 1e-6);
        assertEquals(2.0f, penalized.getFloat(3), 1e-6); // 4.0 / 2.0
        assertEquals(5.0f, penalized.getFloat(4), 1e-6);
        // The device op writes a new array; the caller's logits are never modified.
        assertArrayEquals(new float[]{1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, logits.toFloatVector(), 0.0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTokenPenaltiesDeviceHistoryMatchesIntHistory(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, -2.0f, 3.0f, 4.0f, 5.0f});
        // Repeats count (frequency), ids outside [0, V) - a -1 pad and V - never count.
        int[] history = {1, 3, 3, -1, 5, 1, 1};
        INDArray viaInts = SamplerUtils.applyTokenPenalties(logits, history, 1.5, 0.25, 0.5);
        // [1, L] INT32, the shape of a decode loop's input_ids, shared by the single row.
        INDArray deviceHistory = Nd4j.createFromArray(history).reshape(1, history.length);
        INDArray viaDevice = SamplerUtils.applyTokenPenalties(logits, deviceHistory, 1.5, 0.25, 0.5);

        // id 1 (count 3): -2 * 1.5 = -3, - 3 * 0.25 - 0.5 = -4.25
        // id 3 (count 2):  4 / 1.5 = 2.6666667, - 2 * 0.25 - 0.5 = 1.6666667
        float[] expected = {1.0f, -4.25f, 3.0f, 4.0f / 1.5f - 0.5f - 0.5f, 5.0f};
        assertArrayEquals(expected, viaInts.toFloatVector(), 1e-6f);
        assertArrayEquals(viaInts.toFloatVector(), viaDevice.toFloatVector(), 0.0f);
        assertArrayEquals(new float[]{1.0f, -2.0f, 3.0f, 4.0f, 5.0f}, logits.toFloatVector(), 0.0f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testIntHistoryPenalizesOnlyTheFirstRow(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[][]{
                {1.0f, 2.0f, 3.0f},
                {4.0f, 5.0f, 6.0f}});
        INDArray penalized = SamplerUtils.applyRepetitionPenalty(logits, new int[]{0, 2}, 2.0);
        assertArrayEquals(new float[]{0.5f, 2.0f, 1.5f}, penalized.getRow(0).toFloatVector(), 1e-6f);
        assertArrayEquals(new float[]{4.0f, 5.0f, 6.0f}, penalized.getRow(1).toFloatVector(), 0.0f);
        assertArrayEquals(new float[]{1.0f, 2.0f, 3.0f}, logits.getRow(0).toFloatVector(), 0.0f);

        // The device-history form penalizes EVERY row (a [L] history is shared by all rows).
        INDArray everyRow = SamplerUtils.applyTokenPenalties(logits, Nd4j.createFromArray(new int[]{0, 2}),
                2.0, 0.0, 0.0);
        assertArrayEquals(new float[]{0.5f, 2.0f, 1.5f}, everyRow.getRow(0).toFloatVector(), 1e-6f);
        assertArrayEquals(new float[]{2.0f, 5.0f, 3.0f}, everyRow.getRow(1).toFloatVector(), 1e-6f);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testMultinomialSampleDeterministic(Nd4jBackend backend) {
        INDArray probs = Nd4j.createFromArray(new float[]{0.001f, 0.001f, 0.997f, 0.001f});
        Random random = new Random(42);

        int count2 = 0;
        for (int i = 0; i < 100; i++) {
            if (SamplerUtils.multinomialSample(probs, random) == 2) {
                count2++;
            }
        }
        assertTrue(count2 > 90, "Expected most samples at index 2, got " + count2);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testLogSoftmax(Nd4jBackend backend) {
        INDArray logits = Nd4j.createFromArray(new float[]{1.0f, 2.0f, 3.0f});
        INDArray logProbs = SamplerUtils.logSoftmax(logits);

        assertTrue(logProbs.maxNumber().doubleValue() <= 0);

        INDArray expLogProbs = Nd4j.math().exp(logProbs);
        INDArray softmax = SamplerUtils.softmax(logits);

        for (int i = 0; i < 3; i++) {
            assertEquals(softmax.getDouble(i), expLogProbs.getDouble(i), 1e-4);
        }
    }
}
