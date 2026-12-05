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
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.architecture.ArchitectureRegistry;
import org.nd4j.ggml.architecture.ModelArchitecture;
import org.nd4j.ggml.architecture.UnsupportedArchitectureException;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for MoeSharedExperts op and GraniteArchitecture registration.
 */
@Slf4j
public class TestGraniteOps {

    // ========================================================================
    // MoeSharedExperts op tests
    // ========================================================================

    @Test
    public void testMoeSharedExpertsOutputShapes() {
        int batch = 2, seqLen = 3, hiddenSize = 8, expertHidden = 8;
        int numExperts = 4, topK = 2;
        int sharedIntermediate = 16;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenSize);
        INDArray routerWeights = Nd4j.randn(DataType.FLOAT, hiddenSize, numExperts);
        INDArray expertWeights = Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, expertHidden);
        INDArray sharedGateProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate);
        INDArray sharedUpProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate);
        INDArray sharedDownProj = Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize);

        INDArray[] results = Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, expertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj,
                numExperts, topK));

        assertEquals(3, results.length, "Should have 3 outputs");

        // Output 0: [batch, seq_len, hidden_size]
        assertArrayEquals(new long[]{batch, seqLen, hiddenSize}, results[0].shape(),
                "Output shape mismatch");

        // Output 1: router_probs [batch, seq_len, num_experts]
        assertArrayEquals(new long[]{batch, seqLen, numExperts}, results[1].shape(),
                "Router probs shape mismatch");

        // Output 2: expert_indices [batch, seq_len, top_k]
        assertArrayEquals(new long[]{batch, seqLen, topK}, results[2].shape(),
                "Expert indices shape mismatch");
    }

    @Test
    public void testMoeSharedExpertsSharedAlwaysActive() {
        int batch = 1, seqLen = 1, hiddenSize = 4;
        int numExperts = 2, topK = 1;
        int sharedIntermediate = 8;

        // Use identity-like weights for shared expert to verify it's always active
        INDArray input = Nd4j.ones(DataType.FLOAT, batch, seqLen, hiddenSize);
        INDArray routerWeights = Nd4j.zeros(DataType.FLOAT, hiddenSize, numExperts);
        INDArray expertWeights = Nd4j.zeros(DataType.FLOAT, numExperts, hiddenSize, hiddenSize);

        // Shared expert with non-zero weights
        INDArray sharedGateProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedUpProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedDownProj = Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize).mul(0.1);

        INDArray[] results = Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, expertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj,
                numExperts, topK));

        INDArray output = results[0];

        // With zero expert weights, only shared expert contributes
        // Output should be non-zero because shared expert has non-zero weights
        double outputNorm = output.norm2Number().doubleValue();
        log.info("Output with zero routed experts: norm={}", outputNorm);

        // The shared expert should produce non-zero output
        // (exact values depend on SwiGLU of random weights, but norm should be > 0)
        assertTrue(outputNorm > 0, "Shared expert output should be non-zero even with zero routed experts");
    }

    @Test
    public void testMoeSharedExpertsRouterSelectsTopK() {
        int batch = 1, seqLen = 1, hiddenSize = 4;
        int numExperts = 4, topK = 2;
        int sharedIntermediate = 8;

        INDArray input = Nd4j.ones(DataType.FLOAT, batch, seqLen, hiddenSize);

        // Set router weights so expert 0 and 2 are strongly preferred
        INDArray routerWeights = Nd4j.zeros(DataType.FLOAT, hiddenSize, numExperts);
        // Make all input dimensions point to expert 0 and 2
        for (int d = 0; d < hiddenSize; d++) {
            routerWeights.putScalar(d, 0, 10.0f);  // Expert 0: high score
            routerWeights.putScalar(d, 2, 5.0f);   // Expert 2: medium score
            routerWeights.putScalar(d, 1, -10.0f);  // Expert 1: low score
            routerWeights.putScalar(d, 3, -10.0f);  // Expert 3: low score
        }

        INDArray expertWeights = Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, hiddenSize).mul(0.01);
        INDArray sharedGateProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedUpProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedDownProj = Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize).mul(0.1);

        INDArray[] results = Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, expertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj,
                numExperts, topK));

        INDArray expertIndices = results[2];
        log.info("Expert indices: {}", expertIndices);

        // Top-K should select experts 0 and 2
        long idx0 = expertIndices.getLong(0, 0, 0);
        long idx1 = expertIndices.getLong(0, 0, 1);
        assertTrue(idx0 == 0 || idx1 == 0, "Expert 0 should be selected (got " + idx0 + "," + idx1 + ")");
        assertTrue(idx0 == 2 || idx1 == 2, "Expert 2 should be selected (got " + idx0 + "," + idx1 + ")");
    }

    @Test
    public void testMoeSharedExpertsRouterProbsSumToOne() {
        int batch = 2, seqLen = 2, hiddenSize = 8;
        int numExperts = 4, topK = 2;
        int sharedIntermediate = 16;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenSize);
        INDArray routerWeights = Nd4j.randn(DataType.FLOAT, hiddenSize, numExperts);
        INDArray expertWeights = Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, hiddenSize).mul(0.01);
        INDArray sharedGateProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedUpProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedDownProj = Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize).mul(0.1);

        INDArray[] results = Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, expertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj,
                numExperts, topK));

        INDArray routerProbs = results[1];

        // Router probs should sum to ~1.0 along the expert dimension (softmax output)
        for (int b = 0; b < batch; b++) {
            for (int s = 0; s < seqLen; s++) {
                double sum = 0;
                for (int e = 0; e < numExperts; e++) {
                    double prob = routerProbs.getDouble(b, s, e);
                    assertTrue(prob >= 0, "Router prob should be non-negative");
                    sum += prob;
                }
                assertEquals(1.0, sum, 1e-4,
                        "Router probs should sum to 1.0 (got " + sum + ")");
            }
        }
    }

    @Test
    public void testMoeSharedExpertsRejectsAnExpertWidthOtherThanTheHiddenSize() {
        int batch = 1, seqLen = 2, hiddenSize = 8;
        int numExperts = 4, topK = 2;
        int sharedIntermediate = 16;

        INDArray input = Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenSize);
        INDArray routerWeights = Nd4j.randn(DataType.FLOAT, hiddenSize, numExperts);
        // The routed results are added onto the hidden-wide shared output element for element: the helpers combined the
        // first min(expert width, hidden size) columns and silently dropped the rest.
        INDArray wideExperts = Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, hiddenSize + 2);
        INDArray narrowExperts = Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, hiddenSize - 2);
        INDArray sharedGateProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedUpProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedDownProj = Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize).mul(0.1);

        assertThrows(RuntimeException.class, () -> Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, wideExperts, sharedGateProj, sharedUpProj, sharedDownProj, numExperts, topK)));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, narrowExperts, sharedGateProj, sharedUpProj, sharedDownProj, numExperts,
                topK)));
    }

    @Test
    public void testMoeSharedExpertsConvertsWeightsOfAnotherFloatType() {
        int batch = 2, seqLen = 3, hiddenSize = 8;
        int numExperts = 4, topK = 2;
        int sharedIntermediate = 16;

        // The helpers read every operand as the input's float type: the FLOAT weights of a DOUBLE input were read as
        // DOUBLE, past the end of their buffers. They are converted to the input's type now, so the run is the one over
        // the same values stored as DOUBLE.
        INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hiddenSize);
        INDArray routerWeights = Nd4j.randn(DataType.FLOAT, hiddenSize, numExperts);
        INDArray expertWeights = Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, hiddenSize).mul(0.1);
        INDArray sharedGateProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedUpProj = Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1);
        INDArray sharedDownProj = Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize).mul(0.1);

        INDArray[] mixed = Nd4j.exec(new MoeSharedExperts(
                input, routerWeights, expertWeights, sharedGateProj, sharedUpProj, sharedDownProj, numExperts, topK));
        INDArray[] sameType = Nd4j.exec(new MoeSharedExperts(
                input, routerWeights.castTo(DataType.DOUBLE), expertWeights.castTo(DataType.DOUBLE),
                sharedGateProj.castTo(DataType.DOUBLE), sharedUpProj.castTo(DataType.DOUBLE),
                sharedDownProj.castTo(DataType.DOUBLE), numExperts, topK));

        assertEquals(DataType.DOUBLE, mixed[0].dataType(), "output type");
        assertTrue(sameType[0].equalsWithEps(mixed[0], 1e-10), "output differs from the all-DOUBLE run");
        assertTrue(sameType[1].equalsWithEps(mixed[1], 1e-10), "router probabilities differ from the all-DOUBLE run");
        assertEquals(sameType[2], mixed[2], "the selected experts differ from the all-DOUBLE run");
    }

    @Test
    public void testMoeSharedExpertsSameDiff() {
        int batch = 2, seqLen = 3, hiddenSize = 8;
        int numExperts = 4, topK = 2;
        int sharedIntermediate = 16;

        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, batch, seqLen, hiddenSize);
        SDVariable routerWeights = sd.var("routerWeights", Nd4j.randn(DataType.FLOAT, hiddenSize, numExperts));
        SDVariable expertWeights = sd.var("expertWeights", Nd4j.randn(DataType.FLOAT, numExperts, hiddenSize, hiddenSize).mul(0.01));
        SDVariable sharedGateProj = sd.var("sharedGateProj", Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1));
        SDVariable sharedUpProj = sd.var("sharedUpProj", Nd4j.randn(DataType.FLOAT, hiddenSize, sharedIntermediate).mul(0.1));
        SDVariable sharedDownProj = sd.var("sharedDownProj", Nd4j.randn(DataType.FLOAT, sharedIntermediate, hiddenSize).mul(0.1));

        SDVariable[] outputs = sd.nn.moeSharedExperts(input, routerWeights, expertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj, numExperts, topK);

        assertEquals(3, outputs.length, "SameDiff should have 3 output variables");

        // Execute
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("input", Nd4j.randn(DataType.FLOAT, batch, seqLen, hiddenSize));
        Map<String, INDArray> result = sd.output(placeholders, outputs[0].name());

        INDArray output = result.get(outputs[0].name());
        assertNotNull(output, "Output should not be null");
        assertArrayEquals(new long[]{batch, seqLen, hiddenSize}, output.shape());
    }

    // ========================================================================
    // MoeSharedExperts per-expert capacity
    //
    // capacity = ceil(capacityFactor * tokens * topK / numRoutedExperts) tokens per routed expert, tokens = batch * seqLen.
    // Tokens are visited in ascending flat order (b * seqLen + s) and an expert keeps the first `capacity` of them that
    // selected it; a dropped assignment contributes nothing (no redistribution, no renormalization) and the shared expert is
    // never limited. An absent capacity argument, or a factor <= 0, is unlimited.
    // ========================================================================

    /** What the Java reference of moe_shared_experts returns: the three outputs and the assignments the capacity dropped. */
    private static final class MoeSharedReference {
        final double[][] output;
        final double[][] probs;
        final long[][] indices;
        final boolean[][] dropped;
        int droppedCount;

        MoeSharedReference(int tokens, int hidden, int numExperts, int topK) {
            this.output = new double[tokens][hidden];
            this.probs = new double[tokens][numExperts];
            this.indices = new long[tokens][topK];
            this.dropped = new boolean[tokens][topK];
        }
    }

    /**
     * The routing (softmax, top-k by repeated selection with the lower expert index first among equal probabilities, the
     * optional renormalization), the capacity drop in ascending token order, the SwiGLU shared expert on every token and
     * the kept routed assignments on top of it, all in double.
     */
    private static MoeSharedReference moeSharedReference(INDArray input, INDArray routerWeights, INDArray expertWeights,
                                                         INDArray sharedGateProj, INDArray sharedUpProj,
                                                         INDArray sharedDownProj, INDArray routedExpertBias, int topK,
                                                         boolean normalizeProbs, double capacityFactor) {
        final int seqLen = (int) input.size(1);
        final int hidden = (int) input.size(2);
        final int numExperts = (int) routerWeights.size(1);
        final int sharedIntermediate = (int) sharedGateProj.size(1);
        final int tokens = (int) input.size(0) * seqLen;

        // capacity = ceil(capacityFactor * tokens * topK / numExperts), limited to `tokens` (it can never bind past it); a
        // factor <= 0 is unlimited
        long capacity = tokens;
        if (capacityFactor > 0.0) {
            final double perExpert = Math.ceil(capacityFactor * tokens * topK / numExperts);
            if (perExpert < tokens) {
                capacity = perExpert < 1.0 ? 1L : (long) perExpert;
            }
        }

        final MoeSharedReference ref = new MoeSharedReference(tokens, hidden, numExperts, topK);
        final double[][] xs = new double[tokens][hidden];
        final double[][] scores = new double[tokens][topK];
        for (int t = 0; t < tokens; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            for (int d = 0; d < hidden; d++) {
                xs[t][d] = input.getDouble(b, s, d);
            }

            // Router: logits, then the softmax over every routed expert
            final double[] p = new double[numExperts];
            double max = Double.NEGATIVE_INFINITY;
            for (int e = 0; e < numExperts; e++) {
                double logit = 0;
                for (int d = 0; d < hidden; d++) {
                    logit += xs[t][d] * routerWeights.getDouble(d, e);
                }
                p[e] = logit;
                max = Math.max(max, logit);
            }
            double sum = 0;
            for (int e = 0; e < numExperts; e++) {
                p[e] = Math.exp(p[e] - max);
                sum += p[e];
            }
            for (int e = 0; e < numExperts; e++) {
                p[e] /= sum;
                ref.probs[t][e] = p[e];
            }

            // Top-k by repeated selection over the untouched probabilities
            final boolean[] taken = new boolean[numExperts];
            double scoreSum = 0;
            for (int k = 0; k < topK; k++) {
                int best = -1;
                for (int e = 0; e < numExperts; e++) {
                    if (!taken[e] && (best < 0 || p[e] > p[best])) {
                        best = e;
                    }
                }
                taken[best] = true;
                ref.indices[t][k] = best;
                scores[t][k] = p[best];
                scoreSum += p[best];
            }
            if (normalizeProbs && scoreSum > 0) {
                for (int k = 0; k < topK; k++) {
                    scores[t][k] /= scoreSum;
                }
            }
        }

        // Capacity: ascending token order, an expert keeps the first `capacity` assignments it is given
        final long[] load = new long[numExperts];
        for (int t = 0; t < tokens; t++) {
            for (int k = 0; k < topK; k++) {
                final int e = (int) ref.indices[t][k];
                if (load[e] < capacity) {
                    load[e]++;
                } else {
                    ref.dropped[t][k] = true;
                    ref.droppedCount++;
                }
            }
        }

        // The shared expert on every token, then each kept routed assignment on top of it
        for (int t = 0; t < tokens; t++) {
            final double[] x = xs[t];
            final double[] h = new double[sharedIntermediate];
            for (int j = 0; j < sharedIntermediate; j++) {
                double gate = 0;
                double up = 0;
                for (int d = 0; d < hidden; d++) {
                    gate += x[d] * sharedGateProj.getDouble(d, j);
                    up += x[d] * sharedUpProj.getDouble(d, j);
                }
                h[j] = gate / (1.0 + Math.exp(-gate)) * up;
            }
            for (int d = 0; d < hidden; d++) {
                double v = 0;
                for (int j = 0; j < sharedIntermediate; j++) {
                    v += h[j] * sharedDownProj.getDouble(j, d);
                }
                ref.output[t][d] = v;
            }
            for (int k = 0; k < topK; k++) {
                if (ref.dropped[t][k]) {
                    continue;
                }
                final int e = (int) ref.indices[t][k];
                for (int od = 0; od < hidden; od++) {
                    double v = 0;
                    for (int id = 0; id < hidden; id++) {
                        v += x[id] * expertWeights.getDouble(e, id, od);
                    }
                    if (routedExpertBias != null) {
                        v += routedExpertBias.getDouble(e, od);
                    }
                    ref.output[t][od] += scores[t][k] * v;
                }
            }
        }
        return ref;
    }

    /** The op's three outputs against the reference: the output and router probabilities within 1e-9, the indices exactly. */
    private static void assertMoeMatchesReference(MoeSharedReference ref, INDArray[] actual, int batch, int seqLen,
                                                  String what) {
        assertEquals(3, actual.length, what + ": number of outputs");
        for (int t = 0; t < batch * seqLen; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            for (int d = 0; d < ref.output[t].length; d++) {
                assertEquals(ref.output[t][d], actual[0].getDouble(b, s, d), 1e-9,
                        what + ": output[" + b + "," + s + "," + d + "]");
            }
            for (int e = 0; e < ref.probs[t].length; e++) {
                assertEquals(ref.probs[t][e], actual[1].getDouble(b, s, e), 1e-9,
                        what + ": router_probs[" + b + "," + s + "," + e + "]");
            }
            for (int k = 0; k < ref.indices[t].length; k++) {
                assertEquals(ref.indices[t][k], actual[2].getLong(b, s, k),
                        what + ": expert_indices[" + b + "," + s + "," + k + "]");
            }
        }
    }

    /** One token's output row of {@code expected} against the same token of {@code actual}. */
    private static void assertTokenEquals(INDArray expected, INDArray actual, int b, int s, String what) {
        for (int d = 0; d < expected.size(2); d++) {
            assertEquals(expected.getDouble(b, s, d), actual.getDouble(b, s, d), 1e-9,
                    what + " [" + b + "," + s + "," + d + "]");
        }
    }

    /** The three outputs of two runs, equal to 1e-12. */
    private static void assertSameResults(INDArray[] expected, INDArray[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": number of outputs");
        for (int i = 0; i < expected.length; i++) {
            assertTrue(expected[i].equalsWithEps(actual[i], 1e-12), what + ": output " + i + " differs");
        }
    }

    /**
     * Runs moe_shared_experts through the raw op, so the capacity argument can be left out altogether ({@code null}) or sent
     * as any value, including one the Java class would not send.
     */
    private static INDArray[] execMoeShared(INDArray[] model, boolean withBias, int numExperts, int topK,
                                            boolean normalizeProbs, Double capacityFactor) {
        final INDArray[] inputs = withBias
                ? new INDArray[]{model[0], model[1], model[2], model[3], model[4], model[5], model[6]}
                : new INDArray[]{model[0], model[1], model[2], model[3], model[4], model[5]};
        final DynamicCustomOp op = capacityFactor == null
                ? DynamicCustomOp.builder("moe_shared_experts")
                        .addInputs(inputs)
                        .addIntegerArguments(numExperts, topK, normalizeProbs ? 1 : 0)
                        .build()
                : DynamicCustomOp.builder("moe_shared_experts")
                        .addInputs(inputs)
                        .addIntegerArguments(numExperts, topK, normalizeProbs ? 1 : 0)
                        .addFloatingPointArguments(capacityFactor)
                        .build();
        return Nd4j.exec(op);
    }

    /** A small random model: input, router, routed experts, shared gate / up / down, routed bias. All DOUBLE. */
    private static INDArray[] randomMoeSharedModel(int batch, int seqLen, int hidden, int numExperts,
                                                   int sharedIntermediate) {
        return new INDArray[]{
                Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden),
                Nd4j.randn(DataType.DOUBLE, hidden, numExperts),
                Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).mul(0.5),
                Nd4j.randn(DataType.DOUBLE, hidden, sharedIntermediate).mul(0.3),
                Nd4j.randn(DataType.DOUBLE, hidden, sharedIntermediate).mul(0.3),
                Nd4j.randn(DataType.DOUBLE, sharedIntermediate, hidden).mul(0.3),
                Nd4j.randn(DataType.DOUBLE, numExperts, hidden).mul(0.2)};
    }

    /** The random model with every token steered to select experts 0 and 1, in that order, whatever its features. */
    private static INDArray[] steeredMoeSharedModel(int batch, int seqLen, int hidden, int numExperts,
                                                    int sharedIntermediate) {
        final INDArray[] model = randomMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);
        // Positive features and router columns 2, 1, -2, -2, ...: the logit of expert 0 beats expert 1 beats the rest
        model[0] = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hidden).add(0.5);
        final INDArray router = Nd4j.zeros(DataType.DOUBLE, hidden, numExperts);
        for (int d = 0; d < hidden; d++) {
            router.putScalar(d, 0, 2.0);
            router.putScalar(d, 1, 1.0);
            for (int e = 2; e < numExperts; e++) {
                router.putScalar(d, e, -2.0);
            }
        }
        model[1] = router;
        return model;
    }

    @Test
    public void testMoeSharedExpertsCapacityDropsTheLaterTokensOfAFullExpert() {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2, sharedIntermediate = 6;
        final int tokens = batch * seqLen;
        Nd4j.getRandom().setSeed(20261118);
        final INDArray[] m = steeredMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);

        // Every token selects experts 0 and 1, so with a capacity of c the first c tokens (batch-major flat order, so the
        // second batch row comes after the first) keep both and every later token loses both:
        // capacity = ceil(factor * 6 * 2 / 4) = 2, 3, 3, 4 and, at `tokens`, no limit
        final double[] factors = {0.5, 0.75, 1.0, 1.25, 2.0};
        final int[] capacities = {2, 3, 3, 4, 6};

        // The unlimited run (no capacity argument) and the shared expert alone (every routed weight zero)
        final INDArray[] unlimited = execMoeShared(m, false, numExperts, topK, false, null);
        final INDArray[] zeroRouted = {m[0], m[1], Nd4j.zeros(DataType.DOUBLE, numExperts, hidden, hidden), m[3], m[4],
                m[5], m[6]};
        final INDArray[] sharedOnly = execMoeShared(zeroRouted, false, numExperts, topK, false, null);
        assertTrue(sharedOnly[0].norm2Number().doubleValue() > 0.0, "the shared expert alone must not be zero");

        for (int f = 0; f < factors.length; f++) {
            final int capacity = capacities[f];
            final String what = "capacityFactor " + factors[f];
            final INDArray[] limited = Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], null,
                    numExperts, topK, false, factors[f]));

            // The reference drops exactly the later tokens' assignments: (tokens - capacity) tokens * topK experts
            final MoeSharedReference ref = moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], null, topK, false,
                    factors[f]);
            assertEquals(Math.max(0, tokens - capacity) * topK, ref.droppedCount,
                    what + ": assignments the reference dropped");
            assertMoeMatchesReference(ref, limited, batch, seqLen, what);

            for (int t = 0; t < tokens; t++) {
                final int b = t / seqLen;
                final int s = t % seqLen;
                // The router's selection is reported whether or not the capacity drops it
                assertEquals(0L, limited[2].getLong(b, s, 0), what + ": first expert of token " + t);
                assertEquals(1L, limited[2].getLong(b, s, 1), what + ": second expert of token " + t);
                if (t < capacity) {
                    assertTokenEquals(unlimited[0], limited[0], b, s, what + ": token " + t + " keeps both experts");
                } else {
                    // Both its experts are full: the shared expert's output alone, which is never limited
                    assertTokenEquals(sharedOnly[0], limited[0], b, s,
                            what + ": token " + t + " lost both experts");
                }
            }
        }
    }

    @Test
    public void testMoeSharedExpertsCapacityOfExactlyTheLoadDropsNothing() {
        // 4 tokens, 2 experts, top-1: capacityFactor 1.0 gives ceil(1.0 * 4 * 1 / 2) = 2 tokens per expert
        final int batch = 1, seqLen = 4, hidden = 2, numExperts = 2, topK = 1, sharedIntermediate = 3;
        Nd4j.getRandom().setSeed(11);
        final INDArray[] m = randomMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);
        m[1] = Nd4j.createFromArray(new double[][]{{5.0, -5.0}, {-5.0, 5.0}});

        // Balanced: tokens 0 and 1 select expert 0, tokens 2 and 3 expert 1 -- each expert is exactly at its capacity
        m[0] = Nd4j.createFromArray(new double[][][]{{{1, 0}, {1, 0}, {0, 1}, {0, 1}}});
        final INDArray[] unlimitedBalanced = execMoeShared(m, false, numExperts, topK, false, null);
        final INDArray[] balanced = Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], null,
                numExperts, topK, false, 1.0));
        final MoeSharedReference balancedRef = moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], null, topK, false,
                1.0);
        assertEquals(0, balancedRef.droppedCount, "a capacity equal to the load drops nothing");
        assertMoeMatchesReference(balancedRef, balanced, batch, seqLen, "balanced");
        assertSameResults(unlimitedBalanced, balanced, "balanced, capacity 1.0 against unlimited");

        // Skewed: every token selects expert 0, which keeps tokens 0 and 1 and drops tokens 2 and 3
        m[0] = Nd4j.createFromArray(new double[][][]{{{1, 0}, {1, 0.1}, {1, 0.2}, {1, 0.3}}});
        final INDArray[] unlimitedSkewed = execMoeShared(m, false, numExperts, topK, false, null);
        final INDArray[] zeroRouted = {m[0], m[1], Nd4j.zeros(DataType.DOUBLE, numExperts, hidden, hidden), m[3], m[4],
                m[5], m[6]};
        final INDArray[] sharedOnly = execMoeShared(zeroRouted, false, numExperts, topK, false, null);
        final INDArray[] skewed = Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], null, numExperts,
                topK, false, 1.0));
        final MoeSharedReference skewedRef = moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], null, topK, false,
                1.0);
        assertEquals(2, skewedRef.droppedCount, "expert 0 keeps 2 of its 4 tokens");
        assertMoeMatchesReference(skewedRef, skewed, batch, seqLen, "skewed");
        for (int t = 0; t < seqLen; t++) {
            assertEquals(0L, skewed[2].getLong(0, t, 0), "token " + t + " selects expert 0, dropped or not");
            if (t < 2) {
                assertTokenEquals(unlimitedSkewed[0], skewed[0], 0, t, "skewed: token " + t + " keeps expert 0");
            } else {
                assertTokenEquals(sharedOnly[0], skewed[0], 0, t, "skewed: token " + t + " lost expert 0");
            }
        }
    }

    @Test
    public void testMoeSharedExpertsCapacityMatchesTheJavaReference() {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2, sharedIntermediate = 6;
        Nd4j.getRandom().setSeed(7);
        for (final boolean normalize : new boolean[]{false, true}) {
            // Random routing with the routed bias: whichever assignments the capacity drops, the reference drops the same
            final INDArray[] m = randomMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);
            for (final double factor : new double[]{0.5, 0.75, 1.0, 1.25}) {
                final String what = "normalizeProbs=" + normalize + ", capacityFactor=" + factor;
                final INDArray[] actual = Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], m[6],
                        numExperts, topK, normalize, factor));
                final MoeSharedReference ref = moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], m[6], topK,
                        normalize, factor);
                if (factor == 0.5) {
                    // 12 assignments and a capacity of 2 over 4 experts: at most 8 are kept
                    assertTrue(ref.droppedCount >= 4, what + ": the scenario must drop assignments");
                }
                assertMoeMatchesReference(ref, actual, batch, seqLen, what);
            }
        }
    }

    @Test
    public void testMoeSharedExpertsCapacityOverManyTokensMatchesTheJavaReference() {
        // 150 tokens and 300 assignments: the CUDA capacity scan splits the assignment list over several threads of a block,
        // so an expert's running count has to carry from one thread's run to the next
        final int batch = 3, seqLen = 50, hidden = 8, numExperts = 8, topK = 2, sharedIntermediate = 8;
        Nd4j.getRandom().setSeed(99);
        final INDArray[] m = randomMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);
        for (final double factor : new double[]{0.5, 1.0, 1.25}) {
            final String what = "150 tokens, capacityFactor=" + factor;
            final INDArray[] actual = Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], m[6],
                    numExperts, topK, true, factor));
            final MoeSharedReference ref = moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], m[6], topK, true,
                    factor);
            if (factor == 0.5) {
                // 300 assignments, a capacity of ceil(0.5 * 150 * 2 / 8) = 19 over 8 experts: at most 152 are kept
                assertTrue(ref.droppedCount >= 148, what + ": the scenario must drop assignments");
            }
            assertMoeMatchesReference(ref, actual, batch, seqLen, what);
        }
    }

    @Test
    public void testMoeSharedExpertsWithoutACapacityArgumentIsUnlimited() {
        final int batch = 2, seqLen = 3, hidden = 4, numExperts = 4, topK = 2, sharedIntermediate = 6;
        Nd4j.getRandom().setSeed(5);
        // Steered to one pair of experts so that any capacity limit would show: a limit of 1.0 would drop 6 assignments
        final INDArray[] m = steeredMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);

        // Argument absent: every selected assignment is applied, exactly the reference with no drop
        final INDArray[] absent = execMoeShared(m, false, numExperts, topK, true, null);
        final MoeSharedReference unlimitedRef = moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], null, topK, true,
                0.0);
        assertEquals(0, unlimitedRef.droppedCount, "no capacity: no drop");
        assertMoeMatchesReference(unlimitedRef, absent, batch, seqLen, "capacity argument absent");
        assertEquals(6, moeSharedReference(m[0], m[1], m[2], m[3], m[4], m[5], null, topK, true, 1.0).droppedCount,
                "the steered scenario drops 6 assignments at a factor of 1.0, so the unlimited results above are not an "
                        + "accident of the routing");

        // A factor <= 0 sent explicitly is unlimited too, and so is every way the Java class leaves the capacity out
        assertSameResults(absent, execMoeShared(m, false, numExperts, topK, true, 0.0), "capacity_factor 0.0");
        assertSameResults(absent, execMoeShared(m, false, numExperts, topK, true, -1.0), "capacity_factor -1.0");
        assertSameResults(absent, Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], numExperts, topK)),
                "the constructor without a capacity factor");
        assertSameResults(absent, Nd4j.exec(new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], null, numExperts,
                topK, true, -3.0)), "a negative capacity factor through the Java class");
        // A factor high enough that the capacity reaches the token count never binds
        assertSameResults(absent, execMoeShared(m, false, numExperts, topK, true, 100.0), "capacity_factor 100.0");

        // The default of the Java class is unlimited as well
        assertEquals(0.0, new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], numExperts, topK).getCapacityFactor(),
                0.0, "default capacity factor");
    }

    @Test
    public void testMoeSharedExpertsRejectsANaNCapacityFactor() {
        final int batch = 1, seqLen = 2, hidden = 4, numExperts = 4, topK = 2, sharedIntermediate = 6;
        final INDArray[] m = randomMoeSharedModel(batch, seqLen, hidden, numExperts, sharedIntermediate);
        assertThrows(RuntimeException.class, () -> execMoeShared(m, false, numExperts, topK, false, Double.NaN));
        assertThrows(RuntimeException.class, () -> new MoeSharedExperts(m[0], m[1], m[2], m[3], m[4], m[5], null,
                numExperts, topK, false, Double.NaN));
    }

    // ========================================================================
    // GraniteArchitecture registration tests
    // ========================================================================

    @Test
    public void testGraniteArchitectureRegistered() {
        assertTrue(ArchitectureRegistry.hasArchitecture("granite"),
                "granite should be registered");
    }

    @Test
    public void testGraniteArchitectureDetectable() {
        ModelArchitecture arch = ArchitectureRegistry.getArchitecture("granite");
        assertNotNull(arch, "Should find granite architecture");
        assertEquals("granite", arch.getName());
        // Dense granite only: the MoE/hybrid siblings are refused, never silently built dense
        assertTrue(arch.getSupportedVariants().contains("granite"));
        assertFalse(arch.getSupportedVariants().contains("granitemoe"),
                "the MoE variants are not buildable (stacked ffn_gate_exps) and must not be claimed");
    }

    @Test
    public void testGraniteMoeVariantsAreRefused() {
        for (String name : List.of("granitemoe", "granitemoeshared", "granitehybrid",
                "graniteswitch", "granite_swa")) {
            assertFalse(ArchitectureRegistry.hasArchitecture(name), name + " must not be registered");
            assertNull(ArchitectureRegistry.getArchitecture(name), name);
            assertThrows(UnsupportedArchitectureException.class,
                    () -> ArchitectureRegistry.detectArchitecture(
                            GGMLMetadata.builder().architecture(name).build()), name);
        }
    }
}
