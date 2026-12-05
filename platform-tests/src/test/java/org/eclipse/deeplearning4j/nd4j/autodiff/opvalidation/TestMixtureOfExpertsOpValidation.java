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
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.OpValidation;
import org.nd4j.autodiff.validation.TestCase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Validation tests for Mixture of Experts (MoE) operations.
 * Tests forward pass correctness for sparse expert routing.
 *
 * @author Adam Gibson
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("Mixture of Experts Op Validation Tests")
public class TestMixtureOfExpertsOpValidation extends BaseOpValidation {

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    // ========================= Basic MoE Tests =========================

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - Basic Router Forward Pass")
    public void testMoERouterForward(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int hiddenSize = 8;
        int numExperts = 4;

        SameDiff sd = SameDiff.create();

        // Input embeddings [batch, seq_len, hidden_size]
        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hiddenSize).muli(0.5);
        // Router weights [hidden_size, num_experts]
        INDArray routerArr = Nd4j.rand(DataType.DOUBLE, hiddenSize, numExperts).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable routerWeights = sd.var("routerWeights", routerArr);

        // Compute router logits: [batch, seq_len, num_experts]
        SDVariable inputFlat = input.reshape(batch * seqLen, hiddenSize);
        SDVariable routerLogits = sd.mmul(inputFlat, routerWeights);
        SDVariable routerLogitsReshaped = routerLogits.reshape(batch, seqLen, numExperts);

        // Apply softmax to get probabilities
        SDVariable routerProbs = sd.nn.softmax("router_probs", routerLogitsReshaped, 2);

        // Probabilities should sum to 1 along expert dimension
        SDVariable probSum = sd.sum("prob_sum", routerProbs, 2);
        SDVariable loss = sd.mean("loss", probSum);

        TestCase tc = new TestCase(sd)
                .testName("MoE Router")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - Expert Selection (Top-K)")
    public void testMoETopKSelection(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int hiddenSize = 8;
        int numExperts = 8;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hiddenSize).muli(0.5);
        INDArray routerArr = Nd4j.rand(DataType.DOUBLE, hiddenSize, numExperts).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable routerWeights = sd.var("routerWeights", routerArr);

        // Compute router logits
        SDVariable inputFlat = input.reshape(batch * seqLen, hiddenSize);
        SDVariable routerLogits = sd.mmul(inputFlat, routerWeights);
        SDVariable routerLogitsReshaped = routerLogits.reshape(batch, seqLen, numExperts);

        SDVariable routerProbs = sd.nn.softmax("router_probs", routerLogitsReshaped, 2);

        // Compute weighted sum (simulating top-k expert selection)
        SDVariable result = sd.sum("result", routerProbs.mul(routerLogitsReshaped), 2);
        SDVariable loss = sd.mean("loss", result);

        TestCase tc = new TestCase(sd)
                .testName("MoE Top-K Selection")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - Single Expert Forward")
    public void testMoESingleExpertForward(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int hiddenSize = 8;
        int expertHidden = 16;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hiddenSize).muli(0.3);
        INDArray expertW1Arr = Nd4j.rand(DataType.DOUBLE, hiddenSize, expertHidden).muli(0.1);
        INDArray expertW2Arr = Nd4j.rand(DataType.DOUBLE, expertHidden, hiddenSize).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable expertW1 = sd.var("expertW1", expertW1Arr);
        SDVariable expertW2 = sd.var("expertW2", expertW2Arr);

        // Expert forward: FFN with GELU activation
        SDVariable inputFlat = input.reshape(batch * seqLen, hiddenSize);
        SDVariable hidden = sd.mmul(inputFlat, expertW1);
        SDVariable activated = sd.nn.gelu(hidden);
        SDVariable output = sd.mmul(activated, expertW2);
        SDVariable result = output.reshape(batch, seqLen, hiddenSize);
        result.rename("result");

        SDVariable loss = sd.mean("loss", result);

        TestCase tc = new TestCase(sd)
                .testName("MoE Single Expert")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - Multiple Experts Combined")
    public void testMoEMultipleExperts(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int hiddenSize = 8;
        int expertHidden = 16;
        int numExperts = 2;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hiddenSize).muli(0.3);
        INDArray routerArr = Nd4j.rand(DataType.DOUBLE, hiddenSize, numExperts).muli(0.1);
        INDArray expert0W1Arr = Nd4j.rand(DataType.DOUBLE, hiddenSize, expertHidden).muli(0.1);
        INDArray expert0W2Arr = Nd4j.rand(DataType.DOUBLE, expertHidden, hiddenSize).muli(0.1);
        INDArray expert1W1Arr = Nd4j.rand(DataType.DOUBLE, hiddenSize, expertHidden).muli(0.1);
        INDArray expert1W2Arr = Nd4j.rand(DataType.DOUBLE, expertHidden, hiddenSize).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable routerWeights = sd.var("routerWeights", routerArr);
        SDVariable expert0W1 = sd.var("expert0W1", expert0W1Arr);
        SDVariable expert0W2 = sd.var("expert0W2", expert0W2Arr);
        SDVariable expert1W1 = sd.var("expert1W1", expert1W1Arr);
        SDVariable expert1W2 = sd.var("expert1W2", expert1W2Arr);

        // Compute router probabilities
        SDVariable inputFlat = input.reshape(batch * seqLen, hiddenSize);
        SDVariable routerLogits = sd.mmul(inputFlat, routerWeights);
        SDVariable routerProbs = sd.nn.softmax("router_probs", routerLogits, 1);

        // Expert 0 forward
        SDVariable hidden0 = sd.mmul(inputFlat, expert0W1);
        SDVariable activated0 = sd.nn.relu(hidden0, 0);
        SDVariable output0 = sd.mmul(activated0, expert0W2);

        // Expert 1 forward
        SDVariable hidden1 = sd.mmul(inputFlat, expert1W1);
        SDVariable activated1 = sd.nn.relu(hidden1, 0);
        SDVariable output1 = sd.mmul(activated1, expert1W2);

        // Weight by router probabilities - get probabilities for each expert
        SDVariable prob0 = sd.expandDims(sd.slice(routerProbs, new int[]{0, 0}, new int[]{batch * seqLen, 1}), 1);
        SDVariable prob1 = sd.expandDims(sd.slice(routerProbs, new int[]{0, 1}, new int[]{batch * seqLen, 1}), 1);

        // Manual weighting
        SDVariable weighted0 = output0.mul(sd.squeeze(prob0, 1));
        SDVariable weighted1 = output1.mul(sd.squeeze(prob1, 1));
        SDVariable weightedOutput = weighted0.add(weighted1);

        SDVariable result = weightedOutput.reshape(batch, seqLen, hiddenSize);
        result.rename("result");

        SDVariable loss = sd.mean("loss", result);

        TestCase tc = new TestCase(sd)
                .testName("MoE Multiple Experts")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - Load Balancing Loss")
    public void testMoELoadBalancingLoss(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 4;
        int seqLen = 8;
        int hiddenSize = 16;
        int numExperts = 4;

        SameDiff sd = SameDiff.create();

        INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hiddenSize).muli(0.5);
        INDArray routerArr = Nd4j.rand(DataType.DOUBLE, hiddenSize, numExperts).muli(0.1);

        SDVariable input = sd.var("input", inputArr);
        SDVariable routerWeights = sd.var("routerWeights", routerArr);

        // Compute router probabilities
        SDVariable inputFlat = input.reshape(batch * seqLen, hiddenSize);
        SDVariable routerLogits = sd.mmul(inputFlat, routerWeights);
        SDVariable routerProbs = sd.nn.softmax("router_probs", routerLogits, 1);

        // Compute load balancing loss (auxiliary loss)
        SDVariable tokenFraction = sd.mean(routerProbs, 0);
        SDVariable avgProb = sd.mean(routerProbs, 0);

        // Load balancing loss = num_experts * sum(f_i * P_i)
        SDVariable loadBalanceLoss = tokenFraction.mul(avgProb).sum().mul(numExperts);
        loadBalanceLoss.rename("load_balance_loss");

        SDVariable loss = sd.mean("loss", loadBalanceLoss);

        TestCase tc = new TestCase(sd)
                .testName("MoE Load Balancing")
                .gradientCheck(true)
                .gradCheckEpsilon(1e-5)
                .gradCheckMaxRelativeError(1e-3);

        String err = OpValidation.validate(tc);
        assertNull(err, err);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - Various Number of Experts")
    public void testMoEVariousExpertCounts(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);

        int batch = 2;
        int seqLen = 4;
        int hiddenSize = 8;

        for (int numExperts : new int[]{2, 4, 8}) {
            SameDiff sd = SameDiff.create();

            INDArray inputArr = Nd4j.rand(DataType.DOUBLE, batch, seqLen, hiddenSize).muli(0.5);
            INDArray routerArr = Nd4j.rand(DataType.DOUBLE, hiddenSize, numExperts).muli(0.1);

            SDVariable input = sd.var("input", inputArr);
            SDVariable routerWeights = sd.var("routerWeights", routerArr);

            SDVariable inputFlat = input.reshape(batch * seqLen, hiddenSize);
            SDVariable routerLogits = sd.mmul(inputFlat, routerWeights);
            SDVariable routerProbs = sd.nn.softmax("router_probs", routerLogits, 1);

            SDVariable result = sd.sum("result", routerProbs, 1);
            SDVariable loss = sd.mean("loss", result);

            TestCase tc = new TestCase(sd)
                    .testName("MoE numExperts=" + numExperts)
                    .gradientCheck(true)
                    .gradCheckEpsilon(1e-5)
                    .gradCheckMaxRelativeError(1e-3);

            String err = OpValidation.validate(tc);
            assertNull(err, "Failed for numExperts=" + numExperts + ": " + err);
        }
    }

    // ========================= Native mixture_of_experts op =========================

    /**
     * The native op in double: per token the router softmax over x @ gating, its top-K experts (their scores renormalized
     * to sum to 1 when asked), and the score-weighted sum of the experts' outputs x @ W_e (+ bias_e). Every operand is
     * read as DOUBLE, whatever its own type, and every sum is a double sum. Equal probabilities rank the lower expert
     * index first (a stable sort). Returns {output [batch, seq, hidden], router logits [batch, seq, numExperts],
     * router probs [batch, seq, numExperts], expert indices [batch, seq, topK] (INT64)}.
     */
    private static INDArray[] moeReference(INDArray input, INDArray gating, INDArray experts, INDArray bias, int topK,
                                           boolean normalizeProbs) {
        int batch = (int) input.size(0), seq = (int) input.size(1), hidden = (int) input.size(2);
        int numExperts = (int) gating.size(1);
        double[] x = input.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] g = gating.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] w = experts.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] bi = bias == null ? null : bias.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] out = new double[batch * seq * hidden];
        double[] logits = new double[batch * seq * numExperts];
        double[] probs = new double[batch * seq * numExperts];
        long[] indices = new long[batch * seq * topK];
        for (int token = 0; token < batch * seq; token++) {
            double[] router = new double[numExperts];
            double max = Double.NEGATIVE_INFINITY;
            for (int e = 0; e < numExperts; e++) {
                for (int d = 0; d < hidden; d++)
                    router[e] += x[token * hidden + d] * g[d * numExperts + e];
                logits[token * numExperts + e] = router[e];
                max = Math.max(max, router[e]);
            }
            double sum = 0.0;
            for (int e = 0; e < numExperts; e++) {
                router[e] = Math.exp(router[e] - max);
                sum += router[e];
            }
            for (int e = 0; e < numExperts; e++) {
                router[e] /= sum;
                probs[token * numExperts + e] = router[e];
            }

            Integer[] order = new Integer[numExperts];
            for (int e = 0; e < numExperts; e++)
                order[e] = e;
            // Arrays.sort on objects is stable: equal probabilities keep the lower expert index first
            Arrays.sort(order, (p, q) -> Double.compare(router[q], router[p]));
            double selected = 0.0;
            for (int k = 0; k < topK; k++)
                selected += router[order[k]];

            for (int k = 0; k < topK; k++) {
                int e = order[k];
                indices[token * topK + k] = e;
                double score = normalizeProbs ? router[e] / selected : router[e];
                for (int od = 0; od < hidden; od++) {
                    double value = bi == null ? 0.0 : bi[e * hidden + od];
                    for (int id = 0; id < hidden; id++)
                        value += x[token * hidden + id] * w[(e * hidden + id) * hidden + od];
                    out[token * hidden + od] += score * value;
                }
            }
        }
        return new INDArray[]{
                Nd4j.createFromArray(out).reshape(batch, seq, hidden),
                Nd4j.createFromArray(logits).reshape(batch, seq, numExperts),
                Nd4j.createFromArray(probs).reshape(batch, seq, numExperts),
                Nd4j.createFromArray(indices).reshape(batch, seq, topK)};
    }

    /** The largest absolute difference between two arrays of any float type, compared as DOUBLE. */
    private static double maxAbsDiff(INDArray expected, INDArray actual) {
        return expected.castTo(DataType.DOUBLE).sub(actual.castTo(DataType.DOUBLE)).amaxNumber().doubleValue();
    }

    /**
     * Checks the outputs of mixture_of_experts against {@link #moeReference}: [0] the output, [1] the router probabilities,
     * [2] the INT64 expert indices and, when asked for, [3] the router logits. The floating outputs agree within
     * {@code eps}; the expert indices agree exactly.
     */
    private static void assertMoeMatches(String label, INDArray[] expected, INDArray[] actual, double eps,
                                         boolean withLogits) {
        assertEquals(withLogits ? 4 : 3, actual.length, label + ": number of outputs");
        assertEquals(DataType.INT64, actual[2].dataType(), label + ": expert indices type");
        assertArrayEquals(new long[]{expected[3].size(0), expected[3].size(1), expected[3].size(2)}, actual[2].shape(),
                label + ": expert indices shape");
        double outputDiff = maxAbsDiff(expected[0], actual[0]);
        assertTrue(outputDiff <= eps, label + ": output differs by " + outputDiff + "\nexpected=" + expected[0]
                + "\nactual=" + actual[0]);
        double probsDiff = maxAbsDiff(expected[2], actual[1]);
        assertTrue(probsDiff <= eps, label + ": router probabilities differ by " + probsDiff + "\nexpected="
                + expected[2] + "\nactual=" + actual[1]);
        assertArrayEquals(expected[3].toLongVector(), actual[2].toLongVector(), label + ": expert indices differ");
        if (withLogits) {
            double logitsDiff = maxAbsDiff(expected[1], actual[3]);
            assertTrue(logitsDiff <= eps, label + ": router logits differ by " + logitsDiff + "\nexpected="
                    + expected[1] + "\nactual=" + actual[3]);
        }
    }

    /**
     * mixture_of_experts with iArgs {numExperts, topK, normalizeProbs} and bArgs {useSoftmaxGating, returnRouterLogits}.
     * No capacity argument is sent: the op is unlimited, which is what {@link #moeReference} computes (a capacity factor
     * of 1.0, the old Java default that was accepted and ignored, now bounds every expert to its fair share of tokens).
     */
    private static INDArray[] moeOp(INDArray input, INDArray gating, INDArray experts, INDArray bias, int numExperts,
                                    int topK, boolean normalizeProbs, boolean useSoftmaxGating,
                                    boolean returnRouterLogits) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("mixture_of_experts")
                .addInputs(bias == null ? new INDArray[]{input, gating, experts}
                        : new INDArray[]{input, gating, experts, bias})
                .addIntegerArguments(numExperts, topK, normalizeProbs ? 1 : 0)
                .addBooleanArguments(useSoftmaxGating, returnRouterLogits);
        return Nd4j.exec(builder.build());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE native op - the Java three-output form, normalizeProbs (iArg 2) and the router logits output")
    public void testNativeOpReturnsTheJavaOutputsAndOptionallyTheRouterLogits(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        int batch = 2, seqLen = 3, hidden = 8, numExperts = 4, topK = 2;
        INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden);
        INDArray gating = Nd4j.randn(DataType.DOUBLE, hidden, numExperts);
        INDArray experts = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).muli(0.3);
        INDArray bias = Nd4j.randn(DataType.DOUBLE, numExperts, hidden);

        for (boolean normalize : new boolean[]{false, true}) {
            INDArray[] expected = moeReference(input, gating, experts, bias, topK, normalize);
            // Without returnRouterLogits the op has the three outputs of the Java MixtureOfExperts: the output, the router
            // probabilities (the softmax over every expert, before the selection and any renormalization) and the INT64
            // expert indices. The probabilities and indices were never written, and slot 1 held the logits.
            assertMoeMatches("normalize=" + normalize, expected,
                    moeOp(input, gating, experts, bias, numExperts, topK, normalize, true, false), 1e-9, false);
            // returnRouterLogits appends the router logits as a fourth output
            assertMoeMatches("normalize=" + normalize + " + logits", expected,
                    moeOp(input, gating, experts, bias, numExperts, topK, normalize, true, true), 1e-9, true);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE native op - rejects what the routing does not implement")
    public void testNativeOpRejectsWhatItDoesNotImplement(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        int batch = 2, seqLen = 3, hidden = 8, numExperts = 4, topK = 2;
        INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden);
        INDArray gating = Nd4j.randn(DataType.DOUBLE, hidden, numExperts);
        INDArray experts = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).muli(0.3);

        // the routing always softmaxes the router logits: useSoftmaxGating = false was accepted and ignored
        assertThrows(RuntimeException.class,
                () -> moeOp(input, gating, experts, null, numExperts, topK, false, false, false));
        // each expert's result is added into the hidden-wide output element for element: a wider expert was truncated
        // to the hidden size and a narrower one left output columns unwritten
        INDArray wide = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden + 2);
        INDArray narrow = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden - 2);
        assertThrows(RuntimeException.class,
                () -> moeOp(input, gating, wide, null, numExperts, topK, false, true, false));
        assertThrows(RuntimeException.class,
                () -> moeOp(input, gating, narrow, null, numExperts, topK, false, true, false));
        // a router that does not have numExperts columns
        INDArray shortRouter = Nd4j.randn(DataType.DOUBLE, hidden, numExperts - 1);
        assertThrows(RuntimeException.class,
                () -> moeOp(input, shortRouter, experts, null, numExperts, topK, false, true, false));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE native op - weights of another float type than the input")
    public void testNativeOpConvertsWeightsOfAnotherFloatType(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        int batch = 2, seqLen = 3, hidden = 8, numExperts = 4, topK = 2;
        INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden);
        INDArray gating = Nd4j.randn(DataType.FLOAT, hidden, numExperts);
        INDArray experts = Nd4j.randn(DataType.FLOAT, numExperts, hidden, hidden).muli(0.3);
        INDArray bias = Nd4j.randn(DataType.FLOAT, numExperts, hidden);

        // The helper read every operand as the input's type: FLOAT weights were read as DOUBLE, past their buffers.
        INDArray[] mixed = moeOp(input, gating, experts, bias, numExperts, topK, true, true, true);
        INDArray[] expected = moeReference(input, gating.castTo(DataType.DOUBLE), experts.castTo(DataType.DOUBLE),
                bias.castTo(DataType.DOUBLE), topK, true);
        assertEquals(DataType.DOUBLE, mixed[0].dataType(), "output type");
        assertMoeMatches("FLOAT weights, DOUBLE input", expected, mixed, 1e-9, true);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE native op - the indices are the selected experts' own ids; ties go to the lower expert index")
    public void testNativeOpReportsTheSelectedExpertsOwnIdsAndBreaksTiesLow(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        int batch = 1, seqLen = 3, hidden = 4, numExperts = 5, topK = 3;
        // Each token's input is its scale times ones, and gating[d][e] = c[e] / hidden, so the router logit of expert e is
        // scale * c[e] exactly: the three tokens rank the experts (best first) as
        //   scale  1: 2 (0.9), 4 (0.6), 0 (0.3), then experts 1 and 3 tied at 0.1  -> top 3 = 2, 4, 0
        //   scale -1: experts 1 and 3 tied at -0.1, then 0 (-0.3)                   -> top 3 = 1, 3, 0
        //   scale  0: every logit 0, all five experts tied                          -> top 3 = 0, 1, 2
        // A selection that swaps values in place reported the position a value had been swapped to: token 0 selected
        // experts 2, 4 and then 2 again, and none of the tied tokens chose by the lower index.
        double[] c = {0.3, 0.1, 0.9, 0.1, 0.6};
        double[] scale = {1.0, -1.0, 0.0};
        INDArray input = Nd4j.zeros(DataType.DOUBLE, batch, seqLen, hidden);
        for (int s = 0; s < seqLen; s++)
            for (int d = 0; d < hidden; d++)
                input.putScalar(new long[]{0, s, d}, scale[s]);
        INDArray gating = Nd4j.zeros(DataType.DOUBLE, hidden, numExperts);
        for (int d = 0; d < hidden; d++)
            for (int e = 0; e < numExperts; e++)
                gating.putScalar(new long[]{d, e}, c[e] / hidden);
        INDArray experts = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).muli(0.3);

        INDArray[] expected = moeReference(input, gating, experts, null, topK, false);
        assertArrayEquals(new long[]{2, 4, 0, 1, 3, 0, 0, 1, 2}, expected[3].toLongVector(),
                "the reference selection the fixture is built for");
        INDArray[] actual = moeOp(input, gating, experts, null, numExperts, topK, false, true, true);
        assertMoeMatches("own ids and ties", expected, actual, 1e-9, true);
        assertArrayEquals(new long[]{2, 4, 0, 1, 3, 0, 0, 1, 2}, actual[2].toLongVector(), "expert indices");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE native op - HALF operands accumulate in float, not in HALF")
    public void testNativeOpAccumulatesHalfOperandsInFloat(Nd4jBackend backend) {
        int hidden = 1025, numExperts = 4, topK = 2;
        // Element 0 of the hidden dimension carries a large term and the other 1024 a small one, 2^-6 * 2^-6 = 2^-12. A
        // HALF running sum that has reached 1 or more cannot take the small terms: each is below half the spacing of the
        // sum (2^-10 in [1, 2)) and rounds away, so the router logit and every expert dot product lost the whole 0.25 tail.
        // Float accumulation keeps it: every partial sum is a multiple of 2^-12 below 2, exact in float.
        double tail = 1.0 / 64.0;
        double[] routerHead = {1.75, 1.5, 1.25, 1.0};
        double[] expertHead = {1.0, 1.5, 1.25, 1.75};

        double[] inputValues = new double[hidden];
        Arrays.fill(inputValues, tail);
        inputValues[0] = 1.0;
        INDArray input = Nd4j.createFromArray(inputValues).reshape(1, 1, hidden).castTo(DataType.HALF);

        double[] gatingValues = new double[hidden * numExperts];
        Arrays.fill(gatingValues, tail);
        for (int e = 0; e < numExperts; e++)
            gatingValues[e] = routerHead[e];
        INDArray gating = Nd4j.createFromArray(gatingValues).reshape(hidden, numExperts).castTo(DataType.HALF);

        double[] expertValues = new double[numExperts * hidden * hidden];
        Arrays.fill(expertValues, tail);
        for (int e = 0; e < numExperts; e++)
            for (int od = 0; od < hidden; od++)
                expertValues[(e * hidden) * hidden + od] = expertHead[e];
        INDArray experts = Nd4j.createFromArray(expertValues).reshape(numExperts, hidden, hidden).castTo(DataType.HALF);

        // the reference reads the HALF operands as DOUBLE and sums in double
        INDArray[] expected = moeReference(input, gating, experts, null, topK, false);
        // the fixture's own arithmetic: router logit e = head + 1024 * 2^-12 = head + 0.25
        for (int e = 0; e < numExperts; e++)
            assertEquals(routerHead[e] + 0.25, expected[1].getDouble(0, 0, e), 0.0, "reference logit " + e);

        INDArray[] actual = moeOp(input, gating, experts, null, numExperts, topK, false, true, true);
        for (int i = 0; i < 4; i++)
            assertEquals(i == 2 ? DataType.INT64 : DataType.HALF, actual[i].dataType(), "output " + i + " type");
        // the logits are exact in HALF (2.0, 1.75, 1.5, 1.25); a HALF running sum returned the heads alone, 0.25 short
        assertTrue(maxAbsDiff(expected[1], actual[3]) <= 1e-6, "router logits (HALF accumulation loses 0.25): expected="
                + expected[1] + " actual=" + actual[3]);
        // each expert value is head + 0.25; the output is the score-weighted sum of two, rounded once to HALF (spacing
        // 2^-10 near 1.5), where HALF accumulation was 0.15 short
        assertMoeMatches("HALF operands", expected, actual, 2e-3, true);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE native op - a graph that supplies only the output still runs")
    public void testNativeOpRunsWhenOnlyTheOutputIsSupplied(Nd4jBackend backend) throws Exception {
        Nd4j.getRandom().setSeed(12345);
        int batch = 2, seqLen = 3, hidden = 8, numExperts = 4, topK = 2;
        INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden);
        INDArray gating = Nd4j.randn(DataType.DOUBLE, hidden, numExperts);
        INDArray experts = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).muli(0.3);
        INDArray bias = Nd4j.randn(DataType.DOUBLE, numExperts, hidden);
        INDArray[] expected = moeReference(input, gating, experts, bias, topK, false);

        // The executioner supplies the one output; the native op allocates the others its shape function lists.
        INDArray supplied = Nd4j.create(DataType.DOUBLE, batch, seqLen, hidden);
        Nd4j.exec(oneOutputMoeOp(input, gating, experts, bias, numExperts, topK, supplied));
        assertTrue(maxAbsDiff(expected[0], supplied) <= 1e-9, "output with the extra outputs allocated natively");

        // With the shape-function override the op runs with exactly the supplied output: the router probabilities, the
        // indices and the logits are not computed (nowhere to write them) and the output is still complete.
        INDArray overridden = Nd4j.create(DataType.DOUBLE, batch, seqLen, hidden);
        DynamicCustomOp op = oneOutputMoeOp(input, gating, experts, bias, numExperts, topK, overridden);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            op.setupOpContextFromCustomOp(ctx);
            ctx.shapeFunctionOverride(true);
            Nd4j.getExecutioner().exec(op, ctx);
        }
        assertTrue(maxAbsDiff(expected[0], overridden) <= 1e-9, "output when it is the only output");
    }

    /**
     * mixture_of_experts with softmax gating, no normalization, no router logits and only its output supplied; unlimited
     * capacity (no capacity argument).
     */
    private static DynamicCustomOp oneOutputMoeOp(INDArray input, INDArray gating, INDArray experts, INDArray bias,
                                                  int numExperts, int topK, INDArray output) {
        return DynamicCustomOp.builder("mixture_of_experts")
                .addInputs(input, gating, experts, bias)
                .addIntegerArguments(numExperts, topK, 0)
                .addBooleanArguments(true, false)
                .addOutputs(output)
                .build();
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("MoE - the SameDiff mixtureOfExperts returns the output, router probabilities and expert indices")
    public void testSameDiffMixtureOfExpertsReturnsTheThreeOutputs(Nd4jBackend backend) {
        Nd4j.getRandom().setSeed(12345);
        int batch = 2, seqLen = 3, hidden = 8, numExperts = 4, topK = 2;
        INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden);
        INDArray gating = Nd4j.randn(DataType.DOUBLE, hidden, numExperts);
        INDArray experts = Nd4j.randn(DataType.DOUBLE, numExperts, hidden, hidden).muli(0.3);

        SameDiff sd = SameDiff.create();
        SDVariable[] outputs = sd.nn.mixtureOfExperts(new String[]{"moeOutput", "moeProbs", "moeIndices"},
                sd.constant("moeInput", input), sd.constant("moeGating", gating), sd.constant("moeExperts", experts),
                numExperts, topK);
        assertEquals(3, outputs.length, "the Java op declares three outputs");

        Map<String, INDArray> result = sd.output(Collections.<String, INDArray>emptyMap(), "moeOutput", "moeProbs",
                "moeIndices");
        INDArray[] expected = moeReference(input, gating, experts, null, topK, false);
        assertMoeMatches("SameDiff", expected,
                new INDArray[]{result.get("moeOutput"), result.get("moeProbs"), result.get("moeIndices")}, 1e-9, false);
    }
}
