/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.nd4j.ggml.architecture;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The shared-expert ROUTER gate of {@code RoutedMoeFfn} against a straight-line double reference:
 * with the gate tensor {@code ffn_gate_inp_shexp.weight} present the shared experts' output is
 * {@code sigmoid(gate_inp_shexp . x) * down_shexp(silu(gate_shexp x) * up_shexp x)} (llama.cpp
 * {@code qwen35moe.cpp}'s form, which the qwen3next / qwen35moe trunks carry); without it the
 * output is the ungated sum the DeepSeek / GLM callers keep. The routed part is identical in
 * both, so the difference between the two graphs' outputs is the gate alone.
 *
 * <p>The routed formula is the one {@code DeepSeekGlmReferenceTest} states: softmax over all
 * experts, top-k selected (here top-2 of 2), the selected weights renormalized to sum to one.
 */
class RoutedMoeFfnSharedGatePieceTest {

    private static final int HIDDEN = 8;
    private static final int FF = 6;
    private static final int EXPERTS = 2;
    private static final int TOKENS = 2;
    private static final double TOLERANCE = 2e-4;

    /** The two tokens' input activations; both the graph feed and the reference read this. */
    private static final INDArray INPUT = weights(1, TOKENS, HIDDEN);

    private static float value(int phase, int i) {
        return (float) (0.35 * Math.sin(0.61 * i + 2.17 * phase + 0.3 * Math.cos(1.7 * i * phase)));
    }

    private static INDArray weights(long... shape) {
        long count = 1;
        for (long dim : shape) count *= dim;
        float[] data = new float[(int) count];
        for (int i = 0; i < count; i++) {
            data[i] = value((int) count, i);
        }
        return Nd4j.createFromArray(data).reshape(shape);
    }

    private static Map<String, INDArray> moeWeights(boolean withSharedGate) {
        Map<String, INDArray> tensors = new HashMap<>();
        tensors.put("blk.0.ffn_gate_inp.weight", weights(EXPERTS, HIDDEN));
        tensors.put("blk.0.ffn_gate_exps.weight", weights(EXPERTS, FF, HIDDEN));
        tensors.put("blk.0.ffn_up_exps.weight", weights(EXPERTS, FF, HIDDEN));
        tensors.put("blk.0.ffn_down_exps.weight", weights(EXPERTS, HIDDEN, FF));
        tensors.put("blk.0.ffn_gate_shexp.weight", weights(FF, HIDDEN));
        tensors.put("blk.0.ffn_up_shexp.weight", weights(FF, HIDDEN));
        tensors.put("blk.0.ffn_down_shexp.weight", weights(HIDDEN, FF));
        if (withSharedGate) {
            tensors.put("blk.0.ffn_gate_inp_shexp.weight", weights(1, HIDDEN));
        }
        return tensors;
    }

    private static ArchitectureConfig config() {
        return ArchitectureConfig.builder()
                .hiddenSize(HIDDEN)
                .numExperts(EXPERTS)
                .numExpertsPerToken(EXPERTS)
                .expertGatingFunc(ArchitectureConfig.EXPERT_GATING_SOFTMAX)
                .expertWeightsNorm(true)
                .build();
    }

    private static INDArray run(boolean withSharedGate) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("in", DataType.FLOAT, 1, TOKENS, HIDDEN);
        SDVariable out = RoutedMoeFfn.build(sd, input, 0, config(), moeWeights(withSharedGate),
                DataType.FLOAT);
        Map<String, INDArray> feeds = new HashMap<>();
        feeds.put("in", INPUT);
        return sd.output(feeds, out.name()).get(out.name());
    }

    // ---- straight-line double reference -----------------------------------------------------------------------

    private static double[] linear(double[] x, double[][] weight) {
        double[] y = new double[weight.length];
        for (int o = 0; o < weight.length; o++) {
            double sum = 0.0;
            for (int i = 0; i < x.length; i++) sum += weight[o][i] * x[i];
            y[o] = sum;
        }
        return y;
    }

    private static double silu(double z) {
        return z / (1.0 + Math.exp(-z));
    }

    private static double[] softmax(double[] scores) {
        double max = Double.NEGATIVE_INFINITY;
        for (double score : scores) max = Math.max(max, score);
        double sum = 0.0;
        double[] out = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            out[i] = Math.exp(scores[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < out.length; i++) out[i] /= sum;
        return out;
    }

    private static double[] vector(INDArray array) {
        double[] out = new double[(int) array.length()];
        for (int i = 0; i < out.length; i++) out[i] = array.getDouble(i);
        return out;
    }

    private static double[][] matrix(INDArray array) {
        double[][] out = new double[(int) array.size(0)][(int) array.size(1)];
        for (int i = 0; i < out.length; i++) {
            for (int j = 0; j < out[i].length; j++) {
                out[i][j] = array.getDouble(i, j);
            }
        }
        return out;
    }

    /** One expert's [rows][cols] slab of a stacked [experts, rows, cols] tensor. */
    private static double[][] slab(INDArray stack, int expert) {
        double[][] out = new double[(int) stack.size(1)][(int) stack.size(2)];
        for (int i = 0; i < out.length; i++) {
            for (int j = 0; j < out[i].length; j++) {
                out[i][j] = stack.getDouble(expert, i, j);
            }
        }
        return out;
    }

    private static double reference(double[] x, Map<String, INDArray> tensors, boolean withSharedGate) {
        double[][] router = matrix(tensors.get("blk.0.ffn_gate_inp.weight"));
        double[] logits = linear(x, router);
        double[] probs = softmax(logits);
        // top-2 of 2, renormalized: both weights sum to 1 by construction.
        double sum = probs[0] + probs[1];
        double[] routed = new double[HIDDEN];
        for (int e = 0; e < EXPERTS; e++) {
            double[] gate = linear(x, slab(tensors.get("blk.0.ffn_gate_exps.weight"), e));
            double[] up = linear(x, slab(tensors.get("blk.0.ffn_up_exps.weight"), e));
            double[] activated = new double[FF];
            for (int i = 0; i < FF; i++) activated[i] = silu(gate[i]) * up[i];
            double[] down = linear(activated, slab(tensors.get("blk.0.ffn_down_exps.weight"), e));
            for (int i = 0; i < HIDDEN; i++) routed[i] += (probs[e] / sum) * down[i];
        }
        double sharedGate = 1.0;
        if (withSharedGate) {
            double[] gateRouter = vector(tensors.get("blk.0.ffn_gate_inp_shexp.weight"));
            double logit = 0.0;
            for (int i = 0; i < x.length; i++) logit += gateRouter[i] * x[i];
            sharedGate = 1.0 / (1.0 + Math.exp(-logit));
        }
        double[] sGate = linear(x, matrix(tensors.get("blk.0.ffn_gate_shexp.weight")));
        double[] sUp = linear(x, matrix(tensors.get("blk.0.ffn_up_shexp.weight")));
        double[] sActivated = new double[FF];
        for (int i = 0; i < FF; i++) sActivated[i] = silu(sGate[i]) * sUp[i];
        double[] sDown = linear(sActivated, matrix(tensors.get("blk.0.ffn_down_shexp.weight")));
        for (int i = 0; i < HIDDEN; i++) routed[i] += sharedGate * sDown[i];
        return routed[0];
    }

    private static void assertTokenMatches(double[] x, Map<String, INDArray> tensors, boolean withSharedGate,
            INDArray actual, int token, String context) {
        double expected = reference(x, tensors, withSharedGate);
        double got = actual.getDouble(0, token, 0);
        assertEquals(expected, got, TOLERANCE, context + " at token " + token);
    }

    @Test
    void sharedGateAbsentMatchesTheUngatedReference() {
        INDArray actual = run(false);
        for (int token = 0; token < TOKENS; token++) {
            double[] x = new double[HIDDEN];
            for (int i = 0; i < HIDDEN; i++) x[i] = INPUT.getDouble(0, token, i);
            assertTokenMatches(x, moeWeights(false), false, actual, token, "ungated");
        }
    }

    @Test
    void sharedGatePresentMatchesTheGatedReference() {
        INDArray actual = run(true);
        for (int token = 0; token < TOKENS; token++) {
            double[] x = new double[HIDDEN];
            for (int i = 0; i < HIDDEN; i++) x[i] = INPUT.getDouble(0, token, i);
            assertTokenMatches(x, moeWeights(true), true, actual, token, "gated");
        }
    }

    /** The gate changes the result: the two graphs differ at the same operands (not a no-op edit). */
    @Test
    void theGateChangesTheOutput() {
        INDArray ungated = run(false);
        INDArray gated = run(true);
        boolean differs = false;
        for (int token = 0; token < TOKENS && !differs; token++) {
            for (int i = 0; i < HIDDEN && !differs; i++) {
                differs = ungated.getDouble(0, token, i) != gated.getDouble(0, token, i);
            }
        }
        assertTrue(differs, "the two shared-expert forms are identical, so the gate case is vacuous");
    }
}
