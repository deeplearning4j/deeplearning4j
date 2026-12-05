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

package org.nd4j.ggml.architecture;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import org.eclipse.deeplearning4j.llm.generation.DecoderInputBuilder;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

/**
 * The DeepSeek-V3 (multi-head latent attention, YaRN, sigmoid-gated grouped MoE) and GLM-4.5 (grouped-query
 * attention with bias, per-head QK norm, partial split-half RoPE) trunk pieces compared against independent
 * straight-line double-precision implementations of the reference models (HF {@code DeepseekV3Attention},
 * {@code DeepseekV3TopkRouter} / {@code Glm4MoeTopkRouter}, {@code Glm4MoeAttention}). The reference
 * attention is NOT absorbed: it expands the latent with the raw {@code kv_b} matrix per key position, which
 * independently checks the absorbed formulation, the {@code attn_k_b} / {@code attn_v_b} GGUF layouts, the
 * RoPE pairing, the YaRN tables and the softmax scale of the graph.
 */
@DisplayName("DeepSeek-V3 / GLM-4.5 trunk numerics against reference implementations")
class DeepSeekGlmReferenceTest {

    private static final int HIDDEN = 8;
    private static final int VOCAB = 16;
    private static final int HEADS = 2;
    private static final int DENSE_FF = 12;
    private static final int[] IDS = {3, 7, 11};
    private static final long MAX_KV = IDS.length + 5L;
    private static final double TOLERANCE = 2e-4;

    // DeepSeek-V3 latent attention
    private static final int Q_LORA = 4;
    private static final int KV_LORA = 4;
    private static final int NOPE = 2;
    private static final int ROPE = 4;
    private static final int QK = NOPE + ROPE;
    private static final int VALUE = 3;
    private static final float YARN_FACTOR = 4.0f;
    private static final int YARN_ORIGINAL_CONTEXT = 8;
    private static final float YARN_LOG_MULTIPLIER = 0.1f;
    private static final float DEEPSEEK_EPS = 1e-6f;
    private static final float DEEPSEEK_BASE = 10000.0f;

    // GLM-4.5 grouped-query attention
    private static final int GLM_KV_HEADS = 1;
    private static final int GLM_HEAD_DIM = 4;
    private static final int GLM_ROTARY = 2;
    private static final float GLM_EPS = 1e-5f;
    private static final float GLM_BASE = 10000.0f;

    // ========================================================================
    // Deterministic synthetic weights
    // ========================================================================

    private static final class Weights {
        private final Map<String, INDArray> tensors = new HashMap<>();
        private int phase = 1;

        INDArray random(double amplitude, long... shape) {
            long count = 1;
            for (long dim : shape) {
                count *= dim;
            }
            float[] data = new float[(int) count];
            int tensorPhase = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (amplitude * Math.sin(0.61 * i + 2.17 * tensorPhase
                        + 0.3 * Math.cos(1.7 * i * tensorPhase)));
            }
            return Nd4j.createFromArray(data).reshape(shape);
        }

        void put(String name, INDArray tensor) {
            tensors.put(name, tensor);
        }

        void proj(String name, long... shape) {
            put(name, random(0.35, shape));
        }

        void bias(String name, long size) {
            put(name, random(0.1, size));
        }

        void norm(String name, long size) {
            float[] data = new float[(int) size];
            int tensorPhase = phase++;
            for (int i = 0; i < data.length; i++) {
                data[i] = (float) (1.0 + 0.1 * Math.sin(1.3 * i + tensorPhase));
            }
            put(name, Nd4j.createFromArray(data));
        }
    }

    // ========================================================================
    // Reference primitives (double precision, no shared code with the graph)
    // ========================================================================

    private static double[][] matrix(INDArray array) {
        double[][] out = new double[(int) array.size(0)][(int) array.size(1)];
        for (int i = 0; i < out.length; i++) {
            for (int j = 0; j < out[i].length; j++) {
                out[i][j] = array.getDouble(i, j);
            }
        }
        return out;
    }

    private static double[] vector(INDArray array) {
        double[] out = new double[(int) array.length()];
        for (int i = 0; i < out.length; i++) {
            out[i] = array.getDouble(i);
        }
        return out;
    }

    /** One expert's {@code [rows][cols]} matrix of a stacked {@code [experts, rows, cols]} tensor. */
    private static double[][] slab(INDArray stack, int expert) {
        double[][] out = new double[(int) stack.size(1)][(int) stack.size(2)];
        for (int i = 0; i < out.length; i++) {
            for (int j = 0; j < out[i].length; j++) {
                out[i][j] = stack.getDouble(expert, i, j);
            }
        }
        return out;
    }

    /** {@code y = W x} for a GGUF {@code [out][in]} weight. */
    private static double[] linear(double[] x, double[][] weight) {
        double[] y = new double[weight.length];
        for (int o = 0; o < weight.length; o++) {
            double sum = 0.0;
            for (int i = 0; i < x.length; i++) {
                sum += weight[o][i] * x[i];
            }
            y[o] = sum;
        }
        return y;
    }

    private static double[] rmsNorm(double[] x, double[] gamma, double eps) {
        double meanSquare = 0.0;
        for (double value : x) {
            meanSquare += value * value;
        }
        meanSquare /= x.length;
        double inverse = 1.0 / Math.sqrt(meanSquare + eps);
        double[] y = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            y[i] = x[i] * inverse * gamma[i];
        }
        return y;
    }

    private static double silu(double z) {
        return z / (1.0 + Math.exp(-z));
    }

    private static double[] softmax(double[] scores) {
        double max = Double.NEGATIVE_INFINITY;
        for (double score : scores) {
            max = Math.max(max, score);
        }
        double sum = 0.0;
        double[] out = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            out[i] = Math.exp(scores[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= sum;
        }
        return out;
    }

    /** Indices of the {@code k} largest scores among the eligible entries (repeated arg-max). */
    private static int[] topIndices(double[] scores, boolean[] eligible, int k) {
        boolean[] taken = new boolean[scores.length];
        int[] chosen = new int[k];
        for (int n = 0; n < k; n++) {
            int best = -1;
            for (int i = 0; i < scores.length; i++) {
                if (eligible[i] && !taken[i] && (best < 0 || scores[i] > scores[best])) {
                    best = i;
                }
            }
            chosen[n] = best;
            taken[best] = true;
        }
        return chosen;
    }

    /** YaRN-blended inverse frequencies as HF {@code _compute_yarn_parameters} defines them. */
    private static double[] referenceYarn(int dim, double base, double factor, int originalContext,
            double betaFast, double betaSlow) {
        int pairs = dim / 2;
        double[] extrapolation = new double[pairs];
        for (int i = 0; i < pairs; i++) {
            extrapolation[i] = 1.0 / Math.pow(base, 2.0 * i / dim);
        }
        if (factor <= 1.0) {
            return extrapolation;
        }
        double low = Math.max(Math.floor(correctionDim(betaFast, dim, base, originalContext)), 0.0);
        double high = Math.min(Math.ceil(correctionDim(betaSlow, dim, base, originalContext)), dim - 1.0);
        if (low == high) {
            high += 0.001;
        }
        double[] inverse = new double[pairs];
        for (int i = 0; i < pairs; i++) {
            double ramp = Math.min(1.0, Math.max(0.0, (i - low) / (high - low)));
            double extrapolationMask = 1.0 - ramp;
            double interpolation = extrapolation[i] / factor;
            inverse[i] = interpolation * (1.0 - extrapolationMask) + extrapolation[i] * extrapolationMask;
        }
        return inverse;
    }

    private static double correctionDim(double rotations, int dim, double base, int originalContext) {
        return dim * Math.log(originalContext / (rotations * 2.0 * Math.PI)) / (2.0 * Math.log(base));
    }

    /** Rotate adjacent pairs (2i, 2i+1): ggml NORM / DeepSeek's de-interleaved rotate_half. */
    private static void rotateAdjacent(double[] v, int offset, int position, double[] inverse) {
        for (int i = 0; i < inverse.length; i++) {
            double theta = position * inverse[i];
            double cos = Math.cos(theta);
            double sin = Math.sin(theta);
            double a = v[offset + 2 * i];
            double b = v[offset + 2 * i + 1];
            v[offset + 2 * i] = a * cos - b * sin;
            v[offset + 2 * i + 1] = a * sin + b * cos;
        }
    }

    /** Rotate split-half pairs (i, i + rotary/2) of the first {@code rotary} dims: ggml NEOX / HF rotate_half. */
    private static void rotateSplitHalf(double[] v, int offset, int position, int rotary, double base) {
        int half = rotary / 2;
        for (int i = 0; i < half; i++) {
            double theta = position / Math.pow(base, 2.0 * i / rotary);
            double cos = Math.cos(theta);
            double sin = Math.sin(theta);
            double a = v[offset + i];
            double b = v[offset + i + half];
            v[offset + i] = a * cos - b * sin;
            v[offset + i + half] = b * cos + a * sin;
        }
    }

    // ========================================================================
    // Graph helpers
    // ========================================================================

    private static ConversionOptions options() {
        return ConversionOptions.builder().targetDataType(DataType.FLOAT).build();
    }

    /** Placeholders of a one-layer trunk in the production prefill configuration (empty KV caches). */
    private static Map<String, INDArray> prefillPlaceholders() {
        Map<String, INDArray> placeholders = new HashMap<>();
        long[] ids = new long[IDS.length];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = IDS[i];
        }
        placeholders.put("input_ids", Nd4j.createFromArray(new long[][] {ids}));
        placeholders.put("position_offset", Nd4j.scalar(DataType.INT64, 0L));
        placeholders.put("cache_position", Nd4j.scalar(DataType.INT64, 0L));
        placeholders.put("actual_sequence_length", Nd4j.scalar(DataType.INT64, (long) IDS.length));
        placeholders.put("_causal_mask",
                DecoderInputBuilder.buildInGraphCausalMask(IDS.length, MAX_KV, DataType.FLOAT));
        placeholders.put("past_key_values.0.key", Nd4j.empty(DataType.FLOAT));
        placeholders.put("past_key_values.0.value", Nd4j.empty(DataType.FLOAT));
        return placeholders;
    }

    private static void assertMatchesReference(String what, INDArray actual, double[][] expected) {
        assertEquals(1, actual.size(0), what + " batch");
        assertEquals(expected.length, actual.size(1), what + " sequence");
        assertEquals(expected[0].length, actual.size(2), what + " width");
        double worst = 0.0;
        for (int t = 0; t < expected.length; t++) {
            for (int d = 0; d < expected[t].length; d++) {
                double diff = Math.abs(actual.getDouble(0, t, d) - expected[t][d]);
                worst = Math.max(worst, diff);
                assertTrue(diff <= TOLERANCE, what + "[" + t + "][" + d + "] graph="
                        + actual.getDouble(0, t, d) + " reference=" + expected[t][d] + " diff=" + diff);
            }
        }
        assertTrue(worst >= 0.0);
    }

    // ========================================================================
    // Routed MoE
    // ========================================================================

    /** HF Deepseek/Glm4Moe top-k router + experts + shared expert, one token at a time. */
    private static double[] referenceMoe(double[] x, Map<String, INDArray> weights, String prefix, int experts,
            int topK, int gating, boolean normalize, double scale, int groups, int groupsUsed, boolean shared) {
        double[] logits = linear(x, matrix(weights.get(prefix + ".ffn_gate_inp.weight")));
        double[] probs = new double[experts];
        if (gating == ArchitectureConfig.EXPERT_GATING_SIGMOID) {
            for (int e = 0; e < experts; e++) {
                probs[e] = 1.0 / (1.0 + Math.exp(-logits[e]));
            }
        } else {
            probs = softmax(logits);
        }
        double[] selection = probs.clone();
        INDArray correction = weights.get(prefix + ".exp_probs_b.bias");
        if (correction != null) {
            for (int e = 0; e < experts; e++) {
                selection[e] += correction.getDouble(e);
            }
        }
        boolean[] eligible = new boolean[experts];
        Arrays.fill(eligible, true);
        if (groups > 1) {
            int perGroup = experts / groups;
            double[] groupScore = new double[groups];
            for (int g = 0; g < groups; g++) {
                double best = Double.NEGATIVE_INFINITY;
                double second = Double.NEGATIVE_INFINITY;
                for (int j = 0; j < perGroup; j++) {
                    double score = selection[g * perGroup + j];
                    if (score > best) {
                        second = best;
                        best = score;
                    } else if (score > second) {
                        second = score;
                    }
                }
                groupScore[g] = best + second;
            }
            boolean[] allGroups = new boolean[groups];
            Arrays.fill(allGroups, true);
            int[] kept = topIndices(groupScore, allGroups, groupsUsed);
            Arrays.fill(eligible, false);
            for (int group : kept) {
                for (int j = 0; j < perGroup; j++) {
                    eligible[group * perGroup + j] = true;
                }
            }
        }
        double[] routing = new double[experts];
        for (int e : topIndices(selection, eligible, topK)) {
            routing[e] = probs[e];
        }
        if (normalize) {
            double sum = 0.0;
            for (double value : routing) {
                sum += value;
            }
            for (int e = 0; e < experts; e++) {
                routing[e] /= sum + 1e-20;
            }
        }
        if (scale != 0.0 && scale != 1.0) {
            for (int e = 0; e < experts; e++) {
                routing[e] *= scale;
            }
        }
        double[] out = new double[x.length];
        for (int e = 0; e < experts; e++) {
            if (routing[e] == 0.0) {
                continue;
            }
            double[] expert = swiglu(x, slab(weights.get(prefix + ".ffn_gate_exps.weight"), e),
                    slab(weights.get(prefix + ".ffn_up_exps.weight"), e),
                    slab(weights.get(prefix + ".ffn_down_exps.weight"), e));
            for (int d = 0; d < out.length; d++) {
                out[d] += routing[e] * expert[d];
            }
        }
        if (shared) {
            double[] expert = swiglu(x, matrix(weights.get(prefix + ".ffn_gate_shexp.weight")),
                    matrix(weights.get(prefix + ".ffn_up_shexp.weight")),
                    matrix(weights.get(prefix + ".ffn_down_shexp.weight")));
            for (int d = 0; d < out.length; d++) {
                out[d] += expert[d];
            }
        }
        return out;
    }

    private static double[] swiglu(double[] x, double[][] gate, double[][] up, double[][] down) {
        double[] gated = linear(x, gate);
        double[] upped = linear(x, up);
        double[] activated = new double[gated.length];
        for (int i = 0; i < activated.length; i++) {
            activated[i] = silu(gated[i]) * upped[i];
        }
        return linear(activated, down);
    }

    private static void checkRoutedMoe(int experts, int topK, int gating, boolean normalize, float scale,
            int groups, int groupsUsed, boolean shared, boolean biased) {
        int expertFf = 6;
        Weights w = new Weights();
        String prefix = "blk.0";
        w.proj(prefix + ".ffn_gate_inp.weight", experts, HIDDEN);
        if (biased) {
            // Alternating +/-2 dominates the SELECTION; the combine weights must stay the unbiased probabilities.
            float[] bias = new float[experts];
            for (int e = 0; e < experts; e++) {
                bias[e] = e % 2 == 0 ? 2.0f : -2.0f;
            }
            w.put(prefix + ".exp_probs_b.bias", Nd4j.createFromArray(bias));
        }
        w.proj(prefix + ".ffn_gate_exps.weight", experts, expertFf, HIDDEN);
        w.proj(prefix + ".ffn_up_exps.weight", experts, expertFf, HIDDEN);
        w.proj(prefix + ".ffn_down_exps.weight", experts, HIDDEN, expertFf);
        if (shared) {
            w.proj(prefix + ".ffn_gate_shexp.weight", expertFf, HIDDEN);
            w.proj(prefix + ".ffn_up_shexp.weight", expertFf, HIDDEN);
            w.proj(prefix + ".ffn_down_shexp.weight", HIDDEN, expertFf);
        }
        ArchitectureConfig config = ArchitectureConfig.builder()
                .numLayers(1)
                .hiddenSize(HIDDEN)
                .numExperts(experts)
                .numExpertsPerToken(topK)
                .numSharedExperts(shared ? 1 : 0)
                .expertGatingFunc(gating)
                .expertWeightsNorm(normalize)
                .expertWeightsScale(scale)
                .expertGroupCount(groups)
                .expertGroupUsedCount(groupsUsed)
                .build();

        int tokens = 5;
        INDArray input = w.random(0.9, 1, tokens, HIDDEN);
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, -1, HIDDEN);
        SDVariable out = RoutedMoeFfn.build(sd, x, 0, config, w.tensors, DataType.FLOAT);
        INDArray actual = sd.output(Collections.singletonMap("x", input), out.name()).get(out.name());

        double[][] expected = new double[tokens][];
        for (int t = 0; t < tokens; t++) {
            double[] row = new double[HIDDEN];
            for (int d = 0; d < HIDDEN; d++) {
                row[d] = input.getDouble(0, t, d);
            }
            expected[t] = referenceMoe(row, w.tensors, prefix, experts, topK, gating, normalize, scale, groups,
                    groupsUsed, shared);
        }
        assertMatchesReference("routed MoE", actual, expected);
    }

    @Test
    @DisplayName("routed MoE: sigmoid gating, correction bias for selection only, group-limited top-k, "
            + "normalized and scaled weights, shared expert")
    void routedMoeSigmoidGroupedMatchesReference() {
        checkRoutedMoe(8, 3, ArchitectureConfig.EXPERT_GATING_SIGMOID, true, 2.5f, 4, 2, true, true);
    }

    @Test
    @DisplayName("routed MoE: sigmoid gating without groups, bias or scale (GLM-4.5-Air style)")
    void routedMoeSigmoidPlainMatchesReference() {
        checkRoutedMoe(8, 4, ArchitectureConfig.EXPERT_GATING_SIGMOID, true, 1.0f, 1, 1, true, false);
    }

    @Test
    @DisplayName("routed MoE: softmax gating, raw top-k weights, no shared expert (DeepSeek-V2 style)")
    void routedMoeSoftmaxMatchesReference() {
        checkRoutedMoe(4, 2, ArchitectureConfig.EXPERT_GATING_SOFTMAX, false, 1.0f, 1, 1, false, false);
    }

    // ========================================================================
    // YaRN and softmax scale
    // ========================================================================

    @Test
    @DisplayName("DeepSeek-V3 YaRN inverse frequencies and softmax scale match the HF formulas")
    void yarnTablesAndScaleMatchReference() {
        // DeepSeek-V3 config.json: dims 64, base 10000, factor 40, original 4096, beta 32/1, mscale_all_dim 1.
        ArchitectureConfig scaled = ArchitectureConfig.builder()
                .ropeDimensionCount(64)
                .ropeFreqBase(10000.0f)
                .ropeScalingFactor(40.0f)
                .ropeOriginalContextLength(4096)
                .contextLength(163840)
                .keyLengthMla(192)
                .ropeYarnLogMultiplier(0.1f)
                .build();
        double[] expected = referenceYarn(64, 10000.0, 40.0, 4096, 32.0, 1.0);
        float[] actual = DeepSeek2Architecture.yarnInverseFrequencies(scaled);
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], expected[i] * 1e-5, "YaRN inverse frequency " + i);
        }
        assertEquals(1.0, actual[0], 1e-7, "the fastest pair is pure extrapolation");
        assertEquals(Math.pow(10000.0, -62.0 / 64.0) / 40.0, actual[31], 1e-9,
                "the slowest pairs are pure interpolation (divided by the factor)");

        // HF: softmax_scale = qk_head_dim^-0.5 * yarn_get_mscale(40, 1.0)^2, mscale = 0.1 * ln(40) + 1.
        double mscale = 1.0 + 0.1 * Math.log(40.0);
        assertEquals(mscale * mscale / Math.sqrt(192.0), DeepSeek2Architecture.attentionScale(scaled), 1e-7);

        ArchitectureConfig plain = ArchitectureConfig.builder()
                .ropeDimensionCount(64)
                .ropeFreqBase(10000.0f)
                .keyLengthMla(192)
                .build();
        float[] unscaled = DeepSeek2Architecture.yarnInverseFrequencies(plain);
        for (int i = 0; i < unscaled.length; i++) {
            assertEquals(Math.pow(10000.0, -2.0 * i / 64.0), unscaled[i], Math.pow(10000.0, -2.0 * i / 64.0) * 1e-5);
        }
        assertEquals(1.0 / Math.sqrt(192.0), DeepSeek2Architecture.attentionScale(plain), 1e-9,
                "without YaRN the scale is 1/sqrt(qk_nope + qk_rope)");
    }

    // ========================================================================
    // DeepSeek-V3 multi-head latent attention
    // ========================================================================

    /** {@code queryLora = false} is the DeepSeek-V2-Lite layout: no {@code q_lora_rank}, one {@code attn_q}. */
    private static GGMLMetadata deepSeekMetadata(boolean queryLora) {
        Map<String, Object> raw = new HashMap<>();
        raw.put("deepseek2.attention.kv_lora_rank", KV_LORA);
        if (queryLora) {
            raw.put("deepseek2.attention.q_lora_rank", Q_LORA);
        }
        raw.put("deepseek2.attention.key_length_mla", QK);
        raw.put("deepseek2.attention.value_length_mla", VALUE);
        raw.put("deepseek2.expert_feed_forward_length", 6);
        raw.put("deepseek2.expert_shared_count", 1);
        raw.put("deepseek2.leading_dense_block_count", 1);
        raw.put("deepseek2.expert_gating_func", ArchitectureConfig.EXPERT_GATING_SIGMOID);
        raw.put("deepseek2.rope.scaling.type", "yarn");
        raw.put("deepseek2.rope.scaling.factor", YARN_FACTOR);
        raw.put("deepseek2.rope.scaling.original_context_length", YARN_ORIGINAL_CONTEXT);
        raw.put("deepseek2.rope.scaling.yarn_log_multiplier", YARN_LOG_MULTIPLIER);
        return GGMLMetadata.builder()
                .architecture("deepseek2")
                .numLayers(1)
                .hiddenSize(HIDDEN)
                .intermediateSize(DENSE_FF)
                .numAttentionHeads(HEADS)
                .numKVHeads(1)
                .contextLength(32)
                .vocabSize(VOCAB)
                .layerNormEpsilon(DEEPSEEK_EPS)
                .ropeFreqBase(DEEPSEEK_BASE)
                .ropeDimensionCount(ROPE)
                .expertCount(4)
                .expertUsedCount(2)
                .rawMetadata(raw)
                .build();
    }

    private static Weights deepSeekWeights(INDArray kvB, boolean unsplit, boolean queryLora) {
        Weights w = new Weights();
        w.proj("token_embd.weight", VOCAB, HIDDEN);
        w.norm("output_norm.weight", HIDDEN);
        w.proj("output.weight", VOCAB, HIDDEN);
        w.norm("blk.0.attn_norm.weight", HIDDEN);
        if (queryLora) {
            w.proj("blk.0.attn_q_a.weight", Q_LORA, HIDDEN);
            w.norm("blk.0.attn_q_a_norm.weight", Q_LORA);
            w.proj("blk.0.attn_q_b.weight", (long) HEADS * QK, Q_LORA);
        } else {
            w.proj("blk.0.attn_q.weight", (long) HEADS * QK, HIDDEN);
        }
        w.proj("blk.0.attn_kv_a_mqa.weight", KV_LORA + ROPE, HIDDEN);
        w.norm("blk.0.attn_kv_a_norm.weight", KV_LORA);
        if (unsplit) {
            w.put("blk.0.attn_kv_b.weight", kvB);
        } else {
            // GGUF attn_k_b [heads, kv_lora, nope] and attn_v_b [heads, value, kv_lora] (llama.cpp deepseek2.cpp).
            float[][][] keyUp = new float[HEADS][KV_LORA][NOPE];
            float[][][] valueUp = new float[HEADS][VALUE][KV_LORA];
            for (int h = 0; h < HEADS; h++) {
                for (int r = 0; r < KV_LORA; r++) {
                    for (int n = 0; n < NOPE; n++) {
                        keyUp[h][r][n] = kvB.getFloat(h * (NOPE + VALUE) + n, r);
                    }
                }
                for (int v = 0; v < VALUE; v++) {
                    for (int r = 0; r < KV_LORA; r++) {
                        valueUp[h][v][r] = kvB.getFloat(h * (NOPE + VALUE) + NOPE + v, r);
                    }
                }
            }
            w.put("blk.0.attn_k_b.weight", Nd4j.createFromArray(keyUp));
            w.put("blk.0.attn_v_b.weight", Nd4j.createFromArray(valueUp));
        }
        w.proj("blk.0.attn_output.weight", HIDDEN, (long) HEADS * VALUE);
        w.norm("blk.0.ffn_norm.weight", HIDDEN);
        w.proj("blk.0.ffn_gate.weight", DENSE_FF, HIDDEN);
        w.proj("blk.0.ffn_up.weight", DENSE_FF, HIDDEN);
        w.proj("blk.0.ffn_down.weight", HIDDEN, DENSE_FF);
        return w;
    }

    /** HF DeepseekV3Attention with the latent EXPANDED through kv_b per key position (no absorption). */
    private static double[][] referenceMla(Weights w, INDArray kvBArray, boolean queryLora) {
        int seq = IDS.length;
        Map<String, INDArray> t = w.tensors;
        double[][] embedding = matrix(t.get("token_embd.weight"));
        double[] attnNorm = vector(t.get("blk.0.attn_norm.weight"));
        double[][] queryDown = queryLora ? matrix(t.get("blk.0.attn_q_a.weight")) : null;
        double[] queryNorm = queryLora ? vector(t.get("blk.0.attn_q_a_norm.weight")) : null;
        double[][] queryUp = matrix(t.get(queryLora ? "blk.0.attn_q_b.weight" : "blk.0.attn_q.weight"));
        double[][] latentDown = matrix(t.get("blk.0.attn_kv_a_mqa.weight"));
        double[] latentNorm = vector(t.get("blk.0.attn_kv_a_norm.weight"));
        double[][] kvB = matrix(kvBArray);
        double[][] output = matrix(t.get("blk.0.attn_output.weight"));

        double[] inverse = referenceYarn(ROPE, DEEPSEEK_BASE, YARN_FACTOR, YARN_ORIGINAL_CONTEXT, 32.0, 1.0);
        double mscale = 1.0 + YARN_LOG_MULTIPLIER * Math.log(YARN_FACTOR);
        double scale = mscale * mscale / Math.sqrt(QK);

        double[][][] queryNopePart = new double[seq][HEADS][NOPE];
        double[][][] queryRopePart = new double[seq][HEADS][ROPE];
        double[][] keyRopePart = new double[seq][];
        double[][][] keyNopePart = new double[seq][HEADS][NOPE];
        double[][][] valuePart = new double[seq][HEADS][VALUE];
        for (int pos = 0; pos < seq; pos++) {
            double[] x = rmsNorm(embedding[IDS[pos]], attnNorm, DEEPSEEK_EPS);
            double[] q = queryLora
                    ? linear(rmsNorm(linear(x, queryDown), queryNorm, DEEPSEEK_EPS), queryUp)
                    : linear(x, queryUp);
            double[] latentAndRope = linear(x, latentDown);
            double[] latent = rmsNorm(Arrays.copyOfRange(latentAndRope, 0, KV_LORA), latentNorm, DEEPSEEK_EPS);
            double[] ropeKey = Arrays.copyOfRange(latentAndRope, KV_LORA, KV_LORA + ROPE);
            rotateAdjacent(ropeKey, 0, pos, inverse);
            keyRopePart[pos] = ropeKey;
            double[] expanded = linear(latent, kvB);
            for (int h = 0; h < HEADS; h++) {
                System.arraycopy(q, h * QK, queryNopePart[pos][h], 0, NOPE);
                System.arraycopy(q, h * QK + NOPE, queryRopePart[pos][h], 0, ROPE);
                rotateAdjacent(queryRopePart[pos][h], 0, pos, inverse);
                System.arraycopy(expanded, h * (NOPE + VALUE), keyNopePart[pos][h], 0, NOPE);
                System.arraycopy(expanded, h * (NOPE + VALUE) + NOPE, valuePart[pos][h], 0, VALUE);
            }
        }

        double[][] result = new double[seq][];
        for (int pos = 0; pos < seq; pos++) {
            double[] flat = new double[HEADS * VALUE];
            for (int h = 0; h < HEADS; h++) {
                double[] scores = new double[pos + 1];
                for (int key = 0; key <= pos; key++) {
                    double dot = 0.0;
                    for (int n = 0; n < NOPE; n++) {
                        dot += queryNopePart[pos][h][n] * keyNopePart[key][h][n];
                    }
                    for (int j = 0; j < ROPE; j++) {
                        dot += queryRopePart[pos][h][j] * keyRopePart[key][j];
                    }
                    scores[key] = dot * scale;
                }
                double[] probs = softmax(scores);
                for (int v = 0; v < VALUE; v++) {
                    double sum = 0.0;
                    for (int key = 0; key <= pos; key++) {
                        sum += probs[key] * valuePart[key][h][v];
                    }
                    flat[h * VALUE + v] = sum;
                }
            }
            result[pos] = linear(flat, output);
        }
        return result;
    }

    private static void checkLatentAttention(boolean unsplitKvB, boolean queryLora) {
        Weights seed = new Weights();
        // The raw kv_b matrix is drawn FIRST so both layouts derive from the same numbers.
        INDArray kvB = seed.random(0.35, (long) HEADS * (NOPE + VALUE), KV_LORA);
        Weights w = deepSeekWeights(kvB, unsplitKvB, queryLora);
        SameDiff sd = new DeepSeek2Architecture().buildGraph(deepSeekMetadata(queryLora), w.tensors, options());
        INDArray actual = sd.output(prefillPlaceholders(), "attn_proj_0").get("attn_proj_0");
        String label = (unsplitKvB ? "MLA (attn_kv_b" : "MLA (attn_k_b/attn_v_b")
                + (queryLora ? ", q_a/q_b)" : ", attn_q)");
        assertMatchesReference(label, actual, referenceMla(w, kvB, queryLora));
    }

    @Test
    @DisplayName("DeepSeek-V3 latent attention (absorbed, attn_k_b/attn_v_b) equals the expanded HF reference")
    void latentAttentionSplitLayoutMatchesReference() {
        checkLatentAttention(false, true);
    }

    @Test
    @DisplayName("DeepSeek-V3 latent attention from the legacy unsplit attn_kv_b equals the expanded HF reference")
    void latentAttentionUnsplitLayoutMatchesReference() {
        checkLatentAttention(true, true);
    }

    @Test
    @DisplayName("DeepSeek-V2-Lite latent attention (no q_lora_rank, single attn_q) equals the expanded HF reference")
    void latentAttentionWithoutQueryLoraMatchesReference() {
        checkLatentAttention(false, false);
    }

    // ========================================================================
    // GLM-4.5 grouped-query attention
    // ========================================================================

    private static GGMLMetadata glmMetadata() {
        Map<String, Object> raw = new HashMap<>();
        raw.put("glm4moe.expert_feed_forward_length", 6);
        raw.put("glm4moe.expert_shared_count", 1);
        raw.put("glm4moe.leading_dense_block_count", 1);
        return GGMLMetadata.builder()
                .architecture("glm4moe")
                .numLayers(1)
                .hiddenSize(HIDDEN)
                .intermediateSize(DENSE_FF)
                .numAttentionHeads(HEADS)
                .numKVHeads(GLM_KV_HEADS)
                .contextLength(32)
                .vocabSize(VOCAB)
                .layerNormEpsilon(GLM_EPS)
                .ropeFreqBase(GLM_BASE)
                .ropeDimensionCount(GLM_ROTARY)
                .attentionKeyLength(GLM_HEAD_DIM)
                .expertCount(4)
                .expertUsedCount(2)
                .rawMetadata(raw)
                .build();
    }

    private static Weights glmWeights() {
        Weights w = new Weights();
        w.proj("token_embd.weight", VOCAB, HIDDEN);
        w.norm("output_norm.weight", HIDDEN);
        w.norm("blk.0.attn_norm.weight", HIDDEN);
        w.proj("blk.0.attn_q.weight", (long) HEADS * GLM_HEAD_DIM, HIDDEN);
        w.bias("blk.0.attn_q.bias", (long) HEADS * GLM_HEAD_DIM);
        w.proj("blk.0.attn_k.weight", (long) GLM_KV_HEADS * GLM_HEAD_DIM, HIDDEN);
        w.bias("blk.0.attn_k.bias", (long) GLM_KV_HEADS * GLM_HEAD_DIM);
        w.proj("blk.0.attn_v.weight", (long) GLM_KV_HEADS * GLM_HEAD_DIM, HIDDEN);
        w.bias("blk.0.attn_v.bias", (long) GLM_KV_HEADS * GLM_HEAD_DIM);
        w.norm("blk.0.attn_q_norm.weight", GLM_HEAD_DIM);
        w.norm("blk.0.attn_k_norm.weight", GLM_HEAD_DIM);
        w.proj("blk.0.attn_output.weight", HIDDEN, (long) HEADS * GLM_HEAD_DIM);
        w.norm("blk.0.post_attention_norm.weight", HIDDEN);
        w.proj("blk.0.ffn_gate.weight", DENSE_FF, HIDDEN);
        w.proj("blk.0.ffn_up.weight", DENSE_FF, HIDDEN);
        w.proj("blk.0.ffn_down.weight", HIDDEN, DENSE_FF);
        return w;
    }

    /** HF Glm4MoeAttention: QKV bias, per-head RMSNorm of Q and K, partial rotate_half RoPE, GQA, 1/sqrt(d). */
    private static double[][] referenceGlmAttention(Weights w) {
        int seq = IDS.length;
        Map<String, INDArray> t = w.tensors;
        double[][] embedding = matrix(t.get("token_embd.weight"));
        double[] attnNorm = vector(t.get("blk.0.attn_norm.weight"));
        double[][] queryProj = matrix(t.get("blk.0.attn_q.weight"));
        double[] queryBias = vector(t.get("blk.0.attn_q.bias"));
        double[][] keyProj = matrix(t.get("blk.0.attn_k.weight"));
        double[] keyBias = vector(t.get("blk.0.attn_k.bias"));
        double[][] valueProj = matrix(t.get("blk.0.attn_v.weight"));
        double[] valueBias = vector(t.get("blk.0.attn_v.bias"));
        double[] queryNorm = vector(t.get("blk.0.attn_q_norm.weight"));
        double[] keyNorm = vector(t.get("blk.0.attn_k_norm.weight"));
        double[][] output = matrix(t.get("blk.0.attn_output.weight"));

        double[][][] queries = new double[seq][HEADS][];
        double[][][] keys = new double[seq][GLM_KV_HEADS][];
        double[][][] values = new double[seq][GLM_KV_HEADS][];
        for (int pos = 0; pos < seq; pos++) {
            double[] x = rmsNorm(embedding[IDS[pos]], attnNorm, GLM_EPS);
            double[] q = linear(x, queryProj);
            double[] k = linear(x, keyProj);
            double[] v = linear(x, valueProj);
            for (int i = 0; i < q.length; i++) {
                q[i] += queryBias[i];
            }
            for (int i = 0; i < k.length; i++) {
                k[i] += keyBias[i];
                v[i] += valueBias[i];
            }
            for (int h = 0; h < HEADS; h++) {
                double[] head = rmsNorm(Arrays.copyOfRange(q, h * GLM_HEAD_DIM, (h + 1) * GLM_HEAD_DIM),
                        queryNorm, GLM_EPS);
                rotateSplitHalf(head, 0, pos, GLM_ROTARY, GLM_BASE);
                queries[pos][h] = head;
            }
            for (int g = 0; g < GLM_KV_HEADS; g++) {
                double[] head = rmsNorm(Arrays.copyOfRange(k, g * GLM_HEAD_DIM, (g + 1) * GLM_HEAD_DIM),
                        keyNorm, GLM_EPS);
                rotateSplitHalf(head, 0, pos, GLM_ROTARY, GLM_BASE);
                keys[pos][g] = head;
                values[pos][g] = Arrays.copyOfRange(v, g * GLM_HEAD_DIM, (g + 1) * GLM_HEAD_DIM);
            }
        }

        double scale = 1.0 / Math.sqrt(GLM_HEAD_DIM);
        double[][] result = new double[seq][];
        for (int pos = 0; pos < seq; pos++) {
            double[] flat = new double[HEADS * GLM_HEAD_DIM];
            for (int h = 0; h < HEADS; h++) {
                int group = h / (HEADS / GLM_KV_HEADS);
                double[] scores = new double[pos + 1];
                for (int key = 0; key <= pos; key++) {
                    double dot = 0.0;
                    for (int d = 0; d < GLM_HEAD_DIM; d++) {
                        dot += queries[pos][h][d] * keys[key][group][d];
                    }
                    scores[key] = dot * scale;
                }
                double[] probs = softmax(scores);
                for (int d = 0; d < GLM_HEAD_DIM; d++) {
                    double sum = 0.0;
                    for (int key = 0; key <= pos; key++) {
                        sum += probs[key] * values[key][group][d];
                    }
                    flat[h * GLM_HEAD_DIM + d] = sum;
                }
            }
            result[pos] = linear(flat, output);
        }
        return result;
    }

    @Test
    @DisplayName("GLM-4.5 attention (QKV bias, QK norm, partial split-half RoPE, GQA) equals the HF reference")
    void glmAttentionMatchesReference() {
        Weights w = glmWeights();
        SameDiff sd = new GLMArchitecture().buildGraph(glmMetadata(), w.tensors, options());
        INDArray actual = sd.output(prefillPlaceholders(), "attn_proj_0").get("attn_proj_0");
        assertMatchesReference("GLM-4.5 attention", actual, referenceGlmAttention(w));
    }
}
