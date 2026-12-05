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

package org.eclipse.deeplearning4j.llm.sampling;

import org.nd4j.linalg.api.buffer.DataType;

import java.util.Arrays;

/**
 * Pure-Java, independent re-derivation of sampled speculative verification as the CPU backend runs it
 * ({@code helpers/cpu/speculative_decoding.cpp}) and the CUDA backend mirrors it
 * ({@code helpers/cuda/speculative_decoding.cu}); the contract is written in
 * {@code helpers/speculative_decoding.h}. It verifies a backend's verification step against one reference and never
 * implements one: a backend's {@code treeSpeculativeSampling} / {@code enqueueSampledVerification} /
 * {@code enqueueSampledDraft} must emit exactly the tokens this class emits for the same distributions and
 * uniforms.
 *
 * <p>A window of K drafted tokens {@code d_0..d_{K-1}} is judged against the processed target distributions
 * {@code p_0..p_K} of its K+1 rows (row r judges {@code d_r}, row K is the bonus row). Each draft came from a draft
 * distribution {@code q_r}, or is a deterministic proposal (a point mass, the n-gram proposer). With uniforms
 * {@code u_0..u_K}:
 * <ul>
 *   <li>{@code d_r} is accepted iff {@code u_r < min(1, p_r(d_r) / q_r(d_r))}, the first rejection ends the window;</li>
 *   <li>the emitted token is the index-order inverse-CDF draw of {@code u_K} over the normalized residual
 *       {@code max(0, p_a - q_a)} of the rejected row {@code a}, or over {@code p_a} itself when every proposed draft
 *       was accepted (the bonus token).</li>
 * </ul>
 * The committed sequence is distributed as the same number of non-speculative samples from {@code p}, whatever the
 * drafter.
 *
 * <p><b>Random stream.</b> Every uniform is a draw of the decode sampler's counter-based Philox stream
 * ({@link TokenSampleReference#uniform}), keyed by the step's root seed and addressed by row: the scalar sampler of a
 * step uses row 0, verification uses rows {@code VERIFY_ROW_BASE .. VERIFY_ROW_BASE + K} and stochastic draft
 * {@code slot} uses row {@code DRAFT_ROW_BASE + slot}. K is the window capacity: the accept uniforms and the single
 * residual or bonus uniform sit at the same rows whatever number of drafts a step proposed.
 *
 * <p>All arithmetic is IEEE binary32 in the order the native code evaluates it (Java {@code float} has no fused
 * multiply-add), so a backend that accumulates the draw in index order with float accumulators reproduces every draw
 * bit for bit. A backend that accumulates in another order (a block scan) differs only for a uniform that lands within
 * rounding of a running-sum boundary.
 */
public final class SampledSpeculationReference {

    private SampledSpeculationReference() {}

    /**
     * Mirrors {@code kSpeculativeVerifyRowBase}: uniform {@code i} of a verification, for {@code i} in {@code [0, K]},
     * is the draw of Philox row {@code VERIFY_ROW_BASE + i}; row 0 belongs to the scalar sampler of the same step.
     */
    public static final long VERIFY_ROW_BASE = 1L;
    /** Mirrors {@code kSpeculativeDraftRowBase}: stochastic draft {@code slot} draws Philox row {@code 64 + slot}. */
    public static final long DRAFT_ROW_BASE = 64L;
    /** The deepest window {@code sampledSpeculationEnsure} admits. */
    public static final int MAX_DRAFTS = 32;

    /** The result of one verification: {@code treeSpeculativeSampling}'s outputTokenIds and numAccepted. */
    public static final class Verification {
        /** [K + 1]: the accepted drafts, then the residual or bonus token, then -1. */
        public final long[] tokens;
        /** Accepted draft count, excluding the residual or bonus token. */
        public final int numAccepted;

        Verification(long[] tokens, int numAccepted) {
            this.tokens = tokens;
            this.numAccepted = numAccepted;
        }

        /** The committed sequence: the accepted drafts followed by the emitted token. */
        public long[] committed() {
            return Arrays.copyOf(tokens, numAccepted + 1);
        }

        @Override
        public String toString() {
            return "Verification{tokens=" + Arrays.toString(tokens) + ", numAccepted=" + numAccepted + "}";
        }
    }

    /**
     * Mirrors {@code tokenSampleUniforms}: {@code uniforms[i] = tokenSampleUniform(rootSeed, firstRow + i,
     * kTokenSampleDrawTarget)}.
     */
    public static float[] uniforms(long rootSeed, long firstRow, int count) {
        float[] uniforms = new float[count];
        for (int i = 0; i < count; i++) {
            uniforms[i] = TokenSampleReference.uniform(rootSeed, firstRow + i, TokenSampleReference.DRAW_TARGET);
        }
        return uniforms;
    }

    /**
     * Mirrors {@code indexOrderDrawCpu}: the first index whose running mass reaches {@code uniform * totalMass}, over
     * strictly positive weights only (a zero, negative or NaN weight is never drawn); the last positive weight when
     * rounding leaves none; -1 when no weight is positive.
     */
    public static long indexOrderDraw(float[] weights, float uniform) {
        float total = 0.0f;
        long last = -1L;
        for (int v = 0; v < weights.length; v++) {
            float w = weights[v];
            if (w > 0.0f) {
                total += w;
                last = v;
            }
        }
        if (last < 0L) return -1L;
        float target = uniform * total;
        float running = 0.0f;
        for (int v = 0; v < weights.length; v++) {
            float w = weights[v];
            if (!(w > 0.0f)) continue;
            running += w;
            if (running >= target) return v;
        }
        return last;
    }

    /**
     * Mirrors {@code probabilityRowSample}: one token per probability row by the index-order inverse CDF; 0 when the
     * row has no positive weight.
     */
    public static long probabilityRowSample(float[] probabilities, float uniform) {
        long token = indexOrderDraw(probabilities, uniform);
        return token < 0L ? 0L : token;
    }

    /**
     * Mirrors {@code treeSpeculativeSampling} for one batch element.
     *
     * @param targetProbs [K + 1][V] processed target distributions
     * @param draftProbs  [K][V] processed draft distributions q, or null when the drafts are deterministic
     *                    (q = point mass at {@code d_r})
     * @param draftTokens [K] drafts; the first negative id ends the proposal (the rows beyond it are not verified and
     *                    the bonus row is the one at that index)
     * @param uniforms    [K + 1]: {@code uniforms[r]} is row r's accept test, {@code uniforms[K]} the draw of the
     *                    residual or bonus token
     */
    public static Verification verify(float[][] targetProbs, float[][] draftProbs, long[] draftTokens,
                                      float[] uniforms) {
        final int specLen = targetProbs.length - 1;
        if (specLen < 0 || draftTokens.length != specLen || uniforms.length != specLen + 1
                || (draftProbs != null && draftProbs.length != specLen)) {
            throw new IllegalArgumentException("verify: targetProbs [K+1][V], draftProbs [K][V] or null, draftTokens [K] "
                    + "and uniforms [K+1] must agree on K");
        }
        final int vocab = targetProbs[0].length;

        long[] tokens = new long[specLen + 1];
        Arrays.fill(tokens, -1L);

        // The drafts this element proposed: the leading non-negative ids.
        int proposed = 0;
        while (proposed < specLen && draftTokens[proposed] >= 0L) proposed++;

        int numAccepted = 0;
        boolean rejected = false;
        for (int r = 0; r < proposed; r++) {
            final long draft = draftTokens[r];
            final float p = draft < vocab ? targetProbs[r][(int) draft] : 0.0f;
            final float q = draftProbs != null ? (draft < vocab ? draftProbs[r][(int) draft] : 0.0f) : 1.0f;
            // q(d) = 0 cannot happen for a token drawn from q; a deterministic proposal outside the drafter's
            // support is judged by the target's own mass.
            final float ratio = q > 0.0f ? Math.min(1.0f, p / q) : (p > 0.0f ? 1.0f : 0.0f);
            if (uniforms[r] < ratio) {
                tokens[numAccepted++] = draft;
            } else {
                rejected = true;
                break;
            }
        }

        final float u = uniforms[specLen];
        final float[] emitRow = targetProbs[numAccepted];
        long token = -1L;
        if (rejected) {
            final long rejectedToken = draftTokens[numAccepted];
            final float[] draftRow = draftProbs != null ? draftProbs[numAccepted] : null;
            float[] residual = new float[vocab];
            for (int v = 0; v < vocab; v++) {
                final float p = emitRow[v];
                final float q = draftRow != null ? draftRow[v] : (v == rejectedToken ? 1.0f : 0.0f);
                final float difference = p - q;
                residual[v] = difference > 0.0f ? difference : 0.0f;
            }
            token = indexOrderDraw(residual, u);
        }
        // A residual without mass is numerically impossible after a genuine rejection; the target row is then the
        // distribution to draw from.
        if (token < 0L) token = indexOrderDraw(emitRow, u);
        tokens[numAccepted] = token < 0L ? 0L : token;
        return new Verification(tokens, numAccepted);
    }

    /**
     * One verification step as {@code enqueueSampledVerification} runs it, without the stage chain (stop floor,
     * penalties, min-p, typical-p) that {@link TokenSampleReference} models stage by stage: the processed target
     * distribution of every proposed row and of the bonus row, the uniforms of Philox rows
     * {@code VERIFY_ROW_BASE .. VERIFY_ROW_BASE + K}, then {@link #verify}.
     *
     * @param windowLogits       the logits rows of the window, after the stage chain; at least proposed + 1 rows
     * @param draftProbabilities [K][V] processed draft distributions, or null for deterministic drafts
     * @param draftTokens        [K] drafts padded with -1 (K is the window capacity)
     * @param stepRootSeed       the step's root seed ({@link TokenSampleReference#resolveStepSeed})
     */
    public static Verification verifyWindow(float[][] windowLogits, DataType logitsType, double temperature, int topK,
                                            double topP, float[][] draftProbabilities, long[] draftTokens,
                                            long stepRootSeed) {
        final int capacity = draftTokens.length;
        int proposed = 0;
        while (proposed < capacity && draftTokens[proposed] >= 0L) proposed++;
        if (windowLogits.length < proposed + 1) {
            throw new IllegalArgumentException("verifyWindow: " + windowLogits.length + " logits rows cannot verify "
                    + proposed + " proposed drafts and a bonus row");
        }
        final int vocab = windowLogits[0].length;
        float[][] target = new float[capacity + 1][];
        for (int r = 0; r <= capacity; r++) {
            target[r] = r <= proposed
                    ? TokenSampleReference.processedProbabilities(windowLogits[r], temperature, topK, topP, logitsType)
                    : new float[vocab];
        }
        return verify(target, draftProbabilities, draftTokens, uniforms(stepRootSeed, VERIFY_ROW_BASE, capacity + 1));
    }

    /**
     * Mirrors {@code enqueueSampledDraft}'s token draw: the drafter's processed distribution under the sampler's
     * temperature, top-k and top-p alone (a draft distribution runs no stop floor, penalty, min-p or typical-p stage),
     * drawn with the uniform of Philox row {@code DRAFT_ROW_BASE + slot}.
     */
    public static long drawDraft(float[] draftLogits, DataType logitsType, double temperature, int topK, double topP,
                                 long stepRootSeed, int slot) {
        if (slot < 0 || slot >= MAX_DRAFTS) {
            throw new IllegalArgumentException("drawDraft: slot " + slot + " is outside [0, " + MAX_DRAFTS + ")");
        }
        float[] probabilities =
                TokenSampleReference.processedProbabilities(draftLogits, temperature, topK, topP, logitsType);
        float uniform = TokenSampleReference.uniform(stepRootSeed, DRAFT_ROW_BASE + slot,
                TokenSampleReference.DRAW_TARGET);
        return probabilityRowSample(probabilities, uniform);
    }
}
