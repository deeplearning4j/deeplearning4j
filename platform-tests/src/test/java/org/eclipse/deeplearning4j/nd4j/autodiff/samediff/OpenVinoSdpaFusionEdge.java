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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * The OpenVINO lane's SDPA fusion rule as one island build states it, and the line maximum its declared vendor edge
 * reads. applyOpenVinoFusionRules (OpenVinoKernelExprLane.cpp) records one COMPILE event per attention composition it
 * states as {@code ov::op::v13::ScaledDotProductAttention}, followed by the contract the fused op was built from: the
 * dispatch inputs Q, K and V are read from, the geometry, the FLOAT32 scale it applies and the causal band. The rule
 * declares one fact (kOpenVinoSdpaVendorEdgesRegistered, on the catalog's {@code COVERAGE_DELEGATION_EDGE openvino
 * <row> NONFINITE_ROW_MAX ... ROW_MAX} line): a query row whose FLOAT32 line maximum is not finite evaluates NaN in
 * the fused op's softmax ({@code exp(+inf - +inf)}, or {@code exp(x - NaN)}), where native weighs the maximal key 1
 * or leaves a key outside the causal band out. {@link #rowMax} folds that maximum from the stated contract, so the
 * comparator never re-derives the contract from the op's arguments.
 *
 * <p>The fold is scale * (q . k) in FLOAT32, products summed in ascending d: the fused op's order
 * (scaled_attn.cpp's q.k^T, then the scale in its softmax). A line the vendor overflows only in another summation
 * order is not reproduced and its NaN stays a mismatch, so the fact never accepts more than this fold shows.
 */
final class OpenVinoSdpaFusionEdge {

    private OpenVinoSdpaFusionEdge() {
    }

    private static final Pattern STATED = Pattern.compile(
            "vendor fusion rule SDPA stated the attention composition of (\\S+) as ov::op::v13::ScaledDotProductAttention"
                    + " query=(-?\\d+) key=(-?\\d+) value=(-?\\d+) batch=(\\d+) qHeads=(\\d+) kvHeads=(\\d+)"
                    + " seqQ=(\\d+) seqK=(\\d+) headDim=(\\d+) valueDim=(\\d+) scale=([^\\s\"]+) causal=([01])");

    /** One stated contract: Q/K/V dispatch input ordinals, the geometry, the FLOAT32 scale and the causal band. */
    static final class Stated {
        final String opName;
        final int query, key, value;
        final int batch, qHeads, kvHeads, seqQ, seqK, headDim, valueDim;
        final float scale;
        final boolean causal;

        Stated(String opName, int query, int key, int value, int batch, int qHeads, int kvHeads, int seqQ, int seqK,
               int headDim, int valueDim, float scale, boolean causal) {
            this.opName = opName;
            this.query = query;
            this.key = key;
            this.value = value;
            this.batch = batch;
            this.qHeads = qHeads;
            this.kvHeads = kvHeads;
            this.seqQ = seqQ;
            this.seqK = seqK;
            this.headDim = headDim;
            this.valueDim = valueDim;
            this.scale = scale;
            this.causal = causal;
        }

        /** Elements of the fused op's output, [B, Sq, Hq * Dv]. */
        long outputLength() {
            return (long) batch * seqQ * qHeads * valueDim;
        }

        @Override
        public String toString() {
            return opName + "[q=" + query + " k=" + key + " v=" + value + " B=" + batch + " Hq=" + qHeads + " Hkv="
                    + kvHeads + " Sq=" + seqQ + " Sk=" + seqK + " D=" + headDim + " Dv=" + valueDim + " scale=" + scale
                    + " causal=" + causal + "]";
        }
    }

    /**
     * The contract the rule last stated for {@code opName} in {@code diagnostics} (a DSP diagnostics report), or
     * {@code null} when the rule did not fuse it: the composition ran, and no fact of the rule applies.
     */
    static Stated stated(String diagnostics, String opName) {
        if (diagnostics == null || opName == null) return null;
        final Matcher m = STATED.matcher(diagnostics);
        Stated last = null;
        while (m.find()) {
            if (!opName.equals(m.group(1))) continue;
            last = new Stated(m.group(1), Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3)),
                    Integer.parseInt(m.group(4)), Integer.parseInt(m.group(5)), Integer.parseInt(m.group(6)),
                    Integer.parseInt(m.group(7)), Integer.parseInt(m.group(8)), Integer.parseInt(m.group(9)),
                    Integer.parseInt(m.group(10)), Integer.parseInt(m.group(11)), Float.parseFloat(m.group(12)),
                    "1".equals(m.group(13)));
        }
        return last;
    }

    /**
     * Each output element's line maximum, read from the call's own inputs at the stated Q and K ordinals (BSHD, C order,
     * as the rule's admission requires). A stated ordinal or extent the inputs do not hold fails the case: the event
     * and the call disagree, and no fact may be applied from either.
     */
    static double[] rowMax(Stated s, INDArray[] inputs, String context) {
        if (s.query < 0 || s.key < 0 || inputs == null || s.query >= inputs.length || s.key >= inputs.length
                || inputs[s.query] == null || inputs[s.key] == null) {
            fail(context + ": the SDPA rule stated Q/K inputs " + s + " the call does not hold ("
                    + (inputs == null ? 0 : inputs.length) + " inputs)");
        }
        return rowMax(s, floats(inputs[s.query]), floats(inputs[s.key]), context);
    }

    /**
     * {@link #rowMax(Stated, INDArray[], String)} over Q {@code [B, Sq, Hq, D]} and K {@code [B, Sk, Hkv, D]} in C
     * order. Query head h reads KV head h / (Hq / Hkv); under the causal band query row r sees keys up to
     * min(r + max(Sk - Sq, 0), Sk - 1), emitOpenVinoSdpa's band. The vendor's line still holds every key: v13
     * ScaledDotProductAttention's causal mask is added to the scores, 0 inside the band and -inf outside it, so a key
     * outside the band contributes {@code score + -inf} in FLOAT32. A finite or -inf score becomes -inf and never
     * raises the maximum; a NaN or +inf score becomes NaN and so does the line, though native leaves that key out.
     * Every element of row (b, r, h) carries the line's maximum, NaN when an element of the line is NaN.
     */
    static double[] rowMax(Stated s, float[] q, float[] k, String context) {
        if (s.qHeads < 1 || s.kvHeads < 1 || s.qHeads % s.kvHeads != 0 || s.headDim < 1 || s.valueDim < 1
                || s.seqK < 1) {
            fail(context + ": the SDPA rule stated a geometry no fused op has: " + s);
        }
        if ((long) q.length != (long) s.batch * s.seqQ * s.qHeads * s.headDim
                || (long) k.length != (long) s.batch * s.seqK * s.kvHeads * s.headDim) {
            fail(context + ": the SDPA rule stated " + s + " over Q of " + q.length + " and K of " + k.length
                    + " element(s)");
        }
        final int group = s.qHeads / s.kvHeads;
        final int shift = Math.max(s.seqK - s.seqQ, 0);
        final double[] out = new double[(int) s.outputLength()];
        for (int b = 0; b < s.batch; b++) {
            for (int r = 0; r < s.seqQ; r++) {
                final int last = s.causal ? Math.min(r + shift, s.seqK - 1) : s.seqK - 1;
                for (int h = 0; h < s.qHeads; h++) {
                    final int kh = h / group;
                    final int qAt = ((b * s.seqQ + r) * s.qHeads + h) * s.headDim;
                    float max = Float.NEGATIVE_INFINITY;
                    boolean nan = false;
                    for (int j = 0; j < s.seqK; j++) {
                        final int kAt = ((b * s.seqK + j) * s.kvHeads + kh) * s.headDim;
                        float dot = 0.0f;
                        for (int d = 0; d < s.headDim; d++) dot += q[qAt + d] * k[kAt + d];
                        final float score = s.scale * dot;
                        final float element = j <= last ? score : score + Float.NEGATIVE_INFINITY;
                        if (Float.isNaN(element)) nan = true;
                        else if (element > max) max = element;
                    }
                    final double line = nan ? Double.NaN : max;
                    final int outAt = ((b * s.seqQ + r) * s.qHeads + h) * s.valueDim;
                    for (int e = 0; e < s.valueDim; e++) out[outAt + e] = line;
                }
            }
        }
        return out;
    }

    private static float[] floats(INDArray a) {
        return a.castTo(DataType.FLOAT).dup('c').data().asFloat();
    }
}
