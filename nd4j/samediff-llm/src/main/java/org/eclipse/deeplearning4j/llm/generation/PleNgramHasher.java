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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;

/**
 * Runtime Per-Layer Embedding (PLE / Engram) n-gram hasher for staged SameDiff graphs
 * (e.g. Qwen4-35B-A3B) carrying {@code ple_ngram_ids} and embedded {@code qwen4_ple_*}
 * metadata constants. Matches {@code Qwen4PleHasher} and {@code llama.cpp}
 * {@code llm_graph_input_qwen4exp_ple} bit-for-bit.
 */
public final class PleNgramHasher {

    public static final String PLE_NGRAM_IDS_INPUT = "ple_ngram_ids";
    private static final String META_VAR = "qwen4_ple_meta";
    private static final String MULTIPLIERS_VAR = "qwen4_ple_multipliers";
    private static final String HEAD_OFFSETS_VAR = "qwen4_ple_head_offsets";
    private static final String HEAD_VOCAB_SIZES_VAR = "qwen4_ple_head_vocab_sizes";

    private final int ngramSize;
    private final int headsPerNgram;
    private final int totalHeads;
    private final long eosTokenId;
    private final long[] multipliers;
    private final long[] headVocabSizes;
    private final long[] headOffsets;

    public PleNgramHasher(int ngramSize, int headsPerNgram, long eosTokenId,
                          long[] multipliers, long[] headVocabSizes, long[] headOffsets) {
        this.ngramSize = ngramSize;
        this.headsPerNgram = headsPerNgram;
        this.totalHeads = (ngramSize - 1) * headsPerNgram;
        this.eosTokenId = eosTokenId;
        this.multipliers = Arrays.copyOf(multipliers, multipliers.length);
        this.headVocabSizes = Arrays.copyOf(headVocabSizes, headVocabSizes.length);
        this.headOffsets = Arrays.copyOf(headOffsets, headOffsets.length);
    }

    /**
     * Build a runtime PLE hasher from a SameDiff graph if it declares {@code ple_ngram_ids}.
     * Returns {@code null} when the graph does not use PLE inputs.
     */
    public static PleNgramHasher fromGraph(SameDiff decoder) {
        if (decoder == null || !decoder.hasVariable(PLE_NGRAM_IDS_INPUT)) {
            return null;
        }
        INDArray meta = getConstArray(decoder, META_VAR);
        INDArray multArr = getConstArray(decoder, MULTIPLIERS_VAR);
        INDArray offsetsArr = getConstArray(decoder, HEAD_OFFSETS_VAR);
        INDArray vocabsArr = getConstArray(decoder, HEAD_VOCAB_SIZES_VAR);
        if (meta != null && multArr != null && offsetsArr != null && vocabsArr != null
                && meta.length() >= 3) {
            int ngramSize = (int) meta.getLong(0);
            int headsPerNgram = (int) meta.getLong(1);
            long eos = meta.getLong(2);
            return new PleNgramHasher(
                    ngramSize, headsPerNgram, eos,
                    toLongArray(multArr), toLongArray(vocabsArr), toLongArray(offsetsArr));
        }
        // Fallback when a synthetic/legacy test graph declares ple_ngram_ids without constants.
        SDVariable pleVar = decoder.getVariable(PLE_NGRAM_IDS_INPUT);
        long[] shape = pleVar != null ? pleVar.getShape() : null;
        int totalHeads = (shape != null && shape.length >= 3 && shape[2] > 0) ? (int) shape[2] : 16;
        int ngramSize = 3;
        int headsPerNgram = Math.max(1, totalHeads / (ngramSize - 1));
        long[] mults = new long[ngramSize];
        for (int i = 0; i < ngramSize; i++) mults[i] = 2L * i + 1L;
        long[] vocabs = new long[totalHeads];
        long[] offsets = new long[totalHeads];
        Arrays.fill(vocabs, 1L);
        return new PleNgramHasher(ngramSize, headsPerNgram, 0L, mults, vocabs, offsets);
    }

    public int getNgramSize() {
        return ngramSize;
    }

    public int getHeadsPerNgram() {
        return headsPerNgram;
    }

    public int getTotalHeads() {
        return totalHeads;
    }

    public long getEosTokenId() {
        return eosTokenId;
    }

    public long[] getMultipliers() {
        return multipliers;
    }

    public long[] getHeadVocabSizes() {
        return headVocabSizes;
    }

    public long[] getHeadOffsets() {
        return headOffsets;
    }

    public int getHistoryLength() {
        return Math.max(0, ngramSize - 1);
    }

    /**
     * Advance {@code prevHistory} in place across {@code tokens[0 .. count - 1]} (oldest-first).
     * Used after native {@code AutoregressiveDecode} returns so multi-turn continuations resume
     * with the exact predecessor window immediately before the unwritten {@code lastGeneratedToken}.
     */
    public void advanceHistory(long[] prevHistory, java.util.List<Integer> tokens, int count) {
        int nPrev = getHistoryLength();
        if (prevHistory == null || tokens == null || nPrev <= 0 || count <= 0) {
            return;
        }
        int n = Math.min(count, tokens.size());
        for (int t = 0; t < n; t++) {
            if (nPrev > 1) {
                System.arraycopy(prevHistory, 1, prevHistory, 0, nPrev - 1);
            }
            prevHistory[nPrev - 1] = tokens.get(t);
        }
    }

    /**
     * Build the predecessor history window {@code [ngramSize - 1]} immediately preceding
     * {@code position} in {@code promptTokens} (oldest-first, {@code -1} when before start).
     */
    public long[] historyBefore(int[] promptTokens, int position) {
        int nPrev = getHistoryLength();
        long[] hist = new long[nPrev];
        Arrays.fill(hist, -1L);
        if (promptTokens == null || position <= 0 || nPrev == 0) {
            return hist;
        }
        int start = Math.max(0, position - nPrev);
        int count = Math.min(position, promptTokens.length) - start;
        for (int i = 0; i < count; i++) {
            hist[nPrev - count + i] = promptTokens[start + i];
        }
        return hist;
    }

    /**
     * Compute {@code [1, paddedSeqLen, totalHeads]} INT64 hash indices for
     * {@code tokens[offset .. offset + actualLen)}, padding trailing positions with token 0,
     * and optionally advancing {@code prevHistory} in place across {@code actualLen} real tokens.
     */
    public INDArray computeHashIds(int[] tokens, int offset, int actualLen, int paddedSeqLen,
                                   long[] prevHistory, boolean updateHistory) {
        long[] flat = new long[paddedSeqLen * totalHeads];
        computeHashIdsInto(tokens, offset, actualLen, paddedSeqLen, prevHistory, updateHistory, flat);
        return Nd4j.createFromArray(flat).reshape('c', 1, paddedSeqLen, totalHeads);
    }

    /**
     * Compute hash indices for a single decode token {@code tokenId} into a {@code [1, decodeWidth, totalHeads]}
     * INT64 buffer (in place), advancing {@code prevHistory} by one token when {@code updateHistory} is true.
     */
    public void writeSingleTokenInto(INDArray target, int tokenId, long[] prevHistory, boolean updateHistory) {
        int width = (int) target.size(1);
        int[] one = new int[]{tokenId};
        long[] flat = new long[width * totalHeads];
        computeHashIdsInto(one, 0, 1, width, prevHistory, updateHistory, flat);
        INDArray fresh = Nd4j.createFromArray(flat).reshape('c', 1, width, totalHeads);
        target.assign(fresh);
        fresh.close();
    }

    /**
     * Fill {@code outFlat} (length {@code >= tokenIds.length * totalHeads}) with {@code [batch, 1, totalHeads]}
     * INT64 hash indices for a batched single-token decode step without allocating an {@link INDArray}.
     */
    public void fillBatchSingleTokenHashIds(int[] tokenIds,
                                            long[][] prevHistories,
                                            boolean[] activeMask,
                                            boolean updateHistory,
                                            long[] outFlat) {
        int batch = tokenIds.length;
        long[] rowBuf = new long[totalHeads];
        int[] one = new int[1];
        for (int b = 0; b < batch; b++) {
            boolean active = activeMask == null || activeMask[b];
            one[0] = active ? tokenIds[b] : 0;
            long[] hist = (prevHistories != null && b < prevHistories.length) ? prevHistories[b] : null;
            computeHashIdsInto(one, 0, 1, 1, active ? hist : null, active && updateHistory, rowBuf);
            System.arraycopy(rowBuf, 0, outFlat, b * totalHeads, totalHeads);
        }
    }

    /**
     * Compute {@code [batch, 1, totalHeads]} INT64 hash indices for a batched single-token decode step,
     * using each lane's predecessor history {@code prevHistories[b]} and advancing it in place when
     * {@code updateHistory && (activeMask == null || activeMask[b])}.
     */
    public INDArray computeBatchSingleTokenHashIds(int[] tokenIds,
                                                   long[][] prevHistories,
                                                   boolean[] activeMask,
                                                   boolean updateHistory) {
        int batch = tokenIds.length;
        long[] flat = new long[batch * totalHeads];
        fillBatchSingleTokenHashIds(tokenIds, prevHistories, activeMask, updateHistory, flat);
        return Nd4j.createFromArray(flat).reshape('c', batch, 1, totalHeads);
    }

    /**
     * Compute {@code [batch, seqLen, totalHeads]} INT64 hash indices for scoring / batched forward passes.
     */
    public INDArray computeHashIdsForBatch(INDArray inputIds) {
        int batch = (int) inputIds.size(0);
        int seqLen = (int) inputIds.size(1);
        long[] flat = new long[batch * seqLen * totalHeads];
        long[] buf = new long[seqLen * totalHeads];
        int[] rowTokens = new int[seqLen];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < seqLen; t++) {
                rowTokens[t] = inputIds.getInt(b, t);
            }
            computeHashIdsInto(rowTokens, 0, seqLen, seqLen, null, false, buf);
            System.arraycopy(buf, 0, flat, b * seqLen * totalHeads, seqLen * totalHeads);
        }
        return Nd4j.createFromArray(flat).reshape('c', batch, seqLen, totalHeads);
    }

    private void computeHashIdsInto(int[] tokens, int offset, int actualLen, int paddedSeqLen,
                                    long[] prevHistory, boolean updateHistory, long[] flat) {
        int nPrev = getHistoryLength();
        long[] hist = new long[nPrev];
        Arrays.fill(hist, -1L);
        if (prevHistory != null && prevHistory.length > 0 && nPrev > 0) {
            int copy = Math.min(nPrev, prevHistory.length);
            System.arraycopy(prevHistory, prevHistory.length - copy, hist, nPrev - copy, copy);
        }
        long[] ctx = new long[ngramSize];
        long[] savedRealHist = null;

        for (int t = 0; t < paddedSeqLen; t++) {
            long curTok = (t < actualLen && tokens != null && (offset + t) < tokens.length)
                    ? tokens[offset + t] : 0L;
            ctx[0] = curTok;
            boolean cut = false;
            for (int s = 1; s < ngramSize; s++) {
                long prevTok = cut ? -1L : hist[nPrev - s];
                cut = cut || prevTok < 0 || prevTok == eosTokenId;
                ctx[s] = cut ? eosTokenId : prevTok;
            }

            int rowBase = t * totalHeads;
            for (int n = 2; n <= ngramSize; n++) {
                long mixed = ctx[0] * multipliers[0];
                for (int j = 1; j < n; j++) {
                    mixed ^= ctx[j] * multipliers[j];
                }
                int headBase = (n - 2) * headsPerNgram;
                for (int g = 0; g < headsPerNgram; g++) {
                    int h = headBase + g;
                    flat[rowBase + h] = Long.remainderUnsigned(mixed, headVocabSizes[h]) + headOffsets[h];
                }
            }

            if (nPrev > 0) {
                if (nPrev > 1) {
                    System.arraycopy(hist, 1, hist, 0, nPrev - 1);
                }
                hist[nPrev - 1] = curTok;
            }
            if (t + 1 == actualLen) {
                savedRealHist = Arrays.copyOf(hist, nPrev);
            }
        }

        if (updateHistory && prevHistory != null && nPrev > 0) {
            long[] src = savedRealHist != null ? savedRealHist : hist;
            int copy = Math.min(nPrev, prevHistory.length);
            System.arraycopy(src, nPrev - copy, prevHistory, prevHistory.length - copy, copy);
        }
    }

    private static INDArray getConstArray(SameDiff decoder, String name) {
        if (!decoder.hasVariable(name)) {
            return null;
        }
        SDVariable v = decoder.getVariable(name);
        return v != null ? v.getArr() : null;
    }

    private static long[] toLongArray(INDArray arr) {
        int n = (int) arr.length();
        long[] out = new long[n];
        for (int i = 0; i < n; i++) {
            out[i] = arr.getLong(i);
        }
        return out;
    }
}
