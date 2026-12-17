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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;

/**
 * Deterministic n-gram hash table indexing for Qwen4 Per-Layer Embedding (PLE / Engram).
 *
 * <p>Matches HuggingFace {@code transformers} ({@code Qwen4ExpTextNGramEmbedding}) and
 * {@code llama.cpp} ({@code llm_graph_input_qwen4exp_ple}) bit-for-bit:</p>
 * <ul>
 *   <li>Multipliers are generated via SplitMix64 from {@code seed + 10007 * pleLayerIndex} (or
 *       loaded verbatim from GGUF {@code ple.layer_multipliers}).</li>
 *   <li>Each head {@code h in [0, (ngramSize - 1) * headsPerNgram)} hashes into a disjoint prime-sized
 *       slice {@code [headOffsets[h], headOffsets[h] + headVocabSizes[h])} of the shared
 *       {@code per_layer_token_embd.weight} table.</li>
 *   <li>For token at position {@code i} with predecessor window {@code prev[0..ngramSize-2]}
 *       (oldest-first), any EOS token (or missing predecessor before sequence start) cuts everything
 *       at or before it to {@code eosTokenId}; an EOS token at position {@code i} itself does not
 *       cut its own context.</li>
 *   <li>For each n-gram order {@code n = 2..ngramSize}:
 *       {@code mixed = XOR_{j=0..n-1} ((uint64) ctx[j] * multiplier[j])},
 *       {@code row[h] = (mixed % headVocabSizes[h]) + headOffsets[h]}.</li>
 * </ul>
 */
public final class Qwen4PleHasher {

    public static final long DEFAULT_SEED = 1234L;
    public static final long DEFAULT_NGRAM_VOCAB_SIZE_BASE = 10_000_000L;
    private static final long SPLITMIX_GAMMA = 0x9E3779B97F4A7C15L;
    private static final long SPLITMIX_M1 = 0xBF58476D1CE4E5B9L;
    private static final long SPLITMIX_M2 = 0x94D049BB133111EBL;
    private static final long PRIME_1 = 10007L;

    private final int ngramSize;
    private final int headsPerNgram;
    private final int totalHeads;
    private final long eosTokenId;
    private final long[] multipliers;
    private final long[] headVocabSizes;
    private final long[] headOffsets;
    private final long totalVocabSize;

    public Qwen4PleHasher(int ngramSize, int headsPerNgram, long eosTokenId,
                          long[] multipliers, long[] headVocabSizes, long[] headOffsets) {
        if (ngramSize < 2) {
            throw new IllegalArgumentException("PLE ngramSize must be >= 2, got " + ngramSize);
        }
        if (headsPerNgram < 1) {
            throw new IllegalArgumentException("PLE headsPerNgram must be >= 1, got " + headsPerNgram);
        }
        int expectedHeads = (ngramSize - 1) * headsPerNgram;
        if (multipliers == null || multipliers.length < ngramSize) {
            throw new IllegalArgumentException("Expected at least " + ngramSize + " PLE multipliers");
        }
        if (headVocabSizes == null || headVocabSizes.length != expectedHeads) {
            throw new IllegalArgumentException("Expected " + expectedHeads + " PLE head vocab sizes");
        }
        if (headOffsets == null || headOffsets.length != expectedHeads) {
            throw new IllegalArgumentException("Expected " + expectedHeads + " PLE head offsets");
        }
        this.ngramSize = ngramSize;
        this.headsPerNgram = headsPerNgram;
        this.totalHeads = expectedHeads;
        this.eosTokenId = eosTokenId;
        this.multipliers = Arrays.copyOf(multipliers, ngramSize);
        this.headVocabSizes = Arrays.copyOf(headVocabSizes, expectedHeads);
        this.headOffsets = Arrays.copyOf(headOffsets, expectedHeads);
        long maxEnd = 0L;
        for (int h = 0; h < expectedHeads; h++) {
            if (headVocabSizes[h] <= 0) {
                throw new IllegalArgumentException("PLE head vocab size must be > 0 at head " + h);
            }
            maxEnd = Math.max(maxEnd, headOffsets[h] + headVocabSizes[h]);
        }
        this.totalVocabSize = maxEnd;
    }

    /**
     * Build a hasher from {@link ArchitectureConfig}: uses explicit GGUF arrays when shipped,
     * otherwise derives them deterministically using the HuggingFace SplitMix64 + prime recipe.
     */
    public static Qwen4PleHasher fromConfig(ArchitectureConfig config) {
        return fromConfig(config, DEFAULT_NGRAM_VOCAB_SIZE_BASE, DEFAULT_SEED, 0);
    }

    public static Qwen4PleHasher fromConfig(ArchitectureConfig config,
                                            long ngramVocabSizeBase, long seed, int pleLayerIndex) {
        int ngramSize = config.getPleNgramSize() > 0 ? config.getPleNgramSize() : 3;
        int headsPerNgram = config.getPleHeadsPerNgram() > 0 ? config.getPleHeadsPerNgram() : 8;
        int totalHeads = (ngramSize - 1) * headsPerNgram;
        long eos = config.getPleEosTokenId();

        long[] multipliers;
        List<Long> cfgMult = config.getPleLayerMultipliers();
        if (cfgMult != null && cfgMult.size() >= ngramSize) {
            multipliers = new long[ngramSize];
            for (int i = 0; i < ngramSize; i++) {
                multipliers[i] = cfgMult.get(i);
            }
        } else {
            multipliers = buildLayerMultipliers(Math.max(config.getVocabSize(), 1), ngramSize, pleLayerIndex, seed);
        }

        long[] vocabSizes = new long[totalHeads];
        long[] offsets = new long[totalHeads];
        List<Long> cfgVocabs = config.getPleHeadVocabSizes();
        List<Long> cfgOffsets = config.getPleHeadOffsets();
        if (cfgVocabs != null && cfgVocabs.size() == totalHeads
                && cfgOffsets != null && cfgOffsets.size() == totalHeads) {
            for (int h = 0; h < totalHeads; h++) {
                vocabSizes[h] = cfgVocabs.get(h);
                offsets[h] = cfgOffsets.get(h);
            }
        } else {
            long runningOffset = 0L;
            for (int h = 0; h < totalHeads; h++) {
                int globalHeadIdx = pleLayerIndex * totalHeads + h;
                long prime = findNthPrimeAfter(ngramVocabSizeBase - 1L, globalHeadIdx + 1);
                vocabSizes[h] = prime;
                offsets[h] = runningOffset;
                runningOffset += prime;
            }
        }

        return new Qwen4PleHasher(ngramSize, headsPerNgram, eos, multipliers, vocabSizes, offsets);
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

    public long getTotalVocabSize() {
        return totalVocabSize;
    }

    public long[] getMultipliers() {
        return Arrays.copyOf(multipliers, multipliers.length);
    }

    public long[] getHeadVocabSizes() {
        return Arrays.copyOf(headVocabSizes, headVocabSizes.length);
    }

    public long[] getHeadOffsets() {
        return Arrays.copyOf(headOffsets, headOffsets.length);
    }

    /**
     * Compute hash row indices {@code [batch, seqLen, totalHeads]} (INT64) for a batch of token IDs.
     *
     * @param tokenIds         token IDs {@code [batch, seqLen]}
     * @param prevTokenHistory optional predecessor tokens per batch element {@code [batch][ngramSize - 1]}
     *                         ordered oldest-first (negative entries mean absent / before sequence start);
     *                         may be null for fresh sequences starting at position 0.
     *                         If non-null and {@code updateHistory} is true, updated in-place to hold
     *                         the trailing {@code ngramSize - 1} tokens after this batch.
     * @param updateHistory    whether to update {@code prevTokenHistory} in-place with the new tail
     * @return {@code INDArray} of shape {@code [batch, seqLen, totalHeads]} and dtype {@link DataType#INT64}
     */
    public INDArray computeHashIds(long[][] tokenIds, long[][] prevTokenHistory, boolean updateHistory) {
        int batch = tokenIds.length;
        int seqLen = batch > 0 ? tokenIds[0].length : 0;
        int nPrev = ngramSize - 1;
        long[] flat = new long[batch * seqLen * totalHeads];
        long[] ctx = new long[ngramSize];

        for (int b = 0; b < batch; b++) {
            long[] seq = tokenIds[b];
            long[] hist = new long[nPrev];
            if (prevTokenHistory != null && b < prevTokenHistory.length && prevTokenHistory[b] != null) {
                int srcLen = prevTokenHistory[b].length;
                Arrays.fill(hist, -1L);
                int copy = Math.min(nPrev, srcLen);
                System.arraycopy(prevTokenHistory[b], srcLen - copy, hist, nPrev - copy, copy);
            } else {
                Arrays.fill(hist, -1L);
            }

            for (int t = 0; t < seqLen; t++) {
                ctx[0] = seq[t];
                boolean cut = false;
                for (int s = 1; s < ngramSize; s++) {
                    long prevTok = cut ? -1L : hist[nPrev - s];
                    cut = cut || prevTok < 0 || prevTok == eosTokenId;
                    ctx[s] = cut ? eosTokenId : prevTok;
                }

                int rowBase = (b * seqLen + t) * totalHeads;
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

                // Shift rolling predecessor window: oldest drops, seq[t] becomes newest.
                if (nPrev > 1) {
                    System.arraycopy(hist, 1, hist, 0, nPrev - 1);
                }
                hist[nPrev - 1] = seq[t];
            }

            if (updateHistory && prevTokenHistory != null && b < prevTokenHistory.length) {
                if (prevTokenHistory[b] == null || prevTokenHistory[b].length != nPrev) {
                    prevTokenHistory[b] = Arrays.copyOf(hist, nPrev);
                } else {
                    System.arraycopy(hist, 0, prevTokenHistory[b], 0, nPrev);
                }
            }
        }

        return Nd4j.createFromArray(flat).reshape(batch, seqLen, totalHeads);
    }

    /** Convenience overload accepting an {@link INDArray} {@code [batch, seqLen]} of token IDs. */
    public INDArray computeHashIds(INDArray inputIds, long[][] prevTokenHistory, boolean updateHistory) {
        long[] shape = inputIds.shape();
        int batch = (int) shape[0];
        int seqLen = shape.length > 1 ? (int) shape[1] : 1;
        long[][] tokens = new long[batch][seqLen];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < seqLen; t++) {
                tokens[b][t] = shape.length > 1 ? inputIds.getLong(b, t) : inputIds.getLong(b);
            }
        }
        return computeHashIds(tokens, prevTokenHistory, updateHistory);
    }

    public static long splitmix64(long value) {
        value = value + SPLITMIX_GAMMA;
        value = (value ^ (value >>> 30)) * SPLITMIX_M1;
        value = (value ^ (value >>> 27)) * SPLITMIX_M2;
        return value ^ (value >>> 31);
    }

    public static long[] buildLayerMultipliers(long unigramVocabSize, int ngramSize,
                                               int pleLayerIndex, long seed) {
        long multiplierMax = Long.MAX_VALUE / Math.max(unigramVocabSize, 1L);
        long halfBound = Math.max(1L, multiplierMax / 2L);
        long baseSeed = seed + PRIME_1 * (long) pleLayerIndex;
        long[] multipliers = new long[ngramSize];
        for (int index = 0; index < ngramSize; index++) {
            long value = baseSeed + SPLITMIX_GAMMA * (long) (index + 1);
            multipliers[index] = 2L * Long.remainderUnsigned(splitmix64(value), halfBound) + 1L;
        }
        return multipliers;
    }

    public static boolean isPrime(long value) {
        if (value < 2L) {
            return false;
        }
        if ((value & 1L) == 0L) {
            return value == 2L;
        }
        long limit = (long) Math.sqrt((double) value);
        for (long d = 3L; d <= limit; d += 2L) {
            if (value % d == 0L) {
                return false;
            }
        }
        return true;
    }

    public static long findNthPrimeAfter(long start, int count) {
        long prime = start;
        for (int i = 0; i < count; i++) {
            prime++;
            while (!isPrime(prime)) {
                prime++;
            }
        }
        return prime;
    }
}
