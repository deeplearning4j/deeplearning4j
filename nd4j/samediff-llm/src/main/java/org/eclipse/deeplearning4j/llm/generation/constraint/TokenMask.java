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

package org.eclipse.deeplearning4j.llm.generation.constraint;

import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;

import java.util.Arrays;

/**
 * The value-independent allowed-token set of one constrained decode step, as the packed INT32
 * allow-bitmask the native sampler ops take as their optional token-mask input
 * ({@link TokenSample#withTokenMask}): {@code ceil(V / 32)} words, bit {@code (v & 31)} of word
 * {@code (v >> 5)} set = token {@code v} allowed.
 *
 * <p>Built by {@link ConstraintMasker} from token ids only (a ranked candidate list), never from
 * logit values; the sampler applies it on the device, where a cleared token reads as the dtype
 * mask sentinel. A rejected candidate is excluded with {@link #clear} and the words re-uploaded.
 * Not thread-safe: one decode step owns its mask.</p>
 */
public final class TokenMask {

    private final int vocabSize;
    private final int[] words;
    private final boolean narrowedToTopK;
    private int allowedCount;

    TokenMask(int vocabSize, boolean narrowedToTopK) {
        if (vocabSize <= 0) {
            throw new IllegalArgumentException("vocabSize must be positive; got: " + vocabSize);
        }
        this.vocabSize = vocabSize;
        this.words = new int[TokenSample.tokenMaskWords(vocabSize)];
        this.narrowedToTopK = narrowedToTopK;
    }

    /** Words per mask row for {@code vocabSize} tokens ({@code ceil(vocabSize / 32)}). */
    public static int wordCount(int vocabSize) {
        return TokenSample.tokenMaskWords(vocabSize);
    }

    /** Allow token {@code id} (ids outside {@code [0, V)} are rejected). */
    void allow(int id) {
        checkId(id);
        int bit = 1 << (id & 31);
        int word = id >>> 5;
        if ((words[word] & bit) == 0) {
            words[word] |= bit;
            allowedCount++;
        }
    }

    /** Set token {@code id}'s bit to {@code allowed}. */
    void set(int id, boolean allowed) {
        if (allowed) {
            allow(id);
        } else {
            clear(id);
        }
    }

    /**
     * Exclude token {@code id} (a candidate the exact sequence decode rejected, or a column the
     * caller knows holds no usable logit, such as NaN).
     *
     * @return true when the token was allowed before the call
     */
    public boolean clear(int id) {
        checkId(id);
        int bit = 1 << (id & 31);
        int word = id >>> 5;
        if ((words[word] & bit) == 0) {
            return false;
        }
        words[word] &= ~bit;
        allowedCount--;
        return true;
    }

    /** Whether token {@code id} is allowed; false for ids outside {@code [0, V)}. */
    public boolean allows(int id) {
        return id >= 0 && id < vocabSize && TokenSample.tokenMaskAllows(words, id);
    }

    /** A copy of the packed words, ready for {@code Nd4j.createFromArray(int[])}. */
    public int[] words() {
        return words.clone();
    }

    /**
     * Packed word {@code index} ({@code tokens [32 * index, 32 * index + 32)}): after a
     * {@link #clear} of token {@code id} only word {@code id >>> 5} changed, so a caller holding
     * the uploaded mask rewrites that single word.
     */
    public int word(int index) {
        return words[index];
    }

    /** Number of allowed tokens. */
    public int allowedCount() {
        return allowedCount;
    }

    /** True when no token is allowed: the sampler returns the no-candidate id {@code V}. */
    public boolean isEmpty() {
        return allowedCount == 0;
    }

    /** The vocabulary width {@code V} this mask covers. */
    public int vocabSize() {
        return vocabSize;
    }

    /**
     * True when the step kept only legal top-K candidates (strategy A); false when no top-K
     * candidate was legal and the mask widened to the full vocabulary (strategy B).
     */
    public boolean isNarrowedToTopK() {
        return narrowedToTopK;
    }

    /** The allowed token ids in ascending order. */
    public int[] allowedTokens() {
        int[] ids = new int[allowedCount];
        int n = 0;
        for (int w = 0; w < words.length; w++) {
            int bits = words[w];
            while (bits != 0) {
                int low = Integer.numberOfTrailingZeros(bits);
                ids[n++] = (w << 5) + low;
                bits &= bits - 1;
            }
        }
        return ids;
    }

    /**
     * Host application of the mask to a logits row (the reference the device path is tested
     * against): allowed, non-NaN columns keep their value, every other column becomes
     * {@link Float#NEGATIVE_INFINITY}. The input is not modified.
     */
    public float[] applyTo(float[] logits) {
        if (logits == null || logits.length != vocabSize) {
            throw new IllegalArgumentException("logits must hold exactly " + vocabSize + " values; got "
                    + (logits == null ? "null" : logits.length));
        }
        float[] masked = new float[vocabSize];
        Arrays.fill(masked, Float.NEGATIVE_INFINITY);
        for (int w = 0; w < words.length; w++) {
            int bits = words[w];
            while (bits != 0) {
                int id = (w << 5) + Integer.numberOfTrailingZeros(bits);
                float value = logits[id];
                if (!Float.isNaN(value)) {
                    masked[id] = value;
                }
                bits &= bits - 1;
            }
        }
        return masked;
    }

    private void checkId(int id) {
        if (id < 0 || id >= vocabSize) {
            throw new IllegalArgumentException("token id " + id + " outside [0, " + vocabSize + ")");
        }
    }

    @Override
    public String toString() {
        return "TokenMask{vocabSize=" + vocabSize + ", allowed=" + allowedCount
                + ", narrowedToTopK=" + narrowedToTopK + '}';
    }
}
