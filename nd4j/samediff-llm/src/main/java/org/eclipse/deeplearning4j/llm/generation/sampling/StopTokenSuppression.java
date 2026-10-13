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

package org.eclipse.deeplearning4j.llm.generation.sampling;

import lombok.Builder;
import lombok.Value;
import org.nd4j.linalg.api.ops.impl.transforms.custom.SamplingPenalties;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TypicalPFilter;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XtcFilter;

import java.util.Arrays;

/**
 * The min-new-tokens stop-token suppression of one decode step - the first stage of the native
 * token-sampler pipeline ({@code tokenSamplePolicy}, {@code autoregressive_decode}): while
 * {@code generatedTokenOffset < minNewTokens}, every stop id in {@code [0, vocabSize)} is masked
 * (-inf for FLOAT/DOUBLE, the finite dtype minimum for HALF/BFLOAT16) before the penalties,
 * filters and the pick, so EOS and the other stop tokens cannot end the generation early.
 *
 * <p>The suppression runs on the device as the decode-policy Int-args tail of the first native
 * sampler op of the step ({@code withStopTokenSuppression} on {@link SamplingPenalties},
 * {@link TypicalPFilter}, {@link XtcFilter} or {@link TokenSample}); {@link #policyTailIds}
 * mirrors the Vulkan {@code activeStopIds} / {@code stopPolicyTail} selection exactly.</p>
 */
@Value
public class StopTokenSuppression {

    private static final StopTokenSuppression NONE = new StopTokenSuppression(0, 0, new int[0]);

    /** The min-new-tokens floor; 0 (or negative) disables the suppression. */
    int minNewTokens;
    /** Tokens generated so far in this decode (the native {@code generatedTokenOffset}). */
    int generatedTokenOffset;
    /** Stop / EOS ids to suppress; ids outside {@code [0, vocabSize)} are ignored. */
    int[] stopTokenIds;

    @Builder(toBuilder = true)
    public StopTokenSuppression(int minNewTokens, int generatedTokenOffset, int[] stopTokenIds) {
        this.minNewTokens = minNewTokens;
        this.generatedTokenOffset = generatedTokenOffset;
        this.stopTokenIds = stopTokenIds != null ? stopTokenIds.clone() : new int[0];
    }

    /** No suppression. */
    public static StopTokenSuppression none() {
        return NONE;
    }

    /** Suppression of {@code stopTokenIds} while {@code generatedTokenOffset < minNewTokens}. */
    public static StopTokenSuppression of(int minNewTokens, int generatedTokenOffset, int... stopTokenIds) {
        return new StopTokenSuppression(minNewTokens, generatedTokenOffset, stopTokenIds);
    }

    /** A defensive copy of the configured stop ids. */
    public int[] getStopTokenIds() {
        return stopTokenIds.clone();
    }

    /**
     * The native gate ({@code shouldSuppressStopTokens}): {@code minNewTokens > 0},
     * {@code generatedTokenOffset < minNewTokens} and at least one stop id configured.
     */
    public boolean gateOpen() {
        return minNewTokens > 0 && generatedTokenOffset < minNewTokens && stopTokenIds.length > 0;
    }

    /**
     * The stop ids the native step masks for a {@code vocabSize}-column row: empty when the gate
     * is closed, otherwise the configured ids in {@code [0, vocabSize)} in their configured order
     * (the Vulkan {@code activeStopIds}; the CPU/CUDA loop skips the same out-of-range ids).
     */
    public long[] policyTailIds(long vocabSize) {
        if (!gateOpen()) {
            return new long[0];
        }
        return Arrays.stream(stopTokenIds).filter(id -> id >= 0 && id < vocabSize).asLongStream().toArray();
    }

    /** The {@code generatedOffset} word of the native tail: {@code max(0, generatedTokenOffset)}. */
    public int policyTailOffset() {
        return Math.max(0, generatedTokenOffset);
    }

    /** True when this step masks at least one column of a {@code vocabSize}-column row. */
    public boolean suppresses(long vocabSize) {
        return policyTailIds(vocabSize).length > 0;
    }
}
