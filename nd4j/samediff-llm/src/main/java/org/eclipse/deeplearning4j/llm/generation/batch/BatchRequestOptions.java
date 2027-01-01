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
package org.eclipse.deeplearning4j.llm.generation.batch;

import lombok.Builder;
import lombok.Getter;
import org.eclipse.deeplearning4j.llm.generation.constraint.TextConstraint;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

/**
 * Per-request real-time serving options for {@link ContinuousBatchEngine}:
 * priority tier, wall-clock deadline, multi-LoRA adapter ID, streaming stop sequences,
 * and constrained-decoding grammar / custom logit mask.
 */
@Getter
@Builder(toBuilder = true)
public final class BatchRequestOptions {

    public static final BatchRequestOptions DEFAULT = BatchRequestOptions.builder().build();

    /** Higher priority schedules ahead of lower priority (default 0; equal priority is FIFO). */
    @Builder.Default
    private final int priority = 0;

    /** Wall-clock epoch millis deadline after which the request expires (0 = no deadline). */
    @Builder.Default
    private final long deadlineEpochMs = 0L;

    /** Optional LoRA adapter identifier for multi-adapter batched routing (null = base model). */
    private final String adapterId;

    /** Optional text stop sequences enforced with streaming suffix holdback. */
    @Builder.Default
    private final List<String> stopSequences = Collections.emptyList();

    /** Optional per-request terminal stop token IDs merged with engine defaults. */
    @Builder.Default
    private final Set<Integer> stopTokenIds = Collections.emptySet();

    /** Optional incremental grammar/JSON/tool constraint applied per decode step. */
    private final TextConstraint textConstraint;

    /**
     * Optional custom per-step logit mask supplier receiving generated token IDs so far and
     * returning a device-resident mask tensor (0 = mask out / 1 = allow, or null for unconstrained).
     */
    private final Function<int[], INDArray> logitMaskSupplier;

    /**
     * Optional additive per-token logit bias (OpenAI {@code logit_bias}, typically clamped to [-100, 100]).
     */
    @Builder.Default
    private final Map<Integer, Float> logitBias = Collections.emptyMap();

    /** Whether to compute and return per-token logprobs in {@code GenerationResult}. */
    @Builder.Default
    private final boolean includeLogprobs = false;

    /** Number of top alternative token logprobs to record per generated token (0..20). */
    @Builder.Default
    private final int topLogprobs = 0;
}
