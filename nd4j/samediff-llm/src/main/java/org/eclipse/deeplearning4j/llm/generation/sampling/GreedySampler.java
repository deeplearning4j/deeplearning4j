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

import org.nd4j.linalg.api.ndarray.INDArray;

/**
 * Greedy sampling strategy that always selects the highest probability token.
 *
 * <p>Greedy decoding is deterministic and produces the same output for the
 * same input. It tends to produce more coherent but potentially repetitive text.</p>
 *
 * <p>Selection uses the native {@code token_sample} greedy contract (one kernel, one readback,
 * same cost as argmax): a masked logit (at or below the dtype mask sentinel, e.g. -inf written by
 * a logits processor) is never a candidate and exact ties go to the lowest index. A row with every
 * logit masked raises {@link SampledTokenContract.NoValidCandidateException} instead of silently
 * yielding token 0.</p>
 *
 * @author Eclipse Deeplearning4j Contributors
 */
public class GreedySampler implements Sampler {

    /** Loop name carried by the no-candidate error. */
    static final String LOOP = "GreedySampler";
    /** The {@link Sampler} interface carries no decode step; -1 marks it as unknown. */
    static final int UNKNOWN_STEP = -1;

    /**
     * Greedy token of the FIRST row, exactly the row {@link CompositeSampler#sample} draws from:
     * {@code [V]} is the row itself, {@code [N, V]} (C or F order) and higher ranks select
     * {@code [0, ..., 0, :]} as a view (no copy). One {@code token_sample} launch on that row and
     * one scalar device-to-host read. The former path reshaped the whole {@code [N, V]} input to
     * {@code [N * V]} and returned a flattened index (row 1's best column came back as
     * {@code V + c}, rejected as an invalid id). Use {@link #sampleBatch} for one token per row.
     *
     * @throws SampledTokenContract.NoValidCandidateException when every column of the first row is
     *                                                        masked
     */
    @Override
    public int sample(INDArray logits) {
        final INDArray firstRow = logits.rank() <= 1 ? logits : logits.tensorAlongDimension(0, logits.rank() - 1);
        return SamplerUtils.greedyCandidate(firstRow, LOOP, UNKNOWN_STEP);
    }

    @Override
    public int[] sampleBatch(INDArray logits) {
        return SamplerUtils.greedyCandidates(logits, LOOP, UNKNOWN_STEP);
    }

    /**
     * The native GREEDY policy: stop-token suppression, penalties, argmax. With a token penalty
     * the suppression rides on the {@code sampling_penalties} launch ({@link Sampler}'s default);
     * without one it rides on the greedy {@code token_sample} launch itself - no extra launch.
     */
    @Override
    public int sample(INDArray logits, SamplingConfig config, INDArray historyIds, StopTokenSuppression stops) {
        if (SamplerUtils.tokenPenaltiesActive(config, historyIds)) {
            return Sampler.super.sample(logits, config, historyIds, stops);
        }
        final INDArray firstRow = logits.rank() <= 1 ? logits : logits.tensorAlongDimension(0, logits.rank() - 1);
        return SamplerUtils.greedyCandidate(firstRow, stops, LOOP, UNKNOWN_STEP);
    }

    /** {@link #sample(INDArray, SamplingConfig, INDArray, StopTokenSuppression)} for every row. */
    @Override
    public int[] sampleBatch(INDArray logits, SamplingConfig config, INDArray historyIds,
                             StopTokenSuppression stops) {
        if (SamplerUtils.tokenPenaltiesActive(config, historyIds)) {
            return Sampler.super.sampleBatch(logits, config, historyIds, stops);
        }
        return SamplerUtils.greedyCandidates(logits, stops, LOOP, UNKNOWN_STEP);
    }

    @Override
    public INDArray getDistribution(INDArray logits) {
        // Return softmax distribution for analysis, even though we just take argmax
        return SamplerUtils.softmax(logits);
    }

    @Override
    public String getName() {
        return "greedy";
    }
}
