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

package org.nd4j.autodiff.samediff.rl;

import lombok.Builder;
import lombok.Data;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.TokenSample;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * Top-k / top-p (nucleus) sampling strategy for generating completions.
 *
 * Adam Gibson
 */
@Data
@Builder
public class TopKSamplingStrategy implements SamplingStrategy {

    @Builder.Default
    private int topK = 50;

    @Builder.Default
    private double topP = 0.9;

    @Builder.Default
    private double temperature = 1.0;

    @Builder.Default
    private long seed = -1;

    @Builder.Default
    private String inputVariable = null;

    @Override
    public INDArray generate(SameDiff model, INDArray prompts, int maxNewTokens, String logitVariable) {
        Random rng = seed >= 0 ? new Random(seed) : new Random();
        long batchSize = prompts.size(0);
        long promptLen = prompts.size(1);
        String resolvedInputVar = resolveInputVariable(model);

        // Build the completion token by token
        long[][] completionTokens = new long[(int) batchSize][maxNewTokens];
        INDArray currentInput = prompts.dup();

        for (int t = 0; t < maxNewTokens; t++) {
            Map<String, INDArray> inputs = new HashMap<>();
            inputs.put(resolvedInputVar, currentInput);
            Map<String, INDArray> outputs = model.output(inputs, logitVariable);
            INDArray logits = outputs.get(logitVariable);

            // Native token_sample on the last position ([batch, seq, vocab] in whole - the op
            // selects the last position): temperature by the saturating inverse-temperature
            // multiply, top-k, softmax, top-p and the seeded multinomial pick in ONE launch with
            // ONE bulk readback. The mask decision is taken on the raw logit, so a finite logit
            // row never turns into -inf at temperature < 1, and a fully masked row yields V.
            final long vocabSize = logits.size(logits.rank() - 1);
            INDArray[] sampled = Nd4j.exec(new TokenSample(logits, temperature, topK, topP, nativeSeed(rng)));
            long[] tokens = sampled[0].rank() == 0
                    ? new long[]{sampled[0].getLong(0)} : sampled[0].toLongVector();
            sampled[0].close();

            for (int b = 0; b < batchSize; b++) {
                completionTokens[b][t] = requireCandidate(tokens[b], vocabSize, t);
            }

            // Append sampled tokens to input for next step
            INDArray newTokens = Nd4j.create(completionTokens).get(
                    org.nd4j.linalg.indexing.NDArrayIndex.all(),
                    org.nd4j.linalg.indexing.NDArrayIndex.interval(0, t + 1));
            currentInput = Nd4j.concat(1, prompts, newTokens);
        }

        return Nd4j.create(completionTokens);
    }

    @Override
    public INDArray generateMultiple(SameDiff model, INDArray prompts, int numCompletions,
                                     int maxNewTokens, String logitVariable) {
        long batchSize = prompts.size(0);
        // Repeat each prompt numCompletions times
        INDArray expandedPrompts = prompts.repeat(0, numCompletions);
        INDArray completions = generate(model, expandedPrompts, maxNewTokens, logitVariable);
        return completions;
    }

    private String resolveInputVariable(SameDiff model) {
        if (inputVariable != null && !inputVariable.isEmpty()) {
            return inputVariable;
        }
        if (model.getVariable("input") != null) {
            return "input";
        }
        if (model.getVariable("input_ids") != null) {
            return "input_ids";
        }
        for (String name : model.inputs()) {
            SDVariable v = model.getVariable(name);
            if (v != null && v.isPlaceHolder()) {
                return v.name();
            }
        }
        return "input";
    }

    /**
     * Positive native sampler seed drawn from {@code rng} (a seed &lt;= 0 would make the native
     * sampler use a nondeterministic wall-clock stream), so a seeded strategy is reproducible.
     */
    private static long nativeSeed(Random rng) {
        final long value = rng.nextLong() & Long.MAX_VALUE;
        return value != 0L ? value : 1L;
    }

    /**
     * The sampled-token contract: {@code token_sample} returns the no-candidate id {@code V} for a
     * fully masked row, which is a terminal error, never a token.
     */
    private static long requireCandidate(long token, long vocabSize, int step) {
        if (token >= 0 && token < vocabSize) {
            return token;
        }
        throw new IllegalStateException("TopKSamplingStrategy: token_sample returned token " + token
                + " at step " + step + ", outside [0," + vocabSize + "). "
                + (token == vocabSize
                        ? "Every logit in the row is masked (stop suppression or filters left no "
                          + "valid candidate); generation cannot continue."
                        : "The sampler produced an invalid token id."));
    }
}
