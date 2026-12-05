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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Mixture of Experts (MoE) Layer
 *
 * Implements sparse MoE routing where each token is processed by top-k
 * selected experts. Used in models like DeepSeek, Mixtral, etc.
 *
 * Inputs:
 *   0: input [batch, seq_len, hidden_size] - input embeddings
 *   1: router_weights [hidden_size, num_experts] - router projection
 *   2: expert_weights [num_experts, hidden_size, expert_hidden] - expert weight matrices; expert_hidden must equal
 *      hidden_size (each expert's result is added into the hidden_size-wide output element for element)
 *   3: expert_bias [num_experts, expert_hidden] (optional) - expert biases
 *
 * Outputs (the native mixture_of_experts op produces them in this order):
 *   0: output [batch, seq_len, hidden_size] - combined expert outputs
 *   1: router_probs [batch, seq_len, num_experts] - the softmax of the router logits over every expert, before the
 *      top-k selection and before any renormalization
 *   2: expert_indices [batch, seq_len, top_k], INT64 - the selected experts, descending by router probability, the
 *      lower expert index first among equal probabilities
 *
 * The native op also accepts a returnRouterLogits boolean argument that appends the router logits
 * [batch, seq_len, num_experts] as a fourth output; this class never sends it, so it is only reachable by a
 * caller that builds the native op itself.
 *
 * Capacity: the capacity factor is a per-expert capacity, taken exactly as {@link MoeSharedExperts} takes it. A factor
 * {@code <= 0}, the default, is unlimited: every token applies every expert the router selected for it, and no argument
 * is sent to the native op. A positive factor bounds each expert to
 * {@code ceil(capacityFactor * tokens * topK / numExperts)} tokens, where {@code tokens = batch * seq_len} (computed in
 * double and limited to {@code tokens}, which can never bind). The tokens are visited in ascending flat order
 * ({@code b * seq_len + s}) and an expert keeps the first {@code capacity} of them that selected it; every later token
 * loses that expert. A dropped assignment contributes nothing for that token and expert: its score is neither
 * redistributed to the token's other experts nor renormalized ({@code normalizeProbs} renormalizes the top-k selection as
 * the router made it, before any drop), and the router probabilities and expert indices report the router's choice before
 * any drop. A token that lost every one of its experts outputs zeros: this op has no always-on expert, and a dropped
 * assignment adds neither its expert's result nor its bias. A graph serialized when this argument was accepted and
 * ignored carries the old default of {@code 1.0}; it now applies the capacity that factor names (ADR-0186).
 *
 * The router logits, the softmax, the top-k scores, each expert's dot products and the weighted sum accumulate in the
 * accumulator type (double for DOUBLE, float otherwise) and are rounded to the input's type once, when stored.
 *
 * @author Eclipse Deeplearning4j
 */
@NoArgsConstructor
@Getter
public class MixtureOfExperts extends DynamicCustomOp {

    private int numExperts;
    private int topK = 2;
    // normalizeProbs=false is the gradient-safe default.
    // When true the top-K softmax scores are renormalized to sum to 1, which amplifies
    // backward gradients by ~numExperts/topK (the "~30x too large gradients" bug).
    // Only set to true for inference-only (non-training) use-cases.
    private boolean normalizeProbs = false;
    /** Per-expert capacity factor; {@code <= 0} (the default) is unlimited. See the class documentation. */
    private double capacityFactor = 0.0;

    /**
     * Create a Mixture of Experts operation.
     *
     * @param input Input embeddings [batch, seq_len, hidden_size]
     * @param routerWeights Router projection [hidden_size, num_experts]
     * @param expertWeights Expert weight matrices [num_experts, hidden_size, expert_hidden]
     * @param numExperts Total number of experts
     * @param topK Number of experts to route to per token
     */
    public MixtureOfExperts(@NonNull INDArray input, @NonNull INDArray routerWeights,
                           @NonNull INDArray expertWeights, int numExperts, int topK) {
        super(new INDArray[]{input, routerWeights, expertWeights}, null);
        this.numExperts = numExperts;
        this.topK = topK;
        addArgs();
    }

    /**
     * Create a Mixture of Experts operation with expert bias.
     *
     * @param input Input embeddings [batch, seq_len, hidden_size]
     * @param routerWeights Router projection [hidden_size, num_experts]
     * @param expertWeights Expert weight matrices [num_experts, hidden_size, expert_hidden]
     * @param expertBias Expert biases [num_experts, expert_hidden]
     * @param numExperts Total number of experts
     * @param topK Number of experts to route to per token
     * @param normalizeProbs Whether to normalize router probabilities
     * @param capacityFactor Per-expert capacity factor: {@code <= 0} is unlimited, a positive factor bounds each expert
     *                       to {@code ceil(capacityFactor * tokens * topK / numExperts)} tokens (see the class
     *                       documentation); NaN is rejected
     */
    public MixtureOfExperts(@NonNull INDArray input, @NonNull INDArray routerWeights,
                           @NonNull INDArray expertWeights, INDArray expertBias,
                           int numExperts, int topK, boolean normalizeProbs, double capacityFactor) {
        super(expertBias != null ?
                new INDArray[]{input, routerWeights, expertWeights, expertBias} :
                new INDArray[]{input, routerWeights, expertWeights}, null);
        this.numExperts = numExperts;
        this.topK = topK;
        this.normalizeProbs = normalizeProbs;
        this.capacityFactor = capacityFactor;
        addArgs();
    }

    /**
     * Create a Mixture of Experts for SameDiff.
     *
     * @param sd SameDiff instance
     * @param input Input embeddings [batch, seq_len, hidden_size]
     * @param routerWeights Router projection [hidden_size, num_experts]
     * @param expertWeights Expert weight matrices [num_experts, hidden_size, expert_hidden]
     * @param numExperts Total number of experts
     * @param topK Number of experts to route to per token
     */
    public MixtureOfExperts(@NonNull SameDiff sd, @NonNull SDVariable input,
                           @NonNull SDVariable routerWeights, @NonNull SDVariable expertWeights,
                           int numExperts, int topK) {
        super(null, sd, new SDVariable[]{input, routerWeights, expertWeights}, false);
        this.numExperts = numExperts;
        this.topK = topK;
        addArgs();
    }

    /**
     * Create a Mixture of Experts for SameDiff with all options.
     *
     * @param sd SameDiff instance
     * @param input Input embeddings
     * @param routerWeights Router projection
     * @param expertWeights Expert weight matrices
     * @param expertBias Expert biases (optional, can be null)
     * @param numExperts Total number of experts
     * @param topK Number of experts to route to per token
     * @param normalizeProbs Whether to normalize router probabilities
     * @param capacityFactor Per-expert capacity factor: {@code <= 0} is unlimited, a positive factor bounds each expert
     *                       to {@code ceil(capacityFactor * tokens * topK / numExperts)} tokens (see the class
     *                       documentation); NaN is rejected
     */
    public MixtureOfExperts(@NonNull SameDiff sd, @NonNull SDVariable input,
                           @NonNull SDVariable routerWeights, @NonNull SDVariable expertWeights,
                           SDVariable expertBias, int numExperts, int topK,
                           boolean normalizeProbs, double capacityFactor) {
        super(null, sd, expertBias != null ?
                new SDVariable[]{input, routerWeights, expertWeights, expertBias} :
                new SDVariable[]{input, routerWeights, expertWeights}, false);
        this.numExperts = numExperts;
        this.topK = topK;
        this.normalizeProbs = normalizeProbs;
        this.capacityFactor = capacityFactor;
        addArgs();
    }

    private void addArgs() {
        Preconditions.checkArgument(!Double.isNaN(capacityFactor), "capacityFactor must not be NaN, got %s",
                capacityFactor);
        addIArgument(numExperts, topK, normalizeProbs ? 1 : 0);
        // An absent argument and a factor <= 0 both mean unlimited capacity: only a positive factor is sent
        if (capacityFactor > 0.0) {
            addTArgument(capacityFactor);
        }
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) {
            this.numExperts = iArguments.get(0).intValue();
        }
        if (iArguments.size() > 1) {
            this.topK = iArguments.get(1).intValue();
        }
        if (iArguments.size() > 2) {
            this.normalizeProbs = iArguments.get(2) != 0;
        }
        if (tArguments.size() > 0) {
            this.capacityFactor = tArguments.get(0);
        }
    }

    @Override
    public String opName() {
        return "mixture_of_experts";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 3,
                "Expected at least 3 input data types for %s, got %s", getClass(), inputDataTypes);
        DataType inputType = inputDataTypes.get(0);
        // Output 0: output [batch, seq, expert_hidden] - same as input
        // Output 1: router_probs [batch, seq, num_experts] - same as input
        // Output 2: expert_indices [batch, seq, top_k] - INT64
        return Arrays.asList(inputType, inputType, DataType.INT64);
    }

    @Override
    public int getNumOutputs() {
        return 3;
    }

    @Override
    public String onnxName() {
        return "MixtureOfExperts";
    }
}
