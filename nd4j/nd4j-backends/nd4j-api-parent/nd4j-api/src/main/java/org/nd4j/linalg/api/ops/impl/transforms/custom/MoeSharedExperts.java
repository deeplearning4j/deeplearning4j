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
 * Mixture of Experts with Shared Experts (IBM Granite 4.0 pattern)
 *
 * Combines an always-on shared expert (SwiGLU) with top-K routed experts:
 * output = shared_expert(input) + weighted_sum(routed_experts(input))
 *
 * Inputs:
 *   0: input [batch, seq_len, hidden_size]
 *   1: router_weights [hidden_size, num_routed_experts]
 *   2: routed_expert_weights [num_routed_experts, hidden_size, expert_hidden]
 *   3: shared_gate_proj [hidden_size, shared_intermediate_size]
 *   4: shared_up_proj [hidden_size, shared_intermediate_size]
 *   5: shared_down_proj [shared_intermediate_size, hidden_size]
 *   6: routed_expert_bias (optional)
 *
 * Outputs:
 *   0: output [batch, seq_len, hidden_size]
 *   1: router_probs [batch, seq_len, num_routed_experts]: the router's softmax over every routed expert, before the
 *      selection, the renormalization and any capacity drop
 *   2: expert_indices [batch, seq_len, top_k] (INT64): the experts the router selected for each token, descending by
 *      router probability, the lower expert index first among equal probabilities; an assignment dropped by the
 *      capacity is still listed
 *
 * Capacity: the capacity factor is a per-expert capacity. A factor {@code <= 0}, the default, is unlimited: every token
 * applies every expert the router selected for it, and no argument is sent to the native op. A positive factor bounds
 * each routed expert to {@code ceil(capacityFactor * tokens * topK / numRoutedExperts)} tokens, where
 * {@code tokens = batch * seq_len} (computed in double and limited to {@code tokens}, which can never bind). The tokens
 * are visited in ascending flat order ({@code b * seq_len + s}) and an expert keeps the first {@code capacity} of them
 * that selected it; every later token loses that expert. A dropped assignment contributes nothing for that token and
 * expert: its score is neither redistributed to the token's other experts nor renormalized ({@code normalizeProbs}
 * renormalizes the top-k selection as the router made it, before any drop). The shared expert is never limited, so a
 * token that lost every routed expert is the shared expert's output alone.
 *
 * The router logits, the softmax, the top-k scores, the shared and routed dot products and the weighted sum accumulate in
 * the accumulator type (double for DOUBLE, float otherwise) and round to the input's type once, when stored.
 *
 * @author Eclipse Deeplearning4j
 */
@NoArgsConstructor
@Getter
public class MoeSharedExperts extends DynamicCustomOp {

    private int numRoutedExperts;
    private int topK = 2;
    private boolean normalizeProbs = true;
    /** Per-expert capacity factor; {@code <= 0} (the default) is unlimited. See the class documentation. */
    private double capacityFactor = 0.0;

    public MoeSharedExperts(@NonNull INDArray input, @NonNull INDArray routerWeights,
                            @NonNull INDArray routedExpertWeights, @NonNull INDArray sharedGateProj,
                            @NonNull INDArray sharedUpProj, @NonNull INDArray sharedDownProj,
                            int numRoutedExperts, int topK) {
        super(new INDArray[]{input, routerWeights, routedExpertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj}, null);
        this.numRoutedExperts = numRoutedExperts;
        this.topK = topK;
        addArgs();
    }

    public MoeSharedExperts(@NonNull INDArray input, @NonNull INDArray routerWeights,
                            @NonNull INDArray routedExpertWeights, @NonNull INDArray sharedGateProj,
                            @NonNull INDArray sharedUpProj, @NonNull INDArray sharedDownProj,
                            INDArray routedExpertBias, int numRoutedExperts, int topK,
                            boolean normalizeProbs, double capacityFactor) {
        super(routedExpertBias != null ?
                new INDArray[]{input, routerWeights, routedExpertWeights,
                        sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias} :
                new INDArray[]{input, routerWeights, routedExpertWeights,
                        sharedGateProj, sharedUpProj, sharedDownProj}, null);
        this.numRoutedExperts = numRoutedExperts;
        this.topK = topK;
        this.normalizeProbs = normalizeProbs;
        this.capacityFactor = capacityFactor;
        addArgs();
    }

    public MoeSharedExperts(@NonNull SameDiff sd, @NonNull SDVariable input,
                            @NonNull SDVariable routerWeights, @NonNull SDVariable routedExpertWeights,
                            @NonNull SDVariable sharedGateProj, @NonNull SDVariable sharedUpProj,
                            @NonNull SDVariable sharedDownProj,
                            int numRoutedExperts, int topK) {
        super(null, sd, new SDVariable[]{input, routerWeights, routedExpertWeights,
                sharedGateProj, sharedUpProj, sharedDownProj}, false);
        this.numRoutedExperts = numRoutedExperts;
        this.topK = topK;
        addArgs();
    }

    public MoeSharedExperts(@NonNull SameDiff sd, @NonNull SDVariable input,
                            @NonNull SDVariable routerWeights, @NonNull SDVariable routedExpertWeights,
                            @NonNull SDVariable sharedGateProj, @NonNull SDVariable sharedUpProj,
                            @NonNull SDVariable sharedDownProj, SDVariable routedExpertBias,
                            int numRoutedExperts, int topK, boolean normalizeProbs,
                            double capacityFactor) {
        super(null, sd, routedExpertBias != null ?
                new SDVariable[]{input, routerWeights, routedExpertWeights,
                        sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias} :
                new SDVariable[]{input, routerWeights, routedExpertWeights,
                        sharedGateProj, sharedUpProj, sharedDownProj}, false);
        this.numRoutedExperts = numRoutedExperts;
        this.topK = topK;
        this.normalizeProbs = normalizeProbs;
        this.capacityFactor = capacityFactor;
        addArgs();
    }

    private void addArgs() {
        Preconditions.checkArgument(!Double.isNaN(capacityFactor), "capacityFactor must not be NaN, got %s",
                capacityFactor);
        addIArgument(numRoutedExperts, topK, normalizeProbs ? 1 : 0);
        // An absent argument and a factor <= 0 both mean unlimited capacity: only a positive factor is sent
        if (capacityFactor > 0.0) {
            addTArgument(capacityFactor);
        }
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() > 0) {
            this.numRoutedExperts = iArguments.get(0).intValue();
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
        return "moe_shared_experts";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 6,
                "Expected at least 6 input data types for %s, got %s", getClass(), inputDataTypes);
        DataType inputType = inputDataTypes.get(0);
        return Arrays.asList(inputType, inputType, DataType.INT64);
    }

    @Override
    public int getNumOutputs() {
        return 3;
    }

    @Override
    public String onnxName() {
        return "MoeSharedExperts";
    }
}
