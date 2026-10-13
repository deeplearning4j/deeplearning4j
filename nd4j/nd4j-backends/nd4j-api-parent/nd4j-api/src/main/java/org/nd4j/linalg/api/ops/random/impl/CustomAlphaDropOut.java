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

package org.nd4j.linalg.api.ops.random.impl;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Native {@code alpha_dropout}: inputs {@code (input[, noiseShape])}, outputs {@code (out, mask)}.
 * <p>
 * T arguments are {@code [p, alpha, beta, alphaPrime]} (the same order as the legacy {@link AlphaDropOut}
 * extra args), I argument 0 is the seed. {@code p} is the KEEP probability. Kept elements become
 * {@code alpha * x + beta}, dropped elements {@code alpha * alphaPrime + beta}; the mask is binary.
 * Unlike the legacy {@link AlphaDropOut} random op this op exposes the mask, so it is differentiable:
 * {@code dL/dx = alpha * dL/dout * mask} (see {@link AlphaDropOutBp}).
 */
public class CustomAlphaDropOut extends DynamicCustomOp {

    private double probabilityValue;
    private double alpha;
    private double beta;
    private double alphaPrime;
    private long seed;

    public CustomAlphaDropOut() {
    }

    public CustomAlphaDropOut(INDArray[] inputs, double probabilityValue, double alpha, double beta,
                              double alphaPrime, long seed) {
        super(inputs, null);
        this.probabilityValue = probabilityValue;
        this.alpha = alpha;
        this.beta = beta;
        this.alphaPrime = alphaPrime;
        this.seed = seed;
        addArgs();
    }

    public CustomAlphaDropOut(INDArray input, double probabilityValue, double alpha, double beta,
                              double alphaPrime, long seed) {
        this(new INDArray[]{input}, probabilityValue, alpha, beta, alphaPrime, seed);
    }

    public CustomAlphaDropOut(SameDiff sameDiff, SDVariable[] args, double probabilityValue, double alpha,
                              double beta, double alphaPrime, long seed) {
        super(sameDiff, args);
        this.probabilityValue = probabilityValue;
        this.alpha = alpha;
        this.beta = beta;
        this.alphaPrime = alphaPrime;
        this.seed = seed;
        addArgs();
    }

    public CustomAlphaDropOut(SameDiff sameDiff, SDVariable input, double probabilityValue, double alpha,
                              double beta, double alphaPrime, long seed) {
        this(sameDiff, new SDVariable[]{input}, probabilityValue, alpha, beta, alphaPrime, seed);
    }

    private void addArgs() {
        addTArgument(probabilityValue, alpha, beta, alphaPrime);
        addIArgument(seed);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public String opName() {
        return "alpha_dropout";
    }

    @Override
    public void configureFromArguments() {
        if(tArguments.size() > 3) {
            this.probabilityValue = tArguments.get(0);
            this.alpha = tArguments.get(1);
            this.beta = tArguments.get(2);
            this.alphaPrime = tArguments.get(3);
        }

        if(!iArguments.isEmpty()) {
            this.seed = iArguments.get(0);
        }
    }

    // Output shapes come from the native "alpha_dropout" shape function: result and mask both get the
    // INPUT shape with fresh strides.

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Arrays.asList(dataTypes.get(0), dataTypes.get(0));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable[] in = args();
        SDVariable mask = outputVariables()[1];
        SDVariable[] bpArgs = in.length > 1
                ? new SDVariable[]{in[0], mask, f1.get(0), in[1]}
                : new SDVariable[]{in[0], mask, f1.get(0)};
        List<SDVariable> grads = new ArrayList<>(in.length);
        grads.add(new AlphaDropOutBp(sameDiff, bpArgs, probabilityValue, alpha, beta, alphaPrime, seed)
                .outputVariable());
        for (int i = 1; i < in.length; i++) {
            grads.add(sameDiff.zerosLike(in[i]));
        }
        return grads;
    }
}
