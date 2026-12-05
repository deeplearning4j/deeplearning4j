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

import java.util.Arrays;
import java.util.List;

/**
 * Native {@code alpha_dropout_bp}: inputs {@code (input, mask, gradOut[, noiseShape])}, output {@code gradIn}.
 * T arguments {@code [p, alpha, beta, alphaPrime]}, I argument 0 the seed (same as {@link CustomAlphaDropOut}).
 * {@code gradIn = alpha * gradOut * mask}, and exactly {@code alpha * gradOut} when the keep probability is 1.
 */
public class AlphaDropOutBp extends DynamicCustomOp {

    private double probabilityValue;
    private double alpha;
    private double beta;
    private double alphaPrime;
    private long seed;

    public AlphaDropOutBp() {
    }

    public AlphaDropOutBp(INDArray[] inputs, double probabilityValue, double alpha, double beta,
                          double alphaPrime, long seed) {
        super(inputs, null);
        this.probabilityValue = probabilityValue;
        this.alpha = alpha;
        this.beta = beta;
        this.alphaPrime = alphaPrime;
        this.seed = seed;
        addArgs();
    }

    public AlphaDropOutBp(SameDiff sameDiff, SDVariable[] args, double probabilityValue, double alpha,
                          double beta, double alphaPrime, long seed) {
        super(sameDiff, args);
        this.probabilityValue = probabilityValue;
        this.alpha = alpha;
        this.beta = beta;
        this.alphaPrime = alphaPrime;
        this.seed = seed;
        addArgs();
    }

    private void addArgs() {
        addTArgument(probabilityValue, alpha, beta, alphaPrime);
        addIArgument(seed);
    }

    @Override
    public String opName() {
        return "alpha_dropout_bp";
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

    // The output shape comes from the native alpha_dropout_bp shape function (input shape, fresh strides).

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Arrays.asList(dataTypes.get(0));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable input = arg(0);
        SDVariable mask = arg(1);
        SDVariable u = f1.get(0);

        // gradIn = alpha * gradOut * mask (dropoutGrad_/alphaDropOutFunctorBP): linear in gradOut
        // with mask and alpha fixed, so its own gradient w.r.t. gradOut is the same
        // multiply-by-(alpha*mask). The forward always writes mask as a legitimate 0/1 keep
        // pattern (dropoutForward_) even when keepProb>=1 (every draw keeps), so this needs no
        // separate keepProb>=1 special case. mask itself is a fixed keep/drop draw -> zerosLike.
        SDVariable dGradOut = u.mul(mask).mul(alpha);
        SDVariable dInput = sameDiff.zerosLike(input);
        SDVariable dMask = sameDiff.zerosLike(mask);
        if (args().length > 3) {
            return Arrays.asList(dInput, dMask, dGradOut, sameDiff.zerosLike(arg(3)));
        }
        return Arrays.asList(dInput, dMask, dGradOut);
    }
}
