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

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Native {@code dropout_bp}: inputs {@code (input, mask, gradOut[, noiseShape])}, output {@code gradIn}.
 * {@code gradIn = gradOut * mask}, and exactly {@code gradOut} when the keep probability is 1. The mask is
 * output 1 of {@link CustomDropOut}; the noise shape is validated only (the mask is already broadcast).
 */
@NoArgsConstructor
public class DropOutBp extends DynamicCustomOp {

    private boolean inverted;
    private long seed;
    private double probabilityValue;

    public DropOutBp(INDArray[] inputs, boolean inverted, long seed, double probabilityValue) {
        super(inputs, null);
        this.inverted = inverted;
        this.seed = seed;
        this.probabilityValue = probabilityValue;
        addArgs();
    }

    public DropOutBp(SameDiff sameDiff, SDVariable[] args, boolean inverted, long seed, double probabilityValue) {
        super(sameDiff, args);
        this.inverted = inverted;
        this.seed = seed;
        this.probabilityValue = probabilityValue;
        addArgs();
    }

    private void addArgs() {
        addBArgument(inverted);
        addTArgument(probabilityValue);
        addIArgument(seed);
    }

    @Override
    public String opName() {
        return "dropout_bp";
    }

    @Override
    public void configureFromArguments() {
        if(!tArguments.isEmpty()) {
            this.probabilityValue = tArguments.get(0);
        }

        if(!bArguments.isEmpty()) {
            this.inverted = bArguments.get(0);
        }

        if(!iArguments.isEmpty()) {
            this.seed = iArguments.get(0);
        }
    }

    // The output shape comes from the native dropout_bp shape function (input shape, fresh strides);
    // returning input.shapeInfoDataBuffer() would give the gradient a view's offset/strides.

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Arrays.asList(dataTypes.get(0));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable input = arg(0);
        SDVariable mask = arg(1);
        SDVariable u = f1.get(0);

        // gradIn = gradOut * mask (dropOutFunctorBP): linear in gradOut with mask held fixed, so
        // its own gradient w.r.t. gradOut is the same multiply-by-mask. mask is a fixed keep/drop
        // draw (not a continuous parameter), matching every other mask in this scope -> zerosLike.
        SDVariable dGradOut = u.mul(mask);
        SDVariable dInput = sameDiff.zerosLike(input);
        SDVariable dMask = sameDiff.zerosLike(mask);
        if (args().length > 3) {
            return Arrays.asList(dInput, dMask, dGradOut, sameDiff.zerosLike(arg(3)));
        }
        return Arrays.asList(dInput, dMask, dGradOut);
    }
}
