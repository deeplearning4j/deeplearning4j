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
 * Native {@code dropout}: inputs {@code (input[, noiseShape])}, outputs {@code (out, mask)}.
 * {@code probabilityValue} is the KEEP probability ({@code inverted == true}: keep = 1 - probabilityValue);
 * the output is unscaled ({@code out = x} where kept, {@code 0} where dropped) and the mask is binary.
 * The noise shape is right-aligned against the input shape; a 1 entry broadcasts one draw along that axis.
 */
public class CustomDropOut extends DynamicCustomOp {

    private boolean inverted;
    private long seed;
    private double probabilityValue;

    public CustomDropOut() {
    }

    public CustomDropOut(INDArray[] inputs, boolean inverted, long seed, double probabilityValue) {
        super(inputs, null);
        this.inverted = inverted;
        this.seed = seed;
        this.probabilityValue = probabilityValue;
        addArgs();
    }

    public CustomDropOut(SameDiff sameDiff, SDVariable[] args, boolean inverted, long seed, double probabilityValue) {
        super(sameDiff, args);
        this.inverted = inverted;
        this.seed = seed;
        this.probabilityValue = probabilityValue;
        addTArgument(probabilityValue);
        addIArgument(seed);
        addBArgument(inverted);
    }

    public CustomDropOut(SameDiff sd, SDVariable input, boolean inverted, int seed, double probabilityValue) {
        this(sd,new SDVariable[]{input},inverted,seed,probabilityValue);
    }

    public CustomDropOut(INDArray input, boolean inverted, int seed, double probabilityValue) {
        this(new INDArray[]{input},inverted,seed,probabilityValue);
    }

    private void addArgs() {
        addBArgument(inverted);
        addTArgument(probabilityValue);
        addIArgument(seed);
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }

    @Override
    public String opName() {
        return "dropout";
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

    // Output shapes come from the native "dropout" shape function: output 0 (result) and output 1 (binary
    // mask) both get the INPUT shape with fresh strides. Copying input.shapeInfoDataBuffer() here would hand
    // a view's offset/strides to freshly allocated outputs.

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        return Arrays.asList(dataTypes.get(0),dataTypes.get(0));
    }

    /**
     * Forward: {@code out = mask * x} (unscaled), so {@code dL/dx = dL/dout * mask}. The mask (output 1) is
     * fed to dropout_bp; the optional noise-shape input (arg 1) only selects the mask layout and receives a
     * zero gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        SDVariable[] in = args();
        SDVariable mask = outputVariables()[1];
        SDVariable[] bpArgs = in.length > 1
                ? new SDVariable[]{in[0], mask, f1.get(0), in[1]}
                : new SDVariable[]{in[0], mask, f1.get(0)};
        List<SDVariable> grads = new ArrayList<>(in.length);
        grads.add(new DropOutBp(sameDiff, bpArgs, inverted, seed, probabilityValue).outputVariable());
        for (int i = 1; i < in.length; i++) {
            grads.add(sameDiff.zerosLike(in[i]));
        }
        return grads;
    }
}
