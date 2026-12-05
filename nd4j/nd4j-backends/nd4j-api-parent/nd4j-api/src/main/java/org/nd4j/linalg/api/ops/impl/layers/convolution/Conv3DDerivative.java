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

package org.nd4j.linalg.api.ops.impl.layers.convolution;

import lombok.Builder;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv3DConfig;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;


@Slf4j
public class Conv3DDerivative extends Conv3D {

    public Conv3DDerivative() {}

    public Conv3DDerivative(INDArray[] inputs, INDArray[] outputs, Conv3DConfig config) {
        super(inputs, outputs, config);
    }

    @Builder(builderMethodName = "derivativeBuilder")
    public Conv3DDerivative(SameDiff sameDiff, SDVariable[] inputFunctions, Conv3DConfig conv3DConfig) {
        super(sameDiff, inputFunctions, conv3DConfig);
    }

    @Override
    public String opName() {
        return "conv3dnew_bp";
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op name found for conv3d derivative");
    }

    @Override
    public String[] tensorflowNames() {
        throw new NoOpNameFoundException("No tensorflow op name found for conv3d derivative");
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op name found for conv3d derivative");
    }

    @Override
    public String[] onnxNames() {
        throw new NoOpNameFoundException("No onnx op name found for conv3d derivative");
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // conv3dnew_bp (convolutions_conv3d.cpp:228-360) is bilinear in (input, weights) for fixed gradO:
        // gradW (line 331-336) contracts vol2col(input) against gradO, never reading weights; gradI
        // (line 347-355) contracts weights against gradO via col2vol, never reading input - the exact 3D
        // analogue of conv2d_bp's im2col/col2im pair. Same recursive substitution as Conv2DDerivative.
        boolean hasBias = args().length == 4;
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable eps = hasBias ? arg(3) : arg(2);
        SDVariable uX = f1.get(0);
        SDVariable uW = f1.get(1);

        SDVariable dX = Conv3DDerivative.derivativeBuilder().sameDiff(sameDiff).conv3DConfig(config)
                .inputFunctions(new SDVariable[]{x, uW, eps}).build().outputVariables()[0];
        SDVariable dW = Conv3DDerivative.derivativeBuilder().sameDiff(sameDiff).conv3DConfig(config)
                .inputFunctions(new SDVariable[]{uX, w, eps}).build().outputVariables()[1];
        SDVariable dEps = new Conv3D(sameDiff, uX, w, null, config).outputVariable()
                .add(new Conv3D(sameDiff, x, uW, null, config).outputVariable());

        if (!hasBias) {
            return Arrays.asList(dX, dW, dEps);
        }

        SDVariable b = arg(2);
        SDVariable dB = sameDiff.zerosLike(b);
        if (f1.size() > 2) {
            // uB is a freshly-built graph output here, not a placeholder/variable/constant, so its concrete
            // size is not resolved at doDiff-construction time - only its rank (always 1, [C]) and conv3d's
            // fixed rank-5 activation layout are. Broadcast via expandDims rather than a literal-shape reshape.
            SDVariable uB = f1.get(2);
            int channelAxis = config.isNCDHW() ? 1 : 4;
            SDVariable broadcastable = uB;
            for (int i = 0; i < channelAxis; i++) {
                broadcastable = sameDiff.expandDims(broadcastable, 0);
            }
            for (int i = channelAxis + 1; i < 5; i++) {
                broadcastable = sameDiff.expandDims(broadcastable, i);
            }
            dEps = dEps.add(broadcastable);
        }
        return Arrays.asList(dX, dW, dB, dEps);
    }

    @Override
    public int getNumOutputs(){
        //Fwd inputs: input, weight, optional bias
        //Bwd inputs: input, input grad, weight, optional bias
        if(args().length == 4){
            return 3;   //Includes bias
        } else {
            return 2;   //No bias - only input + weight grads
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;  //Original inputs + gradient at
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // One gradient per input except the upstream gradient (the last input), each in the upstream gradient's
        // type: the native shape function types every output by gradO, whatever the data's or the weights' type.
        return new ArrayList<>(Collections.nCopies(n - 1, inputDataTypes.get(n - 1)));
    }
}
