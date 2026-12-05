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
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;


@Slf4j
public class Conv2DDerivative extends Conv2D {

    @Builder(builderMethodName = "derivativeBuilder")
    public Conv2DDerivative(SameDiff sameDiff, SDVariable[] inputFunctions, Conv2DConfig config) {
        super(sameDiff, inputFunctions, config);
    }

    public Conv2DDerivative() {}



    @Override
    public String onnxName() {
       throw new NoOpNameFoundException("No op name found for backwards.");
    }

    @Override
    public String tensorflowName() {
       throw new NoOpNameFoundException("No op name found for backwards");
    }

    @Override
    public String[] tensorflowNames() {
        throw new NoOpNameFoundException("No op name found for backwards");
    }

    @Override
    public String opName() {
        return "conv2d_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // conv2d_bp (convolutions_conv2dBP.cpp:40-233) is bilinear in (input, weights) for fixed gradO: gradW
        // (line 121) contracts im2col(input) against gradO and never reads weights' values; gradI (line 176)
        // contracts weights against gradO via col2im and never reads input's values. For any bilinear
        // F(a,b), with gradA/gradB its standard backprop adjoints, d<gradA,uA>/db = gradB-formula(a:=uA) and
        // d<gradB,uB>/da = gradA-formula(b:=uB), while d(.)/deps = F(uA,b) + F(a,uB) (MmulBp's own recursive
        // trick, generalized). Here a=input, b=weights, F=conv2d, gradA=gradI, gradB=gradW.
        boolean hasBias = args().length == 4;
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable eps = hasBias ? arg(3) : arg(2);
        SDVariable uX = f1.get(0);
        SDVariable uW = f1.get(1);

        SDVariable dX = Conv2DDerivative.derivativeBuilder().sameDiff(sameDiff).config(config)
                .inputFunctions(new SDVariable[]{x, uW, eps}).build().outputVariables()[0];
        SDVariable dW = Conv2DDerivative.derivativeBuilder().sameDiff(sameDiff).config(config)
                .inputFunctions(new SDVariable[]{uX, w, eps}).build().outputVariables()[1];
        SDVariable dEps = new Conv2D(sameDiff, uX, w, null, config).outputVariable()
                .add(new Conv2D(sameDiff, x, uW, null, config).outputVariable());

        if (!hasBias) {
            return Arrays.asList(dX, dW, dEps);
        }

        // gradB (line 164-173) is a plain reduceSum of gradO over every non-channel axis, independent of
        // input/weights/bias values; bias itself is never read (confirmed: bias only supplies gradB's output
        // shape). So dBias is always zero, and the only second-order contribution from the gradB branch is
        // the adjoint of that reduceSum (= broadcast) feeding into dEps.
        SDVariable b = arg(2);
        SDVariable dB = sameDiff.zerosLike(b);
        if (f1.size() > 2) {
            // uB is a freshly-built graph output at this point (not a placeholder/variable/constant), so its
            // concrete size is not resolved at doDiff-construction time - only its rank (always 1, [C]) and
            // conv2d's fixed rank-4 activation layout are. Broadcast it back via expandDims rather than a
            // literal-shape reshape.
            SDVariable uB = f1.get(2);
            int channelAxis = config.isNHWC() ? 3 : 1;
            SDVariable broadcastable = uB;
            for (int i = 0; i < channelAxis; i++) {
                broadcastable = sameDiff.expandDims(broadcastable, 0);
            }
            for (int i = channelAxis + 1; i < 4; i++) {
                broadcastable = sameDiff.expandDims(broadcastable, i);
            }
            dEps = dEps.add(broadcastable);
        }
        return Arrays.asList(dX, dW, dB, dEps);
    }

    @Override
    public int getNumOutputs() {
        if(args().length == 4) {
            return 3;   //Includes bias
        } else {
            return 2;   //No bias - only input + weight grads
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;  //Original inputs + gradient at
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // One gradient per input except the upstream gradient (the last input), all in gradO's type when it is
        // floating, as before, and in the joined floating type of every operand for an integer or bool gradO
        // (native's shape function, widened_gradient_operands.h).
        return new ArrayList<>(Collections.nCopies(n - 1,
                JoinedFloatingOutputType.gradientOf(inputDataTypes.get(n - 1), inputDataTypes)));
    }
}
