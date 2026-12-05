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
import java.util.LinkedHashMap;
import java.util.Map;


@Slf4j
public class SConv2DDerivative extends SConv2D {

    @Builder(builderMethodName = "sDerviativeBuilder")
    public SConv2DDerivative(SameDiff sameDiff, SDVariable[] inputFunctions, Conv2DConfig conv2DConfig) {
        super(sameDiff, inputFunctions, conv2DConfig);
    }

    public SConv2DDerivative() {}

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> properties = new LinkedHashMap<>(super.propertiesForFunction());
        if (hasPointWeights != null) {
            properties.put("hasPointWeights", hasPointWeights);
        }
        return properties;
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        super.setPropertiesForFunction(properties);
        if (properties.containsKey("hasPointWeights")) {
            hasPointWeights = (Boolean) properties.get("hasPointWeights");
        }
    }

    @Override
    public String opName() {
        return "sconv2d_bp";
    }

    @Override
    public String[] tensorflowNames() {
        throw new NoOpNameFoundException("No op name found for backwards");
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No op name found for backwards.");
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No op name found for backwards");
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // sconv2d_bp (generic/nn/convo/sconv2d.cpp:272-408): with weightsPoint present, it chains two
        // existing bilinear stages (confirmed by the native code itself): resultFF = sconv2d(input,
        // weightsDepth) [depthwise forward, no bias], then conv2dBP(resultFF, weightsPoint, bias, gradO,
        // ...) [pointwise bp, 1x1 kernel] producing (gradIDepth, gradWP, gradB), then
        // depthwiseConv2dBP(input, weightsDepth, gradIDepth) producing (gradI, gradWD). So the forward
        // z = sconv2d(x,wD,wP) = conv2d_1x1(depthwiseConv2d(x,wD), wP) is TRILINEAR (linear in each of
        // x, wD, wP separately) - a direct generalization of the bilinear trick: for a trilinear
        // Phi(a,b,c) with standard backprop adjoints grad_a/grad_b/grad_c (each depending on the other
        // two args + eps, never on its own "a"/"b"/"c"), the second-order gradient substitutes the
        // upstream for exactly one of the other two arguments at a time:
        //   d/da = grad_a(u_b,c,eps) + grad_a(b,u_c,eps);  d/db = grad_b(u_a,c,eps) + grad_b(a,u_c,eps)
        //   d/dc = grad_c(u_a,b,eps) + grad_c(a,u_b,eps);  d/deps = Phi(u_a,b,c)+Phi(a,u_b,c)+Phi(a,b,u_c)
        // With weightsPoint absent, z=depthwiseConv2d(x,wD) [+bias] is the plain bilinear case, identical
        // in form to DepthwiseConv2DBp (native confirms: it calls depthwiseConv2dBP directly with the
        // original bias/gradB, no pointwise stage at all).
        SDVariable x = arg(0);
        SDVariable eps = arg(1);
        SDVariable wD = arg(2);
        int n = args().length;
        boolean hasWP;
        boolean hasBias;
        SDVariable wP = null;
        SDVariable bias = null;
        if (n == 3) {
            hasWP = false;
            hasBias = false;
        } else if (n == 4) {
            // wP and bias are the only two possible roles for a 4th arg. Which one it is was
            // decided at construction time by which named parameter the caller passed (recorded
            // in hasPointWeights by SConv2D's named constructors and propagated here by
            // SConv2D.doDiff() when it builds this instance) - a graph-structure fact, not a
            // tensor property, so it needs no shape/rank read at all.
            SDVariable a3 = arg(3);
            Preconditions.checkState(hasPointWeights != null,
                    "SConv2DDerivative: this op instance was not built through a constructor that " +
                            "records whether the 4th input is weightsPoint or bias - construct the " +
                            "forward SConv2D via the named layerInput/depthWeights/pointWeights/bias " +
                            "constructor (directly or via SDCNN.separableConv2d), which records the " +
                            "role and propagates it through doDiff() automatically");
            hasWP = hasPointWeights;
            hasBias = !hasWP;
            if (hasWP) wP = a3; else bias = a3;
        } else {
            hasWP = true;
            hasBias = true;
            wP = arg(3);
            bias = arg(4);
        }

        SDVariable uI = f1.get(0);
        SDVariable uWD = f1.get(1);
        SDVariable uWP = hasWP ? f1.get(2) : null;
        SDVariable uBias = hasBias ? f1.get(hasWP ? 3 : 2) : null;

        // Inputs are [x, eps, wD, (wP), (bias)] (eps is second, not last) - doDiff must return gradients in
        // that same order.
        SDVariable dx;
        SDVariable dWD;
        SDVariable dWP = null;
        SDVariable deps;
        if (!hasWP) {
            dx = sConv2DDerivativeOf(x, eps, uWD, null)[0];
            dWD = sConv2DDerivativeOf(uI, eps, wD, null)[1];
            deps = new SConv2D(sameDiff, uI, wD, null, null, config).outputVariable()
                    .add(new SConv2D(sameDiff, x, uWD, null, null, config).outputVariable());
        } else {
            SDVariable[] callA = sConv2DDerivativeOf(uI, eps, wD, wP);
            SDVariable[] callC = sConv2DDerivativeOf(x, eps, uWD, wP);
            SDVariable[] callD = sConv2DDerivativeOf(x, eps, wD, uWP);
            dx = callC[0].add(callD[0]);
            dWD = callA[1].add(callD[1]);
            dWP = callA[2].add(callC[2]);
            deps = new SConv2D(sameDiff, uI, wD, wP, null, config).outputVariable()
                    .add(new SConv2D(sameDiff, x, uWD, wP, null, config).outputVariable())
                    .add(new SConv2D(sameDiff, x, wD, uWP, null, config).outputVariable());
        }

        if (!hasBias) {
            return hasWP ? Arrays.asList(dx, deps, dWD, dWP) : Arrays.asList(dx, deps, dWD);
        }
        // gradB is a plain reduceSum of eps (the pointwise-stage conv2dBP's gradB when wP is present, or
        // depthwiseConv2dBP's own gradB when it is not); bias is never read, so dBias is zero and the only
        // second-order contribution is the adjoint of that reduceSum (broadcast) feeding into deps.
        SDVariable dBias = sameDiff.zerosLike(bias);
        // uBias is a freshly-built graph output here, not a placeholder/variable/constant, so its concrete
        // size is not resolved at doDiff-construction time - only its rank (always 1, [C]) and sconv2d's
        // fixed rank-4 activation layout are. Broadcast via expandDims rather than a literal-shape reshape.
        int channelAxis = config.isNHWC() ? 3 : 1;
        SDVariable broadcastable = uBias;
        for (int i = 0; i < channelAxis; i++) {
            broadcastable = sameDiff.expandDims(broadcastable, 0);
        }
        for (int i = channelAxis + 1; i < 4; i++) {
            broadcastable = sameDiff.expandDims(broadcastable, i);
        }
        deps = deps.add(broadcastable);
        return hasWP ? Arrays.asList(dx, deps, dWD, dWP, dBias) : Arrays.asList(dx, deps, dWD, dBias);
    }

    private SDVariable[] sConv2DDerivativeOf(SDVariable input, SDVariable eps, SDVariable wD, SDVariable wP) {
        SDVariable[] inputs = wP == null ? new SDVariable[]{input, eps, wD} : new SDVariable[]{input, eps, wD, wP};
        return SConv2DDerivative.sDerviativeBuilder().sameDiff(sameDiff).conv2DConfig(config)
                .inputFunctions(inputs).build().outputVariables();
    }

    @Override
    public int getNumOutputs(){
        //Inputs: in, gradAtOutput, weightsDepth, optional weightsPoint, optional weightsBias       3 req, 2 optional
        //Outputs: gradAtInput, gradWD, optional gradWP, optional gradB                             2 req, 2 optional
        SDVariable[] args = args();
        return args.length - 1;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;  //Original inputs + gradient at
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // One gradient per input except the upstream gradient, which is input 1 here ([in, gradAtOutput,
        // weightsDepth, ...]), all in gradO's type when it is floating, as before, and in the joined floating type of
        // every operand for an integer or bool gradO (native's shape function, widened_gradient_operands.h).
        return new ArrayList<>(Collections.nCopies(n - 1,
                JoinedFloatingOutputType.gradientOf(inputDataTypes.get(1), inputDataTypes)));
    }

}
