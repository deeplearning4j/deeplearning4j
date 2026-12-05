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

import lombok.*;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.transforms.custom.JoinedFloatingOutputType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;

import java.lang.reflect.Field;
import java.util.*;


@Slf4j
@Getter
@NoArgsConstructor
public class DepthwiseConv2DBp extends DynamicCustomOp {

    protected Conv2DConfig config;


    public DepthwiseConv2DBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable weights, SDVariable bias, @NonNull SDVariable gradO, @NonNull Conv2DConfig config){
        super(sameDiff, wrapFilterNull(input, weights, bias, gradO));
        this.config = config;
        addArgs();

    }

    public DepthwiseConv2DBp(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable weights, @NonNull SDVariable gradO, @NonNull Conv2DConfig config){
        super(sameDiff, wrapFilterNull(input, weights, gradO));
        this.config = config;
        addArgs();

    }


    @Override
    public long[] iArgs() {
        if (iArguments.size() == 0)
            addArgs();

        return super.iArgs();
    }

    protected void addArgs() {
        addIArgument(config.getKH(),
                config.getKW(),
                config.getSH(),
                config.getSW(),
                config.getPH(),
                config.getPW(),
                config.getDH(),
                config.getDW(),
                config.getPaddingMode().index,
                config.getDataFormat().equalsIgnoreCase(Conv2DConfig.NCHW) ? 0 : 1,
                // iArg 10, wFormat -- the same weight layout the forward depthwise_conv2d was given
                config.getWeightsFormat().ordinal());

    }

    @Override
    public Object getValue(Field property) {
        if (config == null) {
            config = Conv2DConfig.builder().build();
        }

        try {
            val t = config.getValue(property);
            return t;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        if (config == null && !iArguments.isEmpty()) {
            config = Conv2DConfig.builder()
                    .kH(iArguments.get(0))
                    .kW(iArguments.get(1))
                    .sH(iArguments.get(2))
                    .sW(iArguments.get(3))
                    .pH(iArguments.get(4))
                    .pW(iArguments.get(5))
                    .dH(iArguments.get(6))
                    .dW(iArguments.get(7))
                    .paddingMode(PaddingMode.fromNumber(iArguments.get(8).intValue()))
                    .dataFormat(iArguments.get(9) == 1 ? Conv2DConfig.NHWC : Conv2DConfig.NCHW)
                    .weightsFormat(iArguments.size() < 11 ? WeightsFormat.YXIO
                            : WeightsFormat.values()[iArguments.get(10).intValue()])
                    .build();
        }
        return config.toProperties();
    }


    @Override
    public boolean isConfigProperties() {
        return true;
    }

    @Override
    public String configFieldName() {
        return "config";
    }

    @Override
    public String opName() {
        return "depthwise_conv2d_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // depthwise_conv2d_bp (convolutions_depthwiseConv2dBP.cpp:38-45 shape comment) has the identical
        // (input, weights)-bilinear contract as conv2d_bp: gradI depends only on (weights, gradO), gradW
        // only on (input, gradO), gradB is a plain reduceSum of gradO, bias is dead. Same recursive
        // substitution as Conv2DDerivative.
        boolean hasBias = args().length == 4;
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable eps = hasBias ? arg(3) : arg(2);
        SDVariable uX = f1.get(0);
        SDVariable uW = f1.get(1);

        SDVariable dX = new DepthwiseConv2DBp(sameDiff, x, uW, eps, config).outputVariables()[0];
        SDVariable dW = new DepthwiseConv2DBp(sameDiff, uX, w, eps, config).outputVariables()[1];
        SDVariable dEps = new DepthwiseConv2D(sameDiff, uX, w, null, config).outputVariable()
                .add(new DepthwiseConv2D(sameDiff, x, uW, null, config).outputVariable());

        if (!hasBias) {
            return Arrays.asList(dX, dW, dEps);
        }

        SDVariable b = arg(2);
        SDVariable dB = sameDiff.zerosLike(b);
        if (f1.size() > 2) {
            // uB is a freshly-built graph output here, not a placeholder/variable/constant, so its concrete
            // size is not resolved at doDiff-construction time - only its rank (always 1, [C]) and
            // depthwise_conv2d's fixed rank-4 activation layout are. Broadcast via expandDims rather than a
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
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // Inputs: [input(0), weights(1), bias(2 if present), gradO(n-1)]
        // Outputs: [gradI, gradW, (gradB)]
        // Every gradient is in gradO's type when it is floating, as before, and in the joined floating type of every
        // operand for an integer or bool gradO (native's shape function, widened_gradient_operands.h).
        return new ArrayList<>(Collections.nCopies(n - 1,
                JoinedFloatingOutputType.gradientOf(inputDataTypes.get(n - 1), inputDataTypes)));
    }

    @Override
    public int getNumOutputs(){
        return args().length == 4 ? 3 : 2;}
}
