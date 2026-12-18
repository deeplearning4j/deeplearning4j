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

import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv1DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.common.util.ArrayUtil;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;


@Slf4j
@Getter
@NoArgsConstructor
public class Conv1DDerivative extends DynamicCustomOp {

    protected Conv1DConfig config;
    private static final String INVALID_CONFIGURATION = "Invalid Conv1D configuration : s = %s p = %s ";

    public Conv1DDerivative(@NonNull SameDiff sameDiff,
                            @NonNull SDVariable[] inputs,
                            @NonNull Conv1DConfig config) {
        super(sameDiff, inputs);
        initConfig(config);
    }

    public Conv1DDerivative(@NonNull SameDiff sd, @NonNull SDVariable input, @NonNull SDVariable weights, SDVariable bias, SDVariable gradOut, @NonNull Conv1DConfig config){
        this(sd, wrapFilterNull(input, weights, bias, gradOut), config);
    }

    public Conv1DDerivative(INDArray[] inputs, INDArray[] outputs, Conv1DConfig config) {
        super(inputs, outputs);

        initConfig(config);
    }

    public Conv1DDerivative(@NonNull INDArray input, @NonNull INDArray weights, INDArray bias, @NonNull INDArray gradOut, INDArray output, @NonNull Conv1DConfig config){
        this(wrapFilterNull(input, weights, bias, gradOut), wrapOrNull(output), config);
    }

    private void initConfig(Conv1DConfig config){
        this.config = config;
        Preconditions.checkState(config.getS() >= 1 && config.getP() >= 0, INVALID_CONFIGURATION, config.getS(), config.getP());
        addArgs();
    }

    protected void addArgs() {
        if (config == null)
            config = Conv1DConfig.builder().build();

        if (config.getWeightsFormat() != null && config.getWeightsFormat() != WeightsFormat.YXIO) {
            addIArgument(config.getK(),
                    config.getS(),
                    config.getP(),
                    config.getD(),
                    config.getPaddingMode().ordinal(),
                    ArrayUtil.fromBoolean(config.isNWC()),
                    config.getWeightsFormat().ordinal());
        } else {
            addIArgument(config.getK(),
                    config.getS(),
                    config.getP(),
                    config.getD(),
                    config.getPaddingMode().ordinal(),
                    ArrayUtil.fromBoolean(config.isNWC()));
        }
    }

    @Override
    public long[] iArgs() {
        if (iArguments.size() == 0)
            addArgs();

        return super.iArgs();
    }

    @Override
    public Object getValue(Field property) {
        if (config == null && !iArguments.isEmpty()) {
            WeightsFormat wf = iArguments.size() > 6
                    ? WeightsFormat.values()[iArguments.get(6).intValue()]
                    : WeightsFormat.YXIO;
            config = Conv1DConfig.builder()
                    .k(iArguments.get(0))
                    .s(iArguments.get(1))
                    .p(iArguments.get(2))
                    .d(iArguments.get(3))
                    .paddingMode(PaddingMode.values()[iArguments.get(4).intValue()])
                    .dataFormat(iArguments.get(5) == 0 ? Conv1DConfig.NCW : Conv1DConfig.NWC)
                    .weightsFormat(wf)
                    .build();
        }

        return config.getValue(property);
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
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
        return "conv1d_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // conv1d_bp reshapes to 4D and delegates straight to conv2d_bp (generic/nn/convo/conv1d.cpp:193-333,
        // "ret = conv2dBP.execute(...)"), so it is the same (input,weights)-bilinear contract as conv2d_bp:
        // gradI depends only on (weights, gradO), gradW only on (input, gradO), gradB is a plain reduceSum of
        // gradO, bias is dead. Same recursive substitution as Conv2DDerivative.
        boolean hasBias = args().length == 4;
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable eps = hasBias ? arg(3) : arg(2);
        SDVariable uX = f1.get(0);
        SDVariable uW = f1.get(1);

        SDVariable dX = new Conv1DDerivative(sameDiff, new SDVariable[]{x, uW, eps}, config).outputVariables()[0];
        SDVariable dW = new Conv1DDerivative(sameDiff, new SDVariable[]{uX, w, eps}, config).outputVariables()[1];
        SDVariable dEps = new Conv1D(sameDiff, uX, w, null, config).outputVariable()
                .add(new Conv1D(sameDiff, x, uW, null, config).outputVariable());

        if (!hasBias) {
            return Arrays.asList(dX, dW, dEps);
        }

        SDVariable b = arg(2);
        SDVariable dB = sameDiff.zerosLike(b);
        if (f1.size() > 2) {
            // uB is a freshly-built graph output here, not a placeholder/variable/constant, so its concrete
            // size is not resolved at doDiff-construction time - only its rank (always 1, [C]) and conv1d's
            // fixed rank-3 activation layout are. Broadcast via expandDims rather than a literal-shape reshape.
            SDVariable uB = f1.get(2);
            int channelAxis = config.isNWC() ? 2 : 1;
            SDVariable broadcastable = uB;
            for (int i = 0; i < channelAxis; i++) {
                broadcastable = sameDiff.expandDims(broadcastable, 0);
            }
            for (int i = channelAxis + 1; i < 3; i++) {
                broadcastable = sameDiff.expandDims(broadcastable, i);
            }
            dEps = dEps.add(broadcastable);
        }
        return Arrays.asList(dX, dW, dB, dEps);
    }

    @Override
    public int getNumOutputs() {
        if(args().length == 4){
            return 3;   //Includes bias
        } else {
            return 2;   //No bias - only input + weight grads
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // One gradient per input except the upstream gradient (the last input), each in the upstream gradient's
        // type: the native shape function types every output by gradO, whatever the data's or the weights' type.
        return new ArrayList<>(Collections.nCopies(n - 1, inputDataTypes.get(n - 1)));
    }
}
