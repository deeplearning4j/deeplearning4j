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
import java.util.*;


@Slf4j
@Getter
@NoArgsConstructor
public class Conv1D extends DynamicCustomOp {

    protected Conv1DConfig config;
    private static final String INVALID_CONFIGURATION = "Invalid Conv1D configuration : s = %s p = %s ";

    public Conv1D(@NonNull SameDiff sameDiff, @NonNull SDVariable input, @NonNull SDVariable weights, SDVariable bias, @NonNull Conv1DConfig conv1DConfig) {
        this(sameDiff, wrapFilterNull(input, weights, bias), conv1DConfig);
    }

    @Builder(builderMethodName = "sameDiffBuilder")
    public Conv1D(SameDiff sameDiff,
                  SDVariable[] inputFunctions,
                  Conv1DConfig config) {
        super(sameDiff, inputFunctions);
        initConfig(config);
    }

    public Conv1D(INDArray[] inputs, INDArray[] outputs, Conv1DConfig config){
        super(inputs, outputs);

        initConfig(config);
    }

    public Conv1D(@NonNull INDArray input, @NonNull INDArray weights, INDArray bias, INDArray output, @NonNull Conv1DConfig config){
        this(wrapFilterNull(input, weights, bias), wrapOrNull(output), config);
    }

    public Conv1D(INDArray input, INDArray weights, INDArray bias, Conv1DConfig config) {
        this(input, weights, bias, null, config);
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
                    ArrayUtil.fromBoolean(!config.isNCW()),
                    config.getWeightsFormat().ordinal());
        } else {
            addIArgument(config.getK(),
                    config.getS(),
                    config.getP(),
                    config.getD(),
                    config.getPaddingMode().ordinal(),
                    ArrayUtil.fromBoolean(!config.isNCW()));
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
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if (config == null) {
            Conv1DConfig.Conv1DConfigBuilder builder = Conv1DConfig.builder();
            Long k = getLongValueFromProperty("k", properties);
            if (k != null)
                builder.k(k);
            Long s = getLongValueFromProperty("s", properties);
            if (s != null)
                builder.s(s);
            Long p = getLongValueFromProperty("p", properties);
            if (p != null)
                builder.p(p);
            Long d = getLongValueFromProperty("d", properties);
            if (d != null)
                builder.d(d);
            String paddingMode = getStringFromProperty("paddingMode", properties);
            if (paddingMode != null)
                builder.paddingMode(PaddingMode.valueOf(paddingMode));
            if (properties.containsKey("dataFormat"))
                builder.dataFormat(properties.get("dataFormat").toString());
            if (properties.containsKey("weightsFormat")) {
                Object wf = properties.get("weightsFormat");
                if (wf instanceof WeightsFormat) {
                    builder.weightsFormat((WeightsFormat) wf);
                } else if (wf != null) {
                    builder.weightsFormat(WeightsFormat.valueOf(wf.toString()));
                }
            }
            this.config = builder.build();
        }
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
        return "conv1d";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        int n = args().length;
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == n, "Expected %s input data types for %s, got %s", n, getClass(), inputDataTypes);
        // The product of the data and the weights: their joined type, as the native shape function allocates
        // (helpers::matmulOutputType). Integer data convolved with floating weights is floating, and a wider bias is
        // computed at its own precision and rounded into it (helpers::convolutionOutputType).
        return Collections.singletonList(QuantizedConvolutionTypes.unquantizedOutputType(inputDataTypes));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads){
        List<SDVariable> args = new ArrayList<>();
        Collections.addAll(args, args());
        args.add(grads.get(0));

        Conv1DDerivative gradFn = new Conv1DDerivative(sameDiff, args.toArray(new SDVariable[0]), config);
        return Arrays.asList(gradFn.outputVariables());
    }
}
