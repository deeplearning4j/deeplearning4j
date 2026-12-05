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
import lombok.NonNull;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.common.util.ArrayUtil;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.*;

@Slf4j
@Getter
public class MaxPoolWithArgmax extends DynamicCustomOp {

    protected Pooling2DConfig config;
    protected DataType outputType;
    protected boolean includeBatchInIndex;

    public MaxPoolWithArgmax() {
    }

    @Builder(builderMethodName = "sameDiffBuilder")
    @SuppressWarnings("Used in lombok")
    public MaxPoolWithArgmax(SameDiff sameDiff, SDVariable input, Pooling2DConfig config) {
        super(null, sameDiff, new SDVariable[]{input}, false);

        config.setType(Pooling2D.Pooling2DType.MAX);
        this.config = config;
        addArgs();
    }

    public MaxPoolWithArgmax(SameDiff sameDiff, SDVariable input, Pooling2DConfig config, boolean includeBatchInIndex) {
        super(null, sameDiff, new SDVariable[]{input}, false);

        config.setType(Pooling2D.Pooling2DType.MAX);
        this.config = config;
        this.includeBatchInIndex = includeBatchInIndex;
        addArgs();
    }

    public MaxPoolWithArgmax(SameDiff sameDiff, SDVariable input, boolean includeBatchInIndex, Pooling2DConfig config) {
        this(sameDiff, input, config, includeBatchInIndex);
    }

    public MaxPoolWithArgmax(@NonNull INDArray input, boolean includeBatchInIndex, @NonNull Pooling2DConfig config) {
        this(input, null, null, config, includeBatchInIndex);
    }

    public MaxPoolWithArgmax(@NonNull INDArray input, @NonNull Pooling2DConfig config){
        this(input, null, null, config);
    }

    public MaxPoolWithArgmax(@NonNull INDArray input, INDArray output,INDArray outArgMax, @NonNull Pooling2DConfig config){
        super(null, new INDArray[]{input}, wrapFilterNull(output, outArgMax));
        config.setType(Pooling2D.Pooling2DType.MAX);

        this.config = config;
        addArgs();
    }

    public MaxPoolWithArgmax(@NonNull INDArray input, INDArray output, INDArray outArgMax, @NonNull Pooling2DConfig config,
                             boolean includeBatchInIndex){
        super(null, new INDArray[]{input}, wrapFilterNull(output, outArgMax));
        config.setType(Pooling2D.Pooling2DType.MAX);

        this.config = config;
        this.includeBatchInIndex = includeBatchInIndex;
        addArgs();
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
    public Map<String, Object> propertiesForFunction() {
        if(config == null && !iArguments.isEmpty()) {
            //Perhaps loaded from FlatBuffers - hence we have IArgs but not Config object
            config = Pooling2DConfig.builder()
                    .kH(iArguments.get(0))
                    .kW(iArguments.get(1))
                    .sH(iArguments.get(2))
                    .sW(iArguments.get(3))
                    .pH(iArguments.get(4))
                    .pW(iArguments.get(5))
                    .dH(iArguments.get(6))
                    .dW(iArguments.get(7))
                    .paddingMode(PaddingMode.fromNumber(iArguments.get(8).intValue()))
                    .extra(iArguments.get(9))
                    .isNHWC(iArguments.get(10) == 1)
                    .type(Pooling2D.Pooling2DType.MAX)
                    .build();
            this.includeBatchInIndex = !bArguments.isEmpty() && bArguments.get(0);
        }
        return config.toProperties();
    }

    private void addArgs() {
        addIArgument(config.getKH(),
                config.getKW(),
                config.getSH(),
                config.getSW(),
                config.getPH(),
                config.getPW(),
                config.getDH(),
                config.getDW(),
                config.getPaddingMode().index,
                (int) config.getExtra(),
                ArrayUtil.fromBoolean(config.isNHWC())
        );
        addBArgument(includeBatchInIndex);
        if (outputType != null) {
            addDArgument(outputType);
        }
    }


    public String getPoolingPrefix() {
        return "max";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // Standard maxpool backward: scatter-add the upstream values-gradient back into the input at the argmax
        // positions this op's own indices output recorded. The indices output gets no gradient.
        SDVariable gradValues = f1.get(0);
        SDVariable indices = outputVariables()[1];
        boolean isNCHW = !config.isNHWC();

        SDVariable refTemplate = isNCHW ? sameDiff.permute(arg(0), 0, 2, 3, 1) : arg(0);

        SDVariable globalIndices = indices.castTo(DataType.INT64);
        if (!includeBatchInIndex) {
            SDVariable batchLen = sameDiff.sizeAt(refTemplate, 0);
            SDVariable perImageSize = sameDiff.sizeAt(refTemplate, 1)
                    .mul(sameDiff.sizeAt(refTemplate, 2))
                    .mul(sameDiff.sizeAt(refTemplate, 3));
            SDVariable batchRange = sameDiff.range(sameDiff.constant(0L), batchLen, sameDiff.constant(1L), DataType.INT64);
            SDVariable batchOffset = batchRange.mul(perImageSize);
            SDVariable batchOffset4D = sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(batchOffset, 1), 1), 1);
            globalIndices = globalIndices.add(batchOffset4D);
        }

        SDVariable indicesFlat = sameDiff.reshape(globalIndices, -1);
        SDVariable gradFlat = sameDiff.reshape(gradValues, -1);
        SDVariable zerosFlat = sameDiff.reshape(sameDiff.zerosLike(refTemplate), -1);

        SDVariable scattered = sameDiff.scatterAdd(zerosFlat, indicesFlat, gradFlat);
        SDVariable gradReshaped = sameDiff.reshape(scattered, sameDiff.shape(refTemplate));

        SDVariable gradInput = isNCHW ? sameDiff.permute(gradReshaped, 0, 3, 1, 2) : gradReshaped;

        return Collections.singletonList(gradInput);
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        Map<String, Map<String, PropertyMapping>> ret = new HashMap<>();
        Map<String, PropertyMapping> map = new HashMap<>();
        val strideMapping = PropertyMapping.builder()
                .tfAttrName("strides")
                .onnxAttrName("strides")
                .propertyNames(new String[]{"sW", "sH"})
                .build();

        val paddingMapping = PropertyMapping.builder()
                .onnxAttrName("padding")
                .tfAttrName("padding")
                .propertyNames(new String[]{"pH", "pW"})
                .build();

        val kernelMapping = PropertyMapping.builder()
                .propertyNames(new String[]{"kH", "kW"})
                .tfInputPosition(1)
                .onnxAttrName("ksize")
                .build();

        val dilationMapping = PropertyMapping.builder()
                .onnxAttrName("dilations")
                .propertyNames(new String[]{"dW", "dH"})
                .tfAttrName("rates")
                .build();


        //data_format
        val dataFormatMapping = PropertyMapping.builder()
                .propertyNames(new String[]{"isNHWC"})
                .tfAttrName("data_format")
                .build();

        map.put("sW", strideMapping);
        map.put("sH", strideMapping);
        map.put("kH", kernelMapping);
        map.put("kW", kernelMapping);
        map.put("dW", dilationMapping);
        map.put("dH", dilationMapping);
        map.put("pH", paddingMapping);
        map.put("pW", paddingMapping);
        map.put("isNHWC", dataFormatMapping);

        ret.put(onnxName(), map);
        ret.put(tensorflowName(), map);
        return ret;
    }

    @Override
    public String opName() {
        return "max_pool_with_argmax";
    }

    @Override
    public String onnxName() {
        return "MaxPoolWithArgmax";
    }

    @Override
    public String tensorflowName() {
        return "MaxPoolWithArgmax";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() == 1, "Expected 1 input data type for %s, got %s", getClass(), inputDataTypes);
        List<DataType> result = new ArrayList<>();
        result.add(inputDataTypes.get(0));
        if(dArguments.isEmpty())
            result.add(outputType == null ? DataType.INT64 : outputType);
        else
            result.add(dArguments.get(0));
        return result;
    }
}
