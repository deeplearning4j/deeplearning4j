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
import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.LocalResponseNormalizationConfig;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.*;


@Slf4j
@Getter
@NoArgsConstructor
public class LocalResponseNormalization extends DynamicCustomOp {

    protected LocalResponseNormalizationConfig config;


    @Builder(builderMethodName = "sameDiffBuilder")
    public LocalResponseNormalization(SameDiff sameDiff, SDVariable[] inputFunctions, boolean inPlace,
                                      LocalResponseNormalizationConfig config) {
        super(null,sameDiff, inputFunctions, inPlace);

        this.config = config;
        addArgs();
    }

    public LocalResponseNormalization(SameDiff sameDiff, SDVariable input, LocalResponseNormalizationConfig config) {
        this(sameDiff, new SDVariable[]{input}, false, config);
    }

    public LocalResponseNormalization(@NonNull INDArray input, INDArray output, @NonNull LocalResponseNormalizationConfig config){
        super(new INDArray[]{input}, wrapOrNull(output));

        this.config = config;
        addArgs();
    }

    public LocalResponseNormalization(@NonNull INDArray input, @NonNull LocalResponseNormalizationConfig config){
        super(new INDArray[]{input}, null);

        this.config = config;
        addArgs();
    }


    @Override
    public Map<String, Object> propertiesForFunction() {
        if(config != null)
            return config.toProperties();
        return Collections.emptyMap();
    }

    private void addArgs() {
        addTArgument(config.getBias());
        addTArgument(config.getAlpha());
        addTArgument(config.getBeta());
        // INT arg 0: half window before the centre; optional INT arg 1: half window after it (native default:
        // INT arg 0). Only an asymmetric window needs the second arg, so symmetric configs keep the historical
        // single-arg form that every platform helper admits.
        addIArgument(config.getDepth());
        if (!config.symmetricWindow()) {
            addIArgument(config.effectiveDepthAfter());
        }
    }

    /**
     * Rebuild {@link #config} from the op's arguments when the op was created without one (deserialization,
     * argument-only construction), so {@link #doDiff(List)} passes the same window to lrn_bp.
     */
    @Override
    public void configureFromArguments() {
        if (config != null || tArguments.size() < 3 || iArguments.isEmpty()) {
            return;
        }
        int depth = iArguments.get(0).intValue();
        Integer depthAfter = iArguments.size() > 1 ? Integer.valueOf(iArguments.get(1).intValue()) : null;
        config = LocalResponseNormalizationConfig.builder()
                .bias(tArguments.get(0))
                .alpha(tArguments.get(1))
                .beta(tArguments.get(2))
                .depth(depth)
                .depthAfter(depthAfter)
                .build();
    }

    @Override
    public boolean isConfigProperties() {
        return true;
    }

    @Override
    public String configFieldName(){
        return "config";
    }

    @Override
    public String opName() {
        return "lrn";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {

        val aAlpha = nodeDef.getAttrOrThrow("alpha");
        val aBeta = nodeDef.getAttrOrThrow("beta");
        val aBias = nodeDef.getAttrOrThrow("bias");
        val aDepth = nodeDef.getAttrOrThrow("depth_radius");

        double alpha = aAlpha.getF();
        double beta = aBeta.getF();
        double bias = aBias.getF();
        int depth = (int)aDepth.getI();

        LocalResponseNormalizationConfig localResponseNormalizationConfig = LocalResponseNormalizationConfig.builder()
                .alpha(alpha)
                .beta(beta)
                .bias(bias)
                .depth((int) depth)
                .build();
        this.config = localResponseNormalizationConfig;
        addArgs();
    }

    // No initFromOnnx override: ONNX LRN is not attribute-for-attribute this op. ONNX normalises over axis 1 (NCHW)
    // with window [c - floor((size-1)/2), c + ceil((size-1)/2)] and alpha / size, while lrn normalises over the last
    // axis with half windows and alpha as given. The ONNX importer's LRN PreImportHook
    // (samediff-import-onnx definitions/implementations/LRN.kt) does the permute + window + alpha conversion. The
    // DifferentialFunction(SameDiff, Onnx.NodeProto, ...) constructor, the only caller of initFromOnnx, is not
    // reachable for this class (it declares no such constructor), so DynamicCustomOp's no-op applies.

    /**
     * TensorFlow LRN maps attribute-for-attribute: depth_radius is the symmetric half window over the last (NHWC
     * channel) axis and alpha is not divided by the window size. ONNX LRN has no direct property mapping (see above).
     */
    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        Map<String, Map<String, PropertyMapping>> ret = new HashMap<>();
        val depthMapping = PropertyMapping.builder()
                .tfAttrName("depth_radius")
                .propertyNames(new String[]{"depth"})
                .build();

        val alphaMapping = PropertyMapping.builder()
                .tfAttrName("alpha")
                .propertyNames(new String[]{"alpha"})
                .build();

        val betaMapping = PropertyMapping.builder()
                .tfAttrName("beta")
                .propertyNames(new String[]{"beta"})
                .build();

        val biasMapping = PropertyMapping.builder()
                .tfAttrName("bias")
                .propertyNames(new String[]{"bias"})
                .build();

        Map<String,PropertyMapping> map = new HashMap<>();
        map.put("depth",depthMapping);
        map.put("alpha",alphaMapping);
        map.put("beta",betaMapping);
        map.put("bias",biasMapping);

        ret.put(tensorflowName(),map);
        return ret;
    }



    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        configureFromArguments();
        SDVariable[] gradFnInputs = new SDVariable[]{arg(), f1.get(0)};
        LocalResponseNormalizationDerivative lrnGrad = LocalResponseNormalizationDerivative.derivativeBuilder()
                .inPlace(inPlace)
                .sameDiff(sameDiff)
                .inputFunctions(gradFnInputs)
                .config(config)
                .build();
        return Collections.singletonList(lrnGrad.outputVariable());
    }

    @Override
    public String onnxName() {
        return "LRN";
    }

    @Override
    public String tensorflowName() {
        return "LRN";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes.get(0).isFPType(), "Input 0 should be a floating point type for %s, got %s", getClass(), inputDataTypes.get(0));
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
