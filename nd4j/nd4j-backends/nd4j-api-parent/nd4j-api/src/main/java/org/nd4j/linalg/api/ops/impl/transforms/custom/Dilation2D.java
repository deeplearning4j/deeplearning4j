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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.imports.converters.DifferentialFunctionClassHolder;
import org.nd4j.imports.descriptors.properties.AttributeAdapter;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.imports.descriptors.properties.adapters.*;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.*;

public class Dilation2D extends DynamicCustomOp {
    protected boolean isSameMode;

    // rates
    protected int r0, r1, r2, r3;

    // strides
    protected int s0, s1, s2, s3;


    public Dilation2D() {
    }

    public Dilation2D(SameDiff sameDiff, SDVariable df, SDVariable weights, int[] strides, int[] rates, boolean isSameMode) {
        this(sameDiff, new SDVariable[]{df, weights}, strides, rates, isSameMode, false);
    }

    /**
     * The (height, width) of the strides or rates, as the SameDiff and INDArray APIs take them, become the four values
     * of the NHWC layout, [1, height, width, 1], the native op and TensorFlow's attributes use; four values are kept.
     */
    private static int[] nhwc(String name, int[] values) {
        Preconditions.checkArgument(values != null && (values.length == 2 || values.length == 4),
                "Dilation %s must have 2 values (height, width) or 4 (batch, height, width, channels), got %s", name,
                values == null ? "null" : Arrays.toString(values));
        return values.length == 2 ? new int[]{1, values[0], values[1], 1} : values;
    }

    public Dilation2D(SameDiff sameDiff, SDVariable[] inputAndWeights, int[] strides,
                      int[] rates, boolean isSameMode, boolean inPlace ) {
        super(null, sameDiff, inputAndWeights, inPlace);
        rates = nhwc("rates", rates);
        strides = nhwc("strides", strides);

        r0 = rates[0];
        r1 = rates[1];
        r2 = rates[2];
        r3 = rates[3];
        s0 = strides[0];
        s1 = strides[1];
        s2 = strides[2];
        s3 = strides[3];
        this.isSameMode = isSameMode;

        addArgs();

    }

    public Dilation2D(INDArray[] inputArrays, INDArray[] outputs) {
        super(null, inputArrays, outputs);

    }

    public Dilation2D(INDArray df, INDArray weights, int[] strides, int[] rates,  boolean isSameMode) {
        addInputArgument(df, weights);

        rates = nhwc("rates", rates);
        strides = nhwc("strides", strides);

        r0 = rates[0];
        r1 = rates[1];
        r2 = rates[2];
        r3 = rates[3];
        s0 = strides[0];
        s1 = strides[1];
        s2 = strides[2];
        s3 = strides[3];
        this.isSameMode = isSameMode;

        addArgs();
    }

    protected void addArgs() {
        addIArgument(isSameMode ? 1 : 0,
                r0, r1, r2, r3,
                s0, s1, s2, s3);
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
        Map<String,Map<String,PropertyMapping>> ret = new HashMap<>();
        Map<String,PropertyMapping> map = new HashMap<>();

        val sameMode = PropertyMapping.builder()
                .tfAttrName("padding")
                .propertyNames(new String[]{"isSameMode"})
                .build();

        val ratesMapping = PropertyMapping.builder()
                .tfAttrName("rates")
                .propertyNames(new String[]{"r0", "r1", "r2", "r3"})
                .build();

        val stridesMapping = PropertyMapping.builder()
                .tfAttrName("strides")
                .propertyNames(new String[]{"s0", "s1", "s2", "s3"})
                .build();

        map.put("isSameMode", sameMode);

        map.put("r0", ratesMapping);
        map.put("r1", ratesMapping);
        map.put("r2", ratesMapping);
        map.put("r3", ratesMapping);

        map.put("s0", stridesMapping);
        map.put("s1", stridesMapping);
        map.put("s2", stridesMapping);
        map.put("s3", stridesMapping);

        try {
            ret.put(onnxName(), map);
        }catch(NoOpNameFoundException e) {
            //ignore, we dont care about onnx for this set of ops
        }


        try {
            ret.put(tensorflowName(),map);
        }catch(NoOpNameFoundException e) {
            throw new RuntimeException(e);
        }

        return ret;
    }

    @Override
    public Map<String, Map<String, AttributeAdapter>> attributeAdaptersForFunction() {
        throw new RuntimeException();

    }


    @Override
    public String opName() {
        return "dilation2d";
    }

    @Override
    public String onnxName() {
        return "Dilation_2D";
    }

    @Override
    public String tensorflowName() {
        return "Dilation2D";
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){  //Input and weights, optional rates/strides
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 2 && inputDataTypes.size() <= 4,
                "Expected 2 to 4 input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }

    /**
     * helpers/cpu/dilation2d.cpp: out[b,i,j,c] = max over in-image taps (kh,kw) of
     * x[b, i*sH - pH + kh*dH, j*sW - pW + kw*dW, c] + w[kh,kw,c], with TF's padding
     * (helpers/dilation2d.h outputSize: SAME pads floor(max(0, (o-1)*s + kEff - i)/2) before, VALID none).
     * The output is a max, so g flows to the candidates equal to it (split evenly over ties, a valid
     * subgradient): each such candidate's x element and its w tap receive the share. Every candidate is
     * gathered at runtime shapes (sizeAt), so kernel, image and output sizes are never baked; the
     * rate/stride inputs of the four-input form have no gradient.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> gradients) {
        SDVariable x = arg(0);
        SDVariable w = arg(1);
        SDVariable g = gradients.get(0);
        DataType dt = x.dataType();
        long[] i = iArgs();
        boolean same = i[0] == 1;
        // NHWC four-vectors: element 1 is height, element 2 width (dilation_hw).
        SDVariable rates = args().length > 2 ? arg(2).castTo(DataType.DOUBLE)
                : sameDiff.constant(Nd4j.createFromArray((double) i[1], i[2], i[3], i[4]));
        SDVariable strides = args().length > 2 ? arg(3).castTo(DataType.DOUBLE)
                : sameDiff.constant(Nd4j.createFromArray((double) i[5], i[6], i[7], i[8]));
        // [1]-shaped; they broadcast against the [n, 1] / [1, k] position grids below.
        SDVariable dH = sameDiff.slice(rates, new int[]{1}, 1);
        SDVariable dW = sameDiff.slice(rates, new int[]{2}, 1);
        SDVariable sH = sameDiff.slice(strides, new int[]{1}, 1);
        SDVariable sW = sameDiff.slice(strides, new int[]{2}, 1);

        SDVariable rowIdx = tapPositions(sizeAt(x, 1), sizeAt(w, 0), sizeAt(g, 1), sH, dH, same); // [oH, kH]
        SDVariable colIdx = tapPositions(sizeAt(x, 2), sizeAt(w, 1), sizeAt(g, 2), sW, dW, same); // [oW, kW]
        SDVariable rowValid = rowIdx.gte(0.0).castTo(DataType.DOUBLE).mul(rowIdx.lt(sizeAt(x, 1)).castTo(DataType.DOUBLE));
        SDVariable colValid = colIdx.gte(0.0).castTo(DataType.DOUBLE).mul(colIdx.lt(sizeAt(x, 2)).castTo(DataType.DOUBLE));

        // [1, oH, 1, kH, 1] and [1, 1, oW, 1, kW]; an off-image tap reads row/col 0 and is masked out.
        SDVariable row5 = sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(rowIdx.mul(rowValid), 0), 2), 4);
        SDVariable col5 = sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(colIdx.mul(colValid), 0), 1), 3);
        SDVariable valid5 = sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(rowValid, 0), 2), 4)
                .mul(sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(colValid, 0), 1), 3));
        SDVariable batch5 = sameDiff.range(sameDiff.constant(0.0), sizeAt(x, 0), sameDiff.constant(1.0), DataType.DOUBLE)
                .reshape(-1, 1, 1, 1, 1);
        SDVariable canvas = batch5.mul(0.0).add(row5.mul(0.0)).add(col5.mul(0.0)); // [b, oH, oW, kH, kW]
        SDVariable indices = sameDiff.stack(5, batch5.add(canvas), row5.add(canvas), col5.add(canvas))
                .castTo(DataType.INT32);

        SDVariable w6 = sameDiff.expandDims(sameDiff.expandDims(sameDiff.expandDims(w, 0), 0), 0);
        SDVariable candidates = sameDiff.gatherNd(x, indices).add(w6); // [b, oH, oW, kH, kW, c]
        SDVariable out6 = sameDiff.expandDims(sameDiff.expandDims(outputVariable(), 3), 3);
        SDVariable hit = candidates.eq(out6).castTo(dt).mul(sameDiff.expandDims(valid5, 5).castTo(dt));
        SDVariable g6 = sameDiff.expandDims(sameDiff.expandDims(g, 3), 3);
        SDVariable share = hit.mul(g6).div(sameDiff.sum(hit, true, 3L, 4L));

        List<SDVariable> grads = new ArrayList<>();
        grads.add(sameDiff.scatterNdAdd(sameDiff.zerosLike(x), indices, share));
        grads.add(sameDiff.sum(share, false, 0L, 1L, 2L));
        for (int a = 2; a < args().length; a++) grads.add(sameDiff.zerosLike(arg(a)));
        return grads;
    }

    private SDVariable sizeAt(SDVariable v, int dim) {
        return sameDiff.sizeAt(v, dim).castTo(DataType.DOUBLE);
    }

    /** [outSize, k]: the input coordinate o*s - pad + t*d of every output position o and tap t. */
    private SDVariable tapPositions(SDVariable in, SDVariable k, SDVariable out, SDVariable s, SDVariable d,
                                    boolean same) {
        SDVariable one = sameDiff.constant(1.0);
        SDVariable pad = sameDiff.constant(0.0);
        if (same) {
            SDVariable needed = out.sub(1.0).mul(s).add(k.sub(1.0).mul(d)).add(1.0).sub(in);
            pad = sameDiff.math().floor(needed.mul(needed.gte(0.0).castTo(DataType.DOUBLE)).div(2.0));
        }
        SDVariable o = sameDiff.range(sameDiff.constant(0.0), out, one, DataType.DOUBLE).reshape(-1, 1);
        SDVariable t = sameDiff.range(sameDiff.constant(0.0), k, one, DataType.DOUBLE).reshape(1, -1);
        return o.mul(s).sub(pad).add(t.mul(d));
    }
}
