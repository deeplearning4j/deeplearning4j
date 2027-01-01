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

package org.nd4j.linalg.api.ops;

import lombok.Getter;
import lombok.Setter;
import lombok.extern.slf4j.Slf4j;
import lombok.val;
import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.ops.impl.reduce3.BaseReduce3Op;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@Slf4j
public abstract class BaseReduceOp extends BaseOp implements ReduceOp {
    @Setter @Getter
    protected boolean keepDims = false;
    @Setter @Getter
    protected boolean isComplex = false;
    @Setter @Getter
    protected boolean isEmptyReduce = false;
    @Setter @Getter
    protected SDVariable dimensionVariable;
    private String dimensionVariableName;

    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        long[] dimensions, boolean keepDims) {
        super(sameDiff, null);
        if (i_v != null) {
            // Don't convert null/empty to {-1}. Empty dimensions means "reduce all".
            // -1 means "last dimension", not "reduce all".
            if(dimensions == null)
                dimensions = new long[0];

            this.dimensions = dimensions;
            SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
            this.keepDims = keepDims;
            this.xVertexId = i_v.name();
            sameDiff.addArgsFor(new String[]{xVertexId},this);
        } else {
            throw new IllegalArgumentException("Input not null variable.");
        }

        defineDimensions(dimensions);
    }

    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        SDVariable i_v2,
                        long[] dimensions, boolean keepDims) {
        super(sameDiff,null);
        if (i_v != null) {
            // Don't convert null/empty to {-1}. Empty dimensions means "reduce all".
            // -1 means "last dimension", not "reduce all".
            if(dimensions == null)
                dimensions = new long[0];

            this.dimensions = dimensions;

            this.xVertexId = i_v.name();
            this.yVertexId = i_v2.name();
            SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
            SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v2, this);
            this.keepDims = keepDims;
            sameDiff.addArgsFor(new String[]{xVertexId,yVertexId},this);

        } else {
            throw new IllegalArgumentException("Input not null variable.");
        }

        defineDimensions(dimensions);
    }


    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v) {
        this(sameDiff, i_v, false);
    }


    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        long[] dimensions) {
        this(sameDiff,i_v,dimensions,false);

    }

    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        SDVariable i_v2,
                        long[] dimensions) {
        this(sameDiff,i_v,i_v2,dimensions,false);
    }









    //Special constructors for allowing dimensions to be an SDVariable

    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        boolean keepDims) {
        super(sameDiff, null);
        if (i_v != null) {
            // Don't convert null/empty to {-1}. Empty dimensions means "reduce all".
            // -1 means "last dimension", not "reduce all".
            if(dimensions == null)
                dimensions = new long[0];

            SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
            this.keepDims = keepDims;
            this.xVertexId = i_v.name();
            sameDiff.addArgsFor(new String[]{xVertexId},this);
        } else {
            throw new IllegalArgumentException("Input not null variable.");
        }

        defineDimensions(dimensions);
    }

    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        SDVariable dimensions,
                        boolean keepDims) {
        super(sameDiff,null);

        this.dimensionVariable = dimensions;


        this.xVertexId = i_v.name();
        this.yVertexId = dimensions.name();
        SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, i_v, this);
        SameDiffUtils.validateDifferentialFunctionSameDiff(sameDiff, dimensions, this);
        this.keepDims = keepDims;
        sameDiff.addArgsFor(new String[]{xVertexId,yVertexId},this);

    }


    public BaseReduceOp(SameDiff sameDiff,
                        SDVariable i_v,
                        SDVariable i_v2) {
        this(sameDiff,i_v,i_v2,false);
    }






    public BaseReduceOp() {}


    public BaseReduceOp(INDArray x, INDArray y, INDArray z, boolean keepDims, long[] dimensions) {
        super(x, y, z);
        this.keepDims = keepDims;
        this.dimensions = dimensions;
        defineDimensions(dimensions);
    }

    public BaseReduceOp(INDArray x, long... dimensions) {
        this(x, null, dimensions);
    }

    public BaseReduceOp(INDArray x, boolean keepDims, long... dimensions) {
        this(x, null, dimensions);
        this.keepDims = keepDims;
    }

    public BaseReduceOp(INDArray x, INDArray y, long... dimensions) {
        this(x, y, null, dimensions);
    }

    public BaseReduceOp(INDArray x, INDArray y, INDArray z, long... dimensions) {
        this(x, y, z, false, dimensions);
    }

    public BaseReduceOp(SameDiff sameDiff) {
        this.sameDiff = sameDiff;
    }

    public BaseReduceOp(SameDiff sameDiff, SDVariable i_v, SDVariable i_v2, SDVariable dimensions) {
        this(sameDiff,i_v,dimensions,false);
    }

    /**
     * True when reduction axes are supplied as a runtime integer {@link SDVariable} (arg 1)
     * rather than static {@code long[] dimensions}.
     */
    protected boolean hasDynamicDimensions() {
        SDVariable[] args = args();
        return args.length == 2 && !(this instanceof BaseReduce3Op)
                && (dimensionVariable != null
                    || (args[1].dataType().isIntType() && (dimensions == null || dimensions.length == 0)));
    }

    /** The runtime axes tensor, valid only when {@link #hasDynamicDimensions()} is true. */
    protected SDVariable dynamicDimensionsArg() {
        return dimensionVariable != null ? dimensionVariable : arg(1);
    }

    /**
     * Wraps the input gradient for {@code doDiff}, appending a zero gradient for the non-differentiable
     * runtime axes tensor whenever {@link #hasDynamicDimensions()} is true.
     */
    protected List<SDVariable> wrapDiffResult(SDVariable gradX) {
        if (hasDynamicDimensions()) {
            return Arrays.asList(gradX, sameDiff.zerosLike(dynamicDimensionsArg()));
        }
        return Collections.singletonList(gradX);
    }

    @Override
    public INDArray noOp() {
        if (z != null && x != z)
            return z().assign(x.reshape(z.shape()));
        else {
            //Need to take into account shapes: for example, [1,3].sum(0) -> [3]
            //Or [1,1,1,1].sum(0,2,3) -> [1]
            if(keepDims){
                return x().dup(x().ordering());
            } else {
                long[] shape = x.shape();
                if(dimensions == null || Shape.isWholeArray(shape, dimensions)){
                    // Return scalar only if input has exactly 1 element
                    // This is a true no-op for whole-array reduction of a single element
                    if (x.length() == 1) {
                        return x.reshape().dup();
                    } else {
                        // If x has more than 1 element, this shouldn't be called as a noOp
                        // Log a warning and return a dup - caller should have done actual reduction
                        log.warn("noOp() called for whole-array reduction on array with {} elements. " +
                            "Input shape: {}, dimensions: {}. Returning dup instead.",
                            x.length(), java.util.Arrays.toString(shape),
                            (dimensions == null ? "null" : java.util.Arrays.toString(dimensions)));
                        return x.dup();
                    }
                } else {
                    //Strip out size 1 dimensions
                    long[] outShape = ArrayUtil.removeIndex(shape, dimensions);
                    return x.dup('c').reshape('c', outShape);
                }
            }
        }
    }

    @Override
    public boolean isKeepDims() {
        return keepDims;
    }

    @Override
    protected long[] outputShapeStateKey() {
        long[] base = super.outputShapeStateKey();
        long[] key = new long[(base == null ? 0 : base.length) + 1];
        if (base != null) {
            System.arraycopy(base, 0, key, 0, base.length);
        }
        key[key.length - 1] = keepDims ? 1L : 0L;
        return key;
    }


    public abstract List<DataBuffer> calculateOutputShape();


    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        if (!attributesForNode.containsKey("axis") && !hasReductionIndices(nodeDef)) {
            // No axis specified = reduce all dimensions. Use empty array, not {-1}.
            // -1 means "last dimension", not "reduce all".
            this.dimensions = new long[0];
        }   //Otherwise: dimensions are dynamically set during execution in InferenceSession

        if(attributesForNode.containsKey("keep_dims")) {
            val keepDims = attributesForNode.get("keep_dims").getB();
            this.keepDims = keepDims;
        }
        defineDimensions(this.dimensions);
    }

    protected boolean hasReductionIndices(NodeDef nodeDef) {
        for(int i = 0; i < nodeDef.getInputCount(); i++) {
            if(nodeDef.getInput(i).contains("reduction_indices")) {
                return true;
            }
        }

        return false;
    }


    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {

    }

    @Override
    public boolean isComplexAccumulation() {
        return isComplex;
    }

    @Override
    public void setDimensions(long... dimensions) {
        this.dimensions = dimensions;
        defineDimensions(dimensions);
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if(properties.containsKey("isEmptyReduce")) {
            Boolean isEmptyReduce = getBooleanFromProperty("isEmptyReduce",properties);
            this.isEmptyReduce = isEmptyReduce;
        }

        if(properties.containsKey("keepDims")) {
            Boolean keepDims = getBooleanFromProperty("keepDims",properties);
            this.keepDims = keepDims;

        }


        if(properties.containsKey("isComplex")) {
            Boolean isComplex = getBooleanFromProperty("isComplex",properties);
            this.isComplex = isComplex;
        }

        if(properties.containsKey("dimensionz")) {
            INDArray array = (INDArray) properties.get("dimensionz");
            // If loaded array has null data buffer, treat as "reduce all" (null)
            // NOTE: Do NOT use Nd4j.createFromArray(-1L) here. The -1 sentinel
            // conflicts with NumPy convention where -1 means "last axis".
            this.dimensionz = array == null || array.data() == null || array.isEmpty() ? null : array;
        }

        if(properties.containsKey("dimensionVariable") && properties.get("dimensionVariable") != null) {
            String varName = properties.get("dimensionVariable").toString();
            this.dimensionVariableName = varName;
        }
    }

    @Override
    public void configureWithSameDiff(SameDiff sameDiff) {
        if(dimensionVariableName != null)
            this.dimensionVariable = sameDiff.getVariable(dimensionVariableName);

    }
}
