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

package org.nd4j.linalg.api.ops.impl.transforms.clip;

import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.shade.guava.primitives.Ints;
import org.nd4j.shade.guava.primitives.Longs;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class ClipByNorm extends DynamicCustomOp {

    private double clipValue;

    public ClipByNorm() {

    }

    public ClipByNorm(SameDiff sameDiff, SDVariable x, double clipValue, long... dimensions) {
        super(null, sameDiff, new SDVariable[]{x});
        this.clipValue = clipValue;
        this.dimensions = dimensions;
        addIArgument(dimensions);
        addTArgument(clipValue);
    }

    public ClipByNorm(INDArray in, double clipValue, long... dimensions){
        this(in, null, clipValue, dimensions);
    }

    public ClipByNorm(INDArray in, INDArray out, double clipValue, long... dimensions){
        super(null, new INDArray[]{in}, wrapOrNull(out), Collections.singletonList(clipValue), dimensions);
    }

    public ClipByNorm(SameDiff sd, SDVariable x, SDVariable clipValue, SDVariable dimensions) {
        super(null,sd,new SDVariable[]{x,clipValue,dimensions});
    }

    public ClipByNorm(INDArray x, INDArray clipValue, INDArray dimensions) {
        super(null,new INDArray[]{x,clipValue,dimensions},null);
    }

    @Override
    public String opName() {
        return "clipbynorm";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Not yet implemented");
    }

    @Override
    public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
        throw new UnsupportedOperationException("Not yet implemented");
    }

    @Override
    public void setPropertiesForFunction(Map<String, Object> properties) {
        if(properties.containsKey("clipValue")) {
            Double clip = getDoubleValueFromProperty("clipValue",properties);
            this.clipValue = clip;
        }

        if(properties.containsKey("dimensions")) {
            Long dimension = getLongValueFromProperty("dimensions",properties);
            this.dimensions = new long[]{dimension.longValue()};
        }

    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        // The integer arguments are the dimensions; none means the norm of the whole array. An op rebuilt from its
        // serialized form (the gradient graph is built from such copies) must come back with an empty array then, not
        // with none: doDiff hands the dimensions on to the backward op.
        this.dimensions = Longs.toArray(iArguments);

        if(!tArguments.isEmpty()) {
            this.clipValue = tArguments.get(0);
        }

    }

    /**
     * The argument form (x; clip value and axes as arguments) hands its arguments to the backward op. The operand form
     * (x, clip[, axes]) hands it the same operands: the native clipbynorm_bp reads the clip value from its input 2 and
     * the axes from its input 3. The clip value then has a gradient of its own: where a tensor is clipped,
     * {@code z = x * clip / a} with {@code a = |x| > clip}, so dz/dclip = x / a. The axes have none.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        long[] dims = dimensions == null ? new long[0] : dimensions;
        if (args().length == 1) {
            return new ClipByNormBp(sameDiff, arg(), grad.get(0), clipValue, dims).outputs();
        }

        SDVariable x = arg(0);
        SDVariable clip = arg(1);
        SDVariable u = grad.get(0);
        boolean axesOperand = args().length > 2;
        SDVariable dLdx = axesOperand
                ? new ClipByNormBp(sameDiff, x, u, clip, arg(2)).outputVariable()
                : new ClipByNormBp(sameDiff, x, u, clip, dims).outputVariable();

        SDVariable a = axesOperand ? sameDiff.math.norm2(x, arg(2), true) : x.norm2(true, dims);
        SDVariable mask = a.gt(clip.castTo(x.dataType())).castTo(x.dataType());
        SDVariable dLdClip = mask.mul(u).mul(x).div(a).sum()
                .castTo(clip.dataType())
                .reshape(sameDiff.shape(clip));

        List<SDVariable> out = new ArrayList<>(Arrays.asList(dLdx, dLdClip));
        if (axesOperand) out.add(sameDiff.zerosLike(arg(2)));
        return out;
    }

    /** x's type, for the argument form (x) and for the operand form (x, clip[, axes]). */
    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1 && inputDataTypes.size() <= 3,
                "Expected 1 to 3 input datatypes (x[, clip[, axes]]) for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
