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
package org.nd4j.linalg.api.ops.impl.image;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import lombok.val;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class ResizeArea extends DynamicCustomOp {
    protected boolean alignCorners = false;
    protected Integer height = null;
    protected Integer width = null;

    public ResizeArea(@NonNull SameDiff sd, @NonNull SDVariable image, int height, int width,
                          boolean alignCorners) {
        super(sd, image);
        this.alignCorners = alignCorners;
        this.height = height;
        this.width = width;
        addArgs();
    }

    public ResizeArea(@NonNull INDArray x, int height, int width, boolean alignCorners) {
        super(new INDArray[]{x}, null);
        this.alignCorners = alignCorners;
        this.height = height;
        this.width = width;
        addArgs();
    }

    public ResizeArea(@NonNull INDArray x, INDArray z, int height, int width,
                          boolean alignCorners) {
        super(new INDArray[]{x}, new INDArray[]{z});
        this.alignCorners = alignCorners;
        this.height = height;
        this.width = width;
        addArgs();
    }

    @Override
    public String opName() {
        return "resize_area";
    }

    @Override
    public String tensorflowName() {
        return "ResizeArea";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    protected void addArgs() {
        iArguments.clear();
        if(height != null && width != null) {
            if (sameDiff != null) {
                // A graph op's inputs are its SDVariable args: an INDArray input argument never reaches the
                // graph, so resize_area saw one input and no size ("Resize params ommited as pair ints nor
                // int tensor"). resize_area takes the size as its (height, width) int args instead.
                addIArgument(height, width);
            } else {
                INDArray size = Nd4j.createFromArray(new int[]{height,width});
                addInputArgument(size);
            }
        }
        addBArgument(alignCorners);
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String,Object> ret = new LinkedHashMap<>();
        ret.put("alignCorners", alignCorners);
        ret.put("height", height);
        ret.put("width", width);
        return ret;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // resize_area (libnd4j/include/ops/declarable/helpers/cpu/image_resize.cpp, image_resize.h
        // resizeAreaSpanWeight/resizeAreaAxisSpan): each output position's value is a box-filtered
        // average of input positions in its continuous span [pos*axisScale, (pos+1)*axisScale), with
        // partial weight at the span's two boundary taps; the per-element weighted sum is finally
        // divided once by heightScale*widthScale (cuda/image_resize.cu: `scale = 1.f /
        // (st.heightScale * st.widthScale)`). Since resize_area is separable, dividing each axis's
        // own weight row by its own weight-sum (== that axis's scale, since the raw per-tap weights
        // over a span always sum to exactly coordEnd-coordStart) is equivalent to that one combined
        // division, giving a proper row-stochastic [outSize x inSize] weight matrix per axis -- then
        // the gradient is the same two-step broadcast-multiply-then-sum contraction used by
        // ResizeBilinear/ResizeNearestNeighbor above. Unlike bilinear's always-exactly-2-taps-per-axis
        // structure, an area-resize span can cover an unbounded number of input positions, so (unlike
        // ResizeBilinear) the weight matrix cannot be built from a small, fixed number of GatherBp taps;
        // instead it is computed as one fully-vectorized [outSize x inSize] overlap-length expression
        // (max/min/sub, broadcasting the static outSize axis against the dynamic inSize axis), with no
        // Java-side loop over input positions and no getShape() read on input/gradOut. height/width
        // (outH/outW) stay static op config, exactly as for ResizeBilinear/ResizeNearestNeighbor; N/inH/
        // inW/C are all read dynamically (sizeAt), since input is a genuine activation in general.
        // NHWC or HWC (ImageResizeGradients.asNhwc); dIn is reshaped back to the input's own shape below.
        SDVariable input = ImageResizeGradients.asNhwc(sameDiff, arg(0));
        int outH = height;
        int outW = width;

        SDVariable nV = sameDiff.sizeAt(input, 0).castTo(DataType.INT64);
        SDVariable inHV = sameDiff.sizeAt(input, 1).castTo(DataType.INT64);
        SDVariable inWV = sameDiff.sizeAt(input, 2).castTo(DataType.INT64);
        SDVariable cV = sameDiff.sizeAt(input, 3).castTo(DataType.INT64);
        SDVariable inHF = inHV.castTo(DataType.DOUBLE);
        SDVariable inWF = inWV.castTo(DataType.DOUBLE);

        SDVariable gradOut = ImageResizeGradients.asNhwc(sameDiff, f1.get(0));
        SDVariable wH = areaAxisWeightsDynamic(inHF, outH); // [outH, inH]
        SDVariable wW = areaAxisWeightsDynamic(inWF, outW); // [outW, inW]

        SDVariable one = sameDiff.constant(Nd4j.scalar(1L)).reshape(1);
        SDVariable outHConst = sameDiff.constant(Nd4j.scalar((long) outH)).reshape(1);
        SDVariable outWConst = sameDiff.constant(Nd4j.scalar((long) outW)).reshape(1);

        SDVariable gradOut5Shape = sameDiff.concat(0, nV.reshape(1), outHConst, one, outWConst, cV.reshape(1));
        SDVariable gradOut5 = gradOut.reshape(gradOut5Shape); // [N, outH, 1, outW, C]
        SDVariable wH5 = wH.castTo(gradOut.dataType()).reshape(1, outH, -1, 1, 1); // [1, outH, inH, 1, 1]
        SDVariable tmp = sameDiff.sum(gradOut5.mul(wH5), false, 1); // -> [N, inH, outW, C]

        SDVariable tmp5Shape = sameDiff.concat(0, nV.reshape(1), inHV.reshape(1), outWConst, one, cV.reshape(1));
        SDVariable tmp5 = tmp.reshape(tmp5Shape); // [N, inH, outW, 1, C]
        SDVariable wW5 = wW.castTo(gradOut.dataType()).reshape(1, 1, outW, -1, 1); // [1, 1, outW, inW, 1]
        SDVariable dIn = sameDiff.sum(tmp5.mul(wW5), false, 2); // -> [N, inH, inW, C]
        return Collections.singletonList(dIn.reshape(sameDiff.shape(arg(0))));
    }

    /**
     * Vectorized, dynamic-shape-safe [outSize x inSize] row-stochastic area-resize weight matrix:
     * overlap(pos,i) = length of intersection of the input unit cell [i,i+1) with the output position's
     * continuous span [pos*scale, (pos+1)*scale), row-normalized by that span's total overlap. outSize is
     * static op config (height/width); inSizeF is the dynamic (sizeAt-derived) input size.
     */
    private SDVariable areaAxisWeightsDynamic(SDVariable inSizeF, int outSize) {
        SDVariable scale = (alignCorners && outSize > 1)
                ? inSizeF.sub(1.0).div((double) (outSize - 1))
                : inSizeF.div((double) outSize);
        SDVariable posIdx = sameDiff.range(0.0, (double) outSize, 1.0, DataType.DOUBLE).reshape(-1, 1); // [outSize,1]
        SDVariable coordStart = posIdx.mul(scale);
        SDVariable coordEnd = posIdx.add(1.0).mul(scale);

        SDVariable iIdx = sameDiff.range(sameDiff.constant(0.0), inSizeF, sameDiff.constant(1.0), DataType.DOUBLE)
                .reshape(1, -1); // [1, inSize]
        SDVariable left = sameDiff.math().max(iIdx, coordStart); // [outSize, inSize]
        SDVariable right = sameDiff.math().min(iIdx.add(1.0), coordEnd);
        SDVariable overlap = sameDiff.math().max(right.sub(left), sameDiff.constant(0.0).castTo(DataType.DOUBLE));
        SDVariable rowSum = sameDiff.sum(overlap, true, 1);
        SDVariable safeRowSum = sameDiff.math().max(rowSum, sameDiff.constant(1e-10).castTo(DataType.DOUBLE));
        return overlap.div(safeRowSum);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 1 || inputDataTypes.size() == 2),
                "Expected 1 or 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        Preconditions.checkArgument(inputDataTypes.get(0).isFPType() || inputDataTypes.get(0).isIntType(),
                "Image input must be numeric, got %s", inputDataTypes.get(0));
        return Collections.singletonList(inputDataTypes.get(0).isFPType() ? inputDataTypes.get(0) : DataType.FLOAT);
    }
}

