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

import java.util.Collections;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.shape.GatherBp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.List;
import java.util.Map;

public class ResizeNearestNeighbor extends DynamicCustomOp {

    protected Integer height = null;
    protected Integer width = null;
    protected boolean alignCorners = false;
    protected boolean halfPixelCenters = false;

    public ResizeNearestNeighbor() {
    }

    public ResizeNearestNeighbor(@NonNull SameDiff sd, @NonNull SDVariable image, int height, int width,
                                  boolean alignCorners, boolean halfPixelCenters) {
        super(sd, image);
        this.height = height;
        this.width = width;
        this.alignCorners = alignCorners;
        this.halfPixelCenters = halfPixelCenters;
        addArgs();
    }

    protected void addArgs() {
        iArguments.clear();
        if (height != null && width != null) {
            addIArgument(height);
            addIArgument(width);
        }
        addBArgument(alignCorners, halfPixelCenters);
    }

    @Override
    public void configureFromArguments() {
        super.configureFromArguments();
        if (iArguments.size() >= 2) {
            this.height = iArguments.get(0).intValue();
            this.width = iArguments.get(1).intValue();
        }
        if (!bArguments.isEmpty()) {
            this.alignCorners = bArguments.get(0);
        }
        if (bArguments.size() > 1) {
            this.halfPixelCenters = bArguments.get(1);
        }
    }

    @Override
    public String opName() {
        return "resize_nearest_neighbor";
    }

    @Override
    public String tensorflowName() {
        return "ResizeNearestNeighbor";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        configureFromArguments();
        // resize_nearest_neighbor (libnd4j/include/ops/declarable/generic/images/resize_neighbor.cpp,
        // helpers/image_resize.h resizeNearestAxisIndex): nearestMode = alignCorners ? ROUND_PREFER_CEIL
        // : FLOOR; coorMode = halfPixelCenters ? HALF_PIXEL_NN : ASYMMETRIC. All 4 combinations reduce to
        // one per-axis formula:
        //   scale = (alignCorners && outSize>1) ? (inSize-1)/(outSize-1) : inSize/outSize
        //   source = halfPixelCenters ? (i+0.5)*scale : i*scale
        //   rounded = alignCorners ? floor(source+0.5) : floor(source)     [p_round_prefer_ceil==roundf,
        //                                                                    == floor(x+0.5) for x>=0]
        //   index(i) = max(0, min(rounded, inSize-1))
        // -- a many-to-one gather with weight 1 along each axis, so the gradient is the exact adjoint of
        // a per-axis gather: GatherBp (the framework's own scatter-add-by-index backward primitive),
        // fed a dynamic (size_at-derived) input extent rather than a static getShape() read -- so this
        // also works when the input is ARRAY-typed (shape unresolved until runtime).
        // NHWC or HWC (ImageResizeGradients.asNhwc); dIn is reshaped back to the input's own shape below.
        SDVariable input = ImageResizeGradients.asNhwc(sameDiff, arg(0));
        SDVariable gradOut = ImageResizeGradients.asNhwc(sameDiff, f1.get(0));
        SDVariable inHF = sameDiff.sizeAt(input, 1).castTo(DataType.DOUBLE);
        SDVariable inWF = sameDiff.sizeAt(input, 2).castTo(DataType.DOUBLE);
        SDVariable idxH = nearestAxisIndices(inHF, height);
        SDVariable idxW = nearestAxisIndices(inWF, width);

        SDVariable intermediateShape = sameDiff.concat(0,
                sameDiff.sizeAt(input, 0).castTo(DataType.INT64).reshape(1),
                sameDiff.sizeAt(input, 1).castTo(DataType.INT64).reshape(1),
                sameDiff.constant(Nd4j.scalar((long) width)).castTo(DataType.INT64).reshape(1),
                sameDiff.sizeAt(input, 3).castTo(DataType.INT64).reshape(1));
        SDVariable tmp = new GatherBp(sameDiff, intermediateShape, idxH, gradOut, 1L).outputVariable();
        SDVariable dIn = new GatherBp(sameDiff, sameDiff.shape(input), idxW, tmp, 2L).outputVariable();
        return Collections.singletonList(dIn.reshape(sameDiff.shape(arg(0))));
    }

    /** Dynamic per-axis nearest-neighbor source index, matching helpers/image_resize.h resizeNearestAxisIndex. */
    private SDVariable nearestAxisIndices(SDVariable inSizeF, long outSize) {
        SDVariable scale = (alignCorners && outSize > 1)
                ? inSizeF.sub(1.0).div((double) (outSize - 1))
                : inSizeF.div((double) outSize);
        SDVariable i = sameDiff.range(0.0, (double) outSize, 1.0, inSizeF.dataType());
        SDVariable source = halfPixelCenters ? i.add(0.5).mul(scale) : i.mul(scale);
        SDVariable rounded = alignCorners ? sameDiff.math().floor(source.add(0.5)) : sameDiff.math().floor(source);
        SDVariable idx = sameDiff.math().min(rounded, inSizeF.sub(1.0));
        idx = sameDiff.math().max(idx, sameDiff.constant(0.0).castTo(idx.dataType()));
        return idx.castTo(DataType.INT64);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 1 || inputDataTypes.size() == 2),
                "Expected 1 or 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        Preconditions.checkArgument(inputDataTypes.get(0).isFPType() || inputDataTypes.get(0).isIntType(),
                "Image input must be numeric, got %s", inputDataTypes.get(0));
        // Nearest-neighbor copies source values: every numeric image keeps its own type (resize_neighbor.cpp).
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
