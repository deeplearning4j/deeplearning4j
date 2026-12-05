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
import org.nd4j.linalg.api.ops.impl.shape.GatherBp;
import org.nd4j.linalg.factory.Nd4j;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class ResizeBilinear extends DynamicCustomOp {
    protected boolean alignCorners = false;
    protected boolean halfPixelCenters = false;
    protected Integer height = null;
    protected Integer width = null;

    public ResizeBilinear(@NonNull SameDiff sd, @NonNull SDVariable input, int height, int width,
                          boolean alignCorners, boolean halfPixelCenters){
        super(sd, input);
        this.alignCorners = alignCorners;
        this.height = height;
        this.width = width;
        this.halfPixelCenters = halfPixelCenters;
        addArgs();
    }

    public ResizeBilinear(@NonNull INDArray x, INDArray z, int height, int width,
                          boolean alignCorners, boolean halfPixelCenters) {
        super(new INDArray[]{x}, new INDArray[]{z});
        this.alignCorners = alignCorners;
        this.halfPixelCenters = halfPixelCenters;
        this.height = height;
        this.width = width;
        addArgs();
    }

    public ResizeBilinear(INDArray input, int height, int width, boolean alignCorners, boolean halfPixelCenters) {
        this(input,null,height,width,alignCorners,halfPixelCenters);
    }

    @Override
    public String opName() {
        return "resize_bilinear";
    }

    @Override
    public String tensorflowName() {
        return "ResizeBilinear";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    protected void addArgs() {
        // to be implemented
        iArguments.clear();
        if(height != null && width != null){
            iArguments.add(Long.valueOf(height));
            iArguments.add(Long.valueOf(width));
        }
        addBArgument(alignCorners, halfPixelCenters);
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
        // resize_bilinear's per-axis tap (libnd4j/include/ops/declarable/helpers/image_resize.h
        // computeBilinearAxisTap): in = scaler(i, scale); bottom = max(floor(in),0); top=min(ceil(in),inSize-1);
        // frac = in - floor(in); out-axis-value = (1-frac)*in[bottom] + frac*in[top]. scale/scaler depend on
        // the static alignCorners/halfPixelCenters flags, the static output size (height/width -- op config,
        // never read from an input's shape), and the INPUT size -- which, unlike height/width, is an
        // activation dimension and must be read dynamically (sizeAt), not via getShape(). bottom/top/frac are
        // therefore graph values of static length (=height or =width) but dynamic content, and the gradient
        // is two sequential GatherBp scatter-adds per axis (one for the "bottom" tap weighted by (1-frac), one
        // for "top" weighted by frac) -- the same GatherBp-based dynamic-shape scatter ResizeNearestNeighbor's
        // doDiff uses, generalized from a one-tap to a two-tap tabulation. Resize is separable (H then W).
        // NHWC or HWC (ImageResizeGradients.asNhwc); dIn is reshaped back to the input's own shape below.
        SDVariable input = ImageResizeGradients.asNhwc(sameDiff, arg(0));
        SDVariable gradOut = ImageResizeGradients.asNhwc(sameDiff, f1.get(0));
        int outH = height;
        int outW = width;

        SDVariable inHInt = sameDiff.sizeAt(input, 1).castTo(DataType.INT64);
        SDVariable inHF = inHInt.castTo(DataType.DOUBLE);
        SDVariable inWF = sameDiff.sizeAt(input, 2).castTo(DataType.DOUBLE);

        SDVariable[] hTaps = bilinearAxisIndices(inHF, outH);
        SDVariable[] wTaps = bilinearAxisIndices(inWF, outW);

        SDVariable hShapeVec = sameDiff.concat(0,
                sameDiff.sizeAt(input, 0).castTo(DataType.INT64).reshape(1),
                inHInt.reshape(1),
                sameDiff.constant(Nd4j.scalar((long) outW)).castTo(DataType.INT64).reshape(1),
                sameDiff.sizeAt(input, 3).castTo(DataType.INT64).reshape(1));
        SDVariable tmp = axisScatterGrad(hShapeVec, hTaps[0], hTaps[1], hTaps[2], gradOut, 1L, outH);
        SDVariable dIn = axisScatterGrad(sameDiff.shape(input), wTaps[0], wTaps[1], wTaps[2], tmp, 2L, outW);
        return Collections.singletonList(dIn.reshape(sameDiff.shape(arg(0))));
    }

    /**
     * Dynamic bottom/top/frac tap for one axis of resize_bilinear's separable interpolation (see
     * image_resize.h computeBilinearAxisTap / CoordinateTransformationMode): bottom/top are INT64 index
     * vectors of static length outSize (dynamic content, driven by the runtime input size inSizeF), frac
     * is the fractional weight on the "top" tap ((1-frac) is the weight on "bottom").
     */
    private SDVariable[] bilinearAxisIndices(SDVariable inSizeF, long outSize) {
        SDVariable scale = (alignCorners && outSize > 1)
                ? inSizeF.sub(1.0).div((double) (outSize - 1))
                : inSizeF.div((double) outSize);
        SDVariable i = sameDiff.range(0.0, (double) outSize, 1.0, inSizeF.dataType());
        SDVariable in = alignCorners ? i.mul(scale)
                : (halfPixelCenters ? i.add(0.5).mul(scale).sub(0.5) : i.mul(scale));
        SDVariable inFloor = sameDiff.math().floor(in);
        SDVariable bottom = sameDiff.math().max(inFloor, sameDiff.constant(0.0).castTo(inFloor.dataType()));
        SDVariable top = sameDiff.math().min(sameDiff.math().ceil(in), inSizeF.sub(1.0));
        SDVariable frac = in.sub(inFloor);
        return new SDVariable[]{bottom.castTo(DataType.INT64), top.castTo(DataType.INT64), frac};
    }

    /**
     * Scatters gOut back along {@code axis} into a tensor shaped {@code targetShapeVec}, splitting each
     * output position's gradient between its "bottom" and "top" taps per {@code frac}, via two GatherBp
     * scatter-adds (GatherBp is the framework's existing dynamic-shape-safe scatter-add-by-index).
     */
    private SDVariable axisScatterGrad(SDVariable targetShapeVec, SDVariable bottom, SDVariable top,
                                        SDVariable frac, SDVariable gOut, long axis, long axisLen) {
        long[] bshape = new long[]{1, 1, 1, 1};
        bshape[(int) axis] = axisLen;
        SDVariable fracB = frac.castTo(gOut.dataType()).reshape(bshape);
        SDVariable oneMinusFracB = frac.mul(-1.0).add(1.0).castTo(gOut.dataType()).reshape(bshape);
        SDVariable gBottom = new GatherBp(sameDiff, targetShapeVec, bottom, gOut.mul(oneMinusFracB), axis)
                .outputVariable();
        SDVariable gTop = new GatherBp(sameDiff, targetShapeVec, top, gOut.mul(fracB), axis).outputVariable();
        return gBottom.add(gTop);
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
