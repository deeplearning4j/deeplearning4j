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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.enums.CoordinateTransformationMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class ResizeBicubic extends DynamicCustomOp {

    private static final double KEYS_CUBIC_COEF = -0.5;
    private static final double ORDINARY_COEF = -0.75;

    protected boolean alignCorners = false;
    protected boolean alignPixelCenters = false;

    public ResizeBicubic(@NonNull INDArray image, INDArray size, boolean alignCorners, boolean alignPixelCenters) {
        addInputArgument(image, size);
        addBArgument(alignCorners, alignPixelCenters);
        this.alignCorners = alignCorners;
        this.alignPixelCenters = alignPixelCenters;
    }

    public ResizeBicubic(@NonNull SameDiff sameDiff, @NonNull  SDVariable image,
                         SDVariable size, boolean alignCorners, boolean alignPixelCenters) {
        super(sameDiff, new SDVariable[]{image, size});
        addBArgument(alignCorners, alignPixelCenters);
        this.alignCorners = alignCorners;
        this.alignPixelCenters = alignPixelCenters;
    }

    @Override
    public String opName() {
        return "resize_bicubic";
    }

    @Override
    public String tensorflowName() {
        return "ResizeBicubic";
    }

    @Override
    public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
        throw new UnsupportedOperationException("Use the new Tensorflow Importer instead. This method is now removed.");

    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && (inputDataTypes.size() == 1 || inputDataTypes.size() == 2),
                "Expected 1 or 2 input datatypes for %s, got %s", getClass(), inputDataTypes);
        Preconditions.checkArgument(inputDataTypes.get(0).isFPType() || inputDataTypes.get(0).isIntType(),
                "Image input must be numeric, got %s", inputDataTypes.get(0));
        return Collections.singletonList(inputDataTypes.get(0).isFPType() ? inputDataTypes.get(0) : DataType.FLOAT);
    }

    @Override
    public void configureFromArguments() {
        if (bArguments != null && bArguments.size() >= 2) {
            this.alignCorners = bArguments.get(0);
            this.alignPixelCenters = bArguments.get(1);
        }
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // resize_bicubic.cpp's CUSTOM_OP_IMPL: halfPixelAlign=false -> ASYMMETRIC coords, exclude_outside
        // false, ORDINARY_COEF; halfPixelAlign=true -> HALF_PIXEL coords, exclude_outside true,
        // KEYS_CUBIC_COEF (and the op requires alignCorners=false whenever halfPixelAlign=true). Always
        // the classic 4-tap resizeBicubicFunctorA path -- resize_bicubic never sets antialias.
        // NHWC or HWC (ImageResizeGradients.asNhwc); dIn is reshaped back to the input's own shape below.
        SDVariable input = ImageResizeGradients.asNhwc(sameDiff, arg(0));
        SDVariable gradOut = ImageResizeGradients.asNhwc(sameDiff, f1.get(0));
        SDVariable inHF = sameDiff.sizeAt(input, 1).castTo(DataType.DOUBLE);
        SDVariable inWF = sameDiff.sizeAt(input, 2).castTo(DataType.DOUBLE);
        SDVariable outHF = sameDiff.sizeAt(gradOut, 1).castTo(DataType.DOUBLE);
        SDVariable outWF = sameDiff.sizeAt(gradOut, 2).castTo(DataType.DOUBLE);

        CoordinateTransformationMode coorMode = alignPixelCenters ? CoordinateTransformationMode.HALF_PIXEL
                : CoordinateTransformationMode.ASYMMETRIC;
        boolean excludeOutside = alignPixelCenters;
        double coefficient = alignPixelCenters ? KEYS_CUBIC_COEF : ORDINARY_COEF;

        SDVariable wH = ImageResizeGradients.bicubicAxisWeights(sameDiff, inHF, outHF, alignCorners, coorMode, excludeOutside, coefficient);
        SDVariable wW = ImageResizeGradients.bicubicAxisWeights(sameDiff, inWF, outWF, alignCorners, coorMode, excludeOutside, coefficient);

        SDVariable dIn = ImageResizeGradients.applySeparableWeights(sameDiff, input, gradOut, wH, wW)
                .reshape(sameDiff.shape(arg(0)));
        SDVariable dSize = sameDiff.zerosLike(arg(1));
        return Arrays.asList(dIn, dSize);
    }
}
