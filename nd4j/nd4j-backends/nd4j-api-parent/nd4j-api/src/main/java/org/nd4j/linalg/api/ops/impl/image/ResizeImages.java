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
import org.nd4j.enums.ImageResizeMethod;
import org.nd4j.enums.NearestMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * resize_images (libnd4j/include/ops/declarable/generic/images/resize_images.cpp): with a size input
 * this reads the method from a single iArg, and only accepts the original four TF-v1 methods
 * (ResizeBilinear..ResizeArea, resizeImagesFunctor's kResizeGaussian/Lanczos3/Lanczos5/Mitchellcubic
 * branches fall through to an error). alignCorners is bArg0; preserveAspectRatio is bArg1 and is read
 * only by the native shape function (DECLARE_SHAPE_FN), so the actual output width can differ from the
 * {@code size} input's value whenever it is set -- doDiff below reads the true output size from
 * gradOut's own shape rather than from {@code size} or a cached field.
 */
@NoArgsConstructor
public class ResizeImages extends DynamicCustomOp {

    private static final double ORDINARY_COEF = -0.75;

    protected ImageResizeMethod method = ImageResizeMethod.ResizeBilinear;
    protected boolean alignCorners = false;
    protected boolean preserveAspectRatio = false;

    public ResizeImages(@NonNull SameDiff sameDiff, @NonNull SDVariable image, @NonNull SDVariable size,
                         ImageResizeMethod method, boolean alignCorners, boolean preserveAspectRatio) {
        super("resize_images", sameDiff, new SDVariable[]{image, size});
        validateMethod(method);
        this.method = method;
        this.alignCorners = alignCorners;
        this.preserveAspectRatio = preserveAspectRatio;
        addIArgument(method.methodIndex());
        addBArgument(alignCorners, preserveAspectRatio);
    }

    public ResizeImages(@NonNull INDArray image, @NonNull INDArray size, ImageResizeMethod method,
                         boolean alignCorners, boolean preserveAspectRatio) {
        super("resize_images", new INDArray[]{image, size}, null);
        validateMethod(method);
        this.method = method;
        this.alignCorners = alignCorners;
        this.preserveAspectRatio = preserveAspectRatio;
        addIArgument(method.methodIndex());
        addBArgument(alignCorners, preserveAspectRatio);
    }

    private static void validateMethod(ImageResizeMethod method) {
        Preconditions.checkArgument(method.methodIndex() <= ImageResizeMethod.ResizeArea.methodIndex(),
                "resize_images only supports methods up to ResizeArea (index %s), got %s",
                ImageResizeMethod.ResizeArea.methodIndex(), method);
    }

    @Override
    public String opName() {
        return "resize_images";
    }

    @Override
    public void configureFromArguments() {
        if (iArguments != null && !iArguments.isEmpty()) {
            this.method = ImageResizeMethod.values()[iArguments.get(0).intValue()];
        }
        if (bArguments != null && bArguments.size() > 1) {
            this.alignCorners = bArguments.get(0);
            this.preserveAspectRatio = bArguments.get(1);
        }
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("method", method);
        ret.put("alignCorners", alignCorners);
        ret.put("preserveAspectRatio", preserveAspectRatio);
        return ret;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // NHWC or HWC (ImageResizeGradients.asNhwc); dIn is reshaped back to the input's own shape below.
        SDVariable input = ImageResizeGradients.asNhwc(sameDiff, arg(0));
        SDVariable gradOut = ImageResizeGradients.asNhwc(sameDiff, f1.get(0));
        SDVariable inHF = sameDiff.sizeAt(input, 1).castTo(DataType.DOUBLE);
        SDVariable inWF = sameDiff.sizeAt(input, 2).castTo(DataType.DOUBLE);
        SDVariable outHF = sameDiff.sizeAt(gradOut, 1).castTo(DataType.DOUBLE);
        SDVariable outWF = sameDiff.sizeAt(gradOut, 2).castTo(DataType.DOUBLE);

        SDVariable wH;
        SDVariable wW;
        switch (method) {
            case ResizeNearest: {
                // resizeImagesFunctor: ASYMMETRIC coordinates; nearestMode derived from alignCorners.
                CoordinateTransformationMode coorMode = CoordinateTransformationMode.ASYMMETRIC;
                NearestMode nearestMode = alignCorners ? NearestMode.ROUND_PREFER_CEIL : NearestMode.FLOOR;
                wH = ImageResizeGradients.nearestAxisWeights(sameDiff, inHF, outHF, alignCorners, coorMode, nearestMode);
                wW = ImageResizeGradients.nearestAxisWeights(sameDiff, inWF, outWF, alignCorners, coorMode, nearestMode);
                break;
            }
            case ResizeBicubic: {
                // resizeImagesFunctor -> resizeBicubicFunctor -> resizeBicubicFunctorA(ASYMMETRIC, exclude_outside=false, ORDINARY_COEF).
                wH = ImageResizeGradients.bicubicAxisWeights(sameDiff, inHF, outHF, alignCorners,
                        CoordinateTransformationMode.ASYMMETRIC, false, ORDINARY_COEF);
                wW = ImageResizeGradients.bicubicAxisWeights(sameDiff, inWF, outWF, alignCorners,
                        CoordinateTransformationMode.ASYMMETRIC, false, ORDINARY_COEF);
                break;
            }
            case ResizeArea: {
                wH = ImageResizeGradients.areaAxisWeights(sameDiff, inHF, outHF, alignCorners);
                wW = ImageResizeGradients.areaAxisWeights(sameDiff, inWF, outWF, alignCorners);
                break;
            }
            default: {
                // ResizeBilinear: resizeImagesFunctor -> resizeBilinearFunctor(alignCorners, halfPixelCenters=false).
                wH = ImageResizeGradients.bilinearAxisWeights(sameDiff, inHF, outHF, alignCorners, false);
                wW = ImageResizeGradients.bilinearAxisWeights(sameDiff, inWF, outWF, alignCorners, false);
                break;
            }
        }

        SDVariable dIn = ImageResizeGradients.applySeparableWeights(sameDiff, input, gradOut, wH, wW)
                .reshape(sameDiff.shape(arg(0)));
        SDVariable dSize = sameDiff.zerosLike(arg(1));
        return Arrays.asList(dIn, dSize);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkArgument(dataTypes != null && dataTypes.size() == 2,
                "Expected exactly 2 input datatypes, got %s", dataTypes);
        Preconditions.checkArgument(dataTypes.get(0).isFPType() || dataTypes.get(0).isIntType(),
                "Image input must be numeric, got %s", dataTypes.get(0));
        return Collections.singletonList(dataTypes.get(0).isFPType() ? dataTypes.get(0) : DataType.FLOAT);
    }
}
