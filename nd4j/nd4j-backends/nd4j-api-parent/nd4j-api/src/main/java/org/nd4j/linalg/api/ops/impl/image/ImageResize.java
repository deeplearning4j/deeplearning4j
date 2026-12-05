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
import org.nd4j.enums.ImageResizeMethod;
import org.nd4j.enums.NearestMode;
import org.nd4j.enums.CoordinateTransformationMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@NoArgsConstructor
public class ImageResize extends DynamicCustomOp {

    private static final double KEYS_CUBIC_COEF = -0.5;

    protected ImageResizeMethod method = ImageResizeMethod.ResizeBilinear;
    protected CoordinateTransformationMode coorMode = CoordinateTransformationMode.HALF_PIXEL;
    protected NearestMode nearestMode = NearestMode.FLOOR;
    protected boolean exclude_outside = true;
    protected double bicubicCoefficient = KEYS_CUBIC_COEF;
    protected boolean antialias = false;
    protected boolean preserveAspectRatio = false;

    @Override
    public String opName() {
        return "image_resize";
    }


    public ImageResize(@NonNull SameDiff sameDiff, @NonNull SDVariable in, @NonNull SDVariable size, boolean preserveAspectRatio, boolean antialias, ImageResizeMethod method) {
        super("image_resize", sameDiff, new SDVariable[]{in, size});
        addBArgument(preserveAspectRatio, antialias);
        addIArgument(method.methodIndex());
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = antialias;
        this.coorMode = method == ImageResizeMethod.ResizeNearest ? CoordinateTransformationMode.HALF_PIXEL_NN : CoordinateTransformationMode.HALF_PIXEL;
    }

    public ImageResize(@NonNull INDArray in, @NonNull INDArray size, boolean preserveAspectRatio, boolean antialias, ImageResizeMethod method) {
        super("image_resize", new INDArray[]{in, size}, null);
        Preconditions.checkArgument(in.rank() == 3 || in.rank() == 4,
                "expected an NHWC [batchSize, height, width, channels] or HWC [height, width, channels] image (image_resize accepts rank 4 or 3), got rank %s", in.rank());
        addBArgument(preserveAspectRatio, antialias);
        addIArgument(method.methodIndex());
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = antialias;
        this.coorMode = method == ImageResizeMethod.ResizeNearest ? CoordinateTransformationMode.HALF_PIXEL_NN : CoordinateTransformationMode.HALF_PIXEL;
    }

    public ImageResize(@NonNull SameDiff sameDiff, @NonNull SDVariable in, @NonNull SDVariable size,double bicubicCoefficient, boolean preserveAspectRatio, boolean antialias) {
        super("image_resize", sameDiff, new SDVariable[]{in, size});
        ImageResizeMethod method = ImageResizeMethod.ResizeBicubic;
        addBArgument(preserveAspectRatio, antialias);
        addIArgument(method.methodIndex());
        addTArgument(bicubicCoefficient);
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = antialias;
        this.bicubicCoefficient = bicubicCoefficient;
        this.coorMode = CoordinateTransformationMode.HALF_PIXEL;
    }

    public ImageResize(@NonNull INDArray in, @NonNull INDArray size, double bicubicCoefficient, boolean exclude_outside, boolean preserveAspectRatio) {
        super("image_resize", new INDArray[]{in, size}, null);
        Preconditions.checkArgument(in.rank() == 3 || in.rank() == 4,
                "expected an NHWC [batchSize, height, width, channels] or HWC [height, width, channels] image (image_resize accepts rank 4 or 3), got rank %s", in.rank());
        ImageResizeMethod method = ImageResizeMethod.ResizeBicubic;
        addBArgument(preserveAspectRatio, false, exclude_outside);
        addIArgument(method.methodIndex());
        addTArgument(bicubicCoefficient);
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = false;
        this.exclude_outside = exclude_outside;
        this.bicubicCoefficient = bicubicCoefficient;
        this.coorMode = CoordinateTransformationMode.HALF_PIXEL;
    }

    public ImageResize(@NonNull INDArray in, @NonNull INDArray size, double bicubicCoefficient, CoordinateTransformationMode coorMode, boolean exclude_outside, boolean preserveAspectRatio) {
        super("image_resize", new INDArray[]{in, size}, null);
        Preconditions.checkArgument(in.rank() == 3 || in.rank() == 4,
                "expected an NHWC [batchSize, height, width, channels] or HWC [height, width, channels] image (image_resize accepts rank 4 or 3), got rank %s", in.rank());
        ImageResizeMethod method = ImageResizeMethod.ResizeBicubic;
        addBArgument(preserveAspectRatio, false, exclude_outside);
        addIArgument(method.methodIndex());
        addIArgument(coorMode.getIndex());
        addTArgument(bicubicCoefficient);
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = false;
        this.exclude_outside = exclude_outside;
        this.bicubicCoefficient = bicubicCoefficient;
        this.coorMode = coorMode;
    }

    public ImageResize(@NonNull INDArray in, @NonNull INDArray size, NearestMode nearestMode, boolean preserveAspectRatio, boolean antialias) {
        super("image_resize", new INDArray[]{in, size}, null);
        Preconditions.checkArgument(in.rank() == 3 || in.rank() == 4,
                "expected an NHWC [batchSize, height, width, channels] or HWC [height, width, channels] image (image_resize accepts rank 4 or 3), got rank %s", in.rank());
        ImageResizeMethod method = ImageResizeMethod.ResizeNearest;
        CoordinateTransformationMode coorMode = CoordinateTransformationMode.HALF_PIXEL_NN;
        addBArgument(preserveAspectRatio, antialias);
        addIArgument(method.methodIndex());
        addIArgument(coorMode.getIndex());
        addIArgument(nearestMode.getIndex());
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = antialias;
        this.coorMode = coorMode;
        this.nearestMode = nearestMode;
    }

    public ImageResize(@NonNull INDArray in, @NonNull INDArray size, CoordinateTransformationMode coorMode, NearestMode nearestMode, boolean preserveAspectRatio, boolean antialias) {
        super("image_resize", new INDArray[]{in, size}, null);
        Preconditions.checkArgument(in.rank() == 3 || in.rank() == 4,
                "expected an NHWC [batchSize, height, width, channels] or HWC [height, width, channels] image (image_resize accepts rank 4 or 3), got rank %s", in.rank());
        ImageResizeMethod method = ImageResizeMethod.ResizeNearest;
        addBArgument(preserveAspectRatio, antialias);
        addIArgument(method.methodIndex());
        addIArgument(coorMode.getIndex());
        addIArgument(nearestMode.getIndex());
        this.method = method;
        this.preserveAspectRatio = preserveAspectRatio;
        this.antialias = antialias;
        this.coorMode = coorMode;
        this.nearestMode = nearestMode;
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions
                .checkArgument(dataTypes != null && dataTypes.size() == 2, "Expected exactly 2 input datatypes, got %s", dataTypes);
        Preconditions.checkArgument(dataTypes.get(0).isFPType() || dataTypes.get(0).isIntType(),
                "Image input must be numeric, got %s", dataTypes.get(0));
        // image_resize.cpp's shape function: nearest (iArg 0) copies, so an integer image keeps its type there.
        boolean nearest = !iArguments.isEmpty() && iArguments.get(0) == ImageResizeMethod.ResizeNearest.methodIndex();
        DataType image = dataTypes.get(0);
        return Collections.singletonList(image.isFPType() || nearest ? image : DataType.FLOAT);
    }

    @Override
    public void configureFromArguments() {
        // Mirrors image_resize.cpp's CUSTOM_OP_IMPL default resolution for args a constructor omitted.
        boolean antialiasV = bArguments != null && bArguments.size() >= 2 && bArguments.get(1);
        boolean excludeOutsideV = true;
        if (bArguments != null && bArguments.size() >= 3) {
            excludeOutsideV = bArguments.get(2);
        }
        double coefV = KEYS_CUBIC_COEF;
        if (tArguments != null && !tArguments.isEmpty()) {
            coefV = tArguments.get(0);
        }
        ImageResizeMethod methodV = ImageResizeMethod.ResizeBilinear;
        if (iArguments != null && !iArguments.isEmpty()) {
            methodV = ImageResizeMethod.values()[iArguments.get(0).intValue()];
        }
        CoordinateTransformationMode coorModeV;
        if (iArguments != null && iArguments.size() >= 2) {
            coorModeV = CoordinateTransformationMode.values()[iArguments.get(1).intValue()];
        } else {
            coorModeV = methodV == ImageResizeMethod.ResizeNearest ? CoordinateTransformationMode.HALF_PIXEL_NN : CoordinateTransformationMode.HALF_PIXEL;
        }
        NearestMode nearestModeV = NearestMode.FLOOR;
        if (methodV == ImageResizeMethod.ResizeNearest && iArguments != null && iArguments.size() == 3) {
            nearestModeV = NearestMode.values()[iArguments.get(2).intValue()];
        }
        boolean preserveAspectRatioV = bArguments != null && !bArguments.isEmpty() && bArguments.get(0);

        this.antialias = antialiasV;
        this.exclude_outside = excludeOutsideV;
        this.bicubicCoefficient = coefV;
        this.method = methodV;
        this.coorMode = coorModeV;
        this.nearestMode = nearestModeV;
        this.preserveAspectRatio = preserveAspectRatioV;
    }

    @Override
    public Map<String, Object> propertiesForFunction() {
        Map<String, Object> ret = new LinkedHashMap<>();
        ret.put("method", method);
        ret.put("coorMode", coorMode);
        ret.put("nearestMode", nearestMode);
        ret.put("exclude_outside", exclude_outside);
        ret.put("bicubicCoefficient", bicubicCoefficient);
        ret.put("antialias", antialias);
        ret.put("preserveAspectRatio", preserveAspectRatio);
        return ret;
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // image_resize.cpp's resizeFunctor dispatch (see ImageResizeGradients for the per-branch native
        // call it mirrors): Nearest/Area never take alignCorners here (image_resize always passes
        // alignCorners=false into resizeNeighborFunctor/resizeArea); Bilinear/Gaussian/Lanczos3/Lanczos5/
        // Mitchellcubic always go through the generic windowed-kernel path (computeSpans); Bicubic uses
        // that same windowed path only when antialias=true, otherwise the classic 4-tap path.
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
            case ResizeNearest:
                wH = ImageResizeGradients.nearestAxisWeights(sameDiff, inHF, outHF, false, coorMode, nearestMode);
                wW = ImageResizeGradients.nearestAxisWeights(sameDiff, inWF, outWF, false, coorMode, nearestMode);
                break;
            case ResizeArea:
                wH = ImageResizeGradients.areaAxisWeights(sameDiff, inHF, outHF, false);
                wW = ImageResizeGradients.areaAxisWeights(sameDiff, inWF, outWF, false);
                break;
            case ResizeBicubic:
                if (antialias) {
                    wH = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inHF, outHF, true,
                            ImageResizeGradients.WindowKernel.KEYS_CUBIC, bicubicCoefficient);
                    wW = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inWF, outWF, true,
                            ImageResizeGradients.WindowKernel.KEYS_CUBIC, bicubicCoefficient);
                } else {
                    wH = ImageResizeGradients.bicubicAxisWeights(sameDiff, inHF, outHF, false, coorMode, exclude_outside, bicubicCoefficient);
                    wW = ImageResizeGradients.bicubicAxisWeights(sameDiff, inWF, outWF, false, coorMode, exclude_outside, bicubicCoefficient);
                }
                break;
            case ResizeGaussian:
                wH = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inHF, outHF, antialias, ImageResizeGradients.WindowKernel.GAUSSIAN, 0.0);
                wW = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inWF, outWF, antialias, ImageResizeGradients.WindowKernel.GAUSSIAN, 0.0);
                break;
            case ResizeLanczos3:
                wH = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inHF, outHF, antialias, ImageResizeGradients.WindowKernel.LANCZOS3, 0.0);
                wW = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inWF, outWF, antialias, ImageResizeGradients.WindowKernel.LANCZOS3, 0.0);
                break;
            case ResizeLanczos5:
                wH = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inHF, outHF, antialias, ImageResizeGradients.WindowKernel.LANCZOS5, 0.0);
                wW = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inWF, outWF, antialias, ImageResizeGradients.WindowKernel.LANCZOS5, 0.0);
                break;
            case ResizeMitchellcubic:
                wH = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inHF, outHF, antialias, ImageResizeGradients.WindowKernel.MITCHELL, 0.0);
                wW = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inWF, outWF, antialias, ImageResizeGradients.WindowKernel.MITCHELL, 0.0);
                break;
            default:
                wH = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inHF, outHF, antialias, ImageResizeGradients.WindowKernel.TRIANGLE, 0.0);
                wW = ImageResizeGradients.windowedKernelAxisWeights(sameDiff, inWF, outWF, antialias, ImageResizeGradients.WindowKernel.TRIANGLE, 0.0);
                break;
        }

        SDVariable dIn = ImageResizeGradients.applySeparableWeights(sameDiff, input, gradOut, wH, wW)
                .reshape(sameDiff.shape(arg(0)));
        SDVariable dSize = sameDiff.zerosLike(arg(1));
        return Arrays.asList(dIn, dSize);
    }

}