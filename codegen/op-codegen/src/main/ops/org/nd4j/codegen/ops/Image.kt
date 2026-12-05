/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.codegen.ops

import org.nd4j.codegen.api.AtLeast
import org.nd4j.codegen.api.Language
import org.nd4j.codegen.api.doc.DocScope
import org.nd4j.codegen.dsl.*
import org.nd4j.codegen.api.DataType.*
import org.nd4j.codegen.api.Exactly


fun SDImage() =  Namespace("Image"){
    val namespaceJavaPackage = "org.nd4j.linalg.api.ops.custom"
    // Shared by imageResize and resizeImages so the two Ops generate the exact same
    // org.nd4j.enums.ImageResizeMethod (methodIndex() == native's ImageResizeMethods order:
    // ops/declarable/helpers/image_resize.h, kResizeBilinear=0 ... kResizeMitchellcubic=7).
    val imageResizeMethodPossibleValues = listOf("ResizeBilinear", "ResizeNearest", "ResizeBicubic", "ResizeArea",
            "ResizeGaussian", "ResizeLanczos3", "ResizeLanczos5", "ResizeMitchellcubic")
    val imageResizeMethodDescription = "ResizeBilinear: Bilinear interpolation. If 'antialias' is true, becomes a hat/tent filter function with radius 1 when downsampling.\n" +
            "ResizeLanczos3: Lanczos kernel with radius 3. High-quality practical filter but may have some ringing, especially on synthetic images.\n" +
            "ResizeLanczos5: Lanczos kernel with radius 5. Very-high-quality filter but may have stronger ringing.\n" +
            "ResizeBicubic: Cubic interpolant of Keys. Equivalent to Catmull-Rom kernel. Reasonably good quality and faster than Lanczos3Kernel, particularly when upsampling.\n" +
            "ResizeGaussian: Gaussian kernel with radius 3, sigma = 1.5 / 3.0.\n" +
            "ResizeNearest: Nearest neighbor interpolation. 'antialias' has no effect when used with nearest neighbor interpolation.\n" +
            "ResizeArea: Anti-aliased resampling with area interpolation. 'antialias' has no effect when used with area interpolation; it always anti-aliases.\n" +
            "ResizeMitchellcubic: Mitchell-Netravali Cubic non-interpolating filter. For synthetic images (especially those lacking proper prefiltering), less ringing than Keys cubic kernel but less sharp."
    Op("CropAndResize") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "CropAndResize"
        Input(NUMERIC, "image") { description = "Input image, with shape [batch, height, width, channels]" }
        Input(NUMERIC, "cropBoxes") { description = "Float32 crop, shape [numBoxes, 4] with values in range 0 to 1" }
        Input(NUMERIC, "boxIndices") { description = "Indices: which image (index to dimension 0) the cropBoxes belong to. Rank 1, shape [numBoxes]" }
        Input(INT, "cropOutSize") { description = "Output size for the images - int32, rank 1 with values [outHeight, outWidth]" }
        Arg(NUMERIC, "extrapolationValue") { description = "Used for extrapolation, when applicable. 0.0 should be used for the default"; defaultValue=0.0 }

        Output(NUMERIC, "output"){ description = "Cropped and resized images" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Given an input image and some crop boxes, extract out the image subsets and resize them to the specified size.
            """.trimIndent()
        }
    }

    Op("extractImagePatches") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "ExtractImagePatches"
        Input(NUMERIC, "image") { description = "Input image to extract image patches from - shape [batch, height, width, channels]" }
        Arg(INT, "kSizes") { count = Exactly(2); description = "Kernel size - size of the image patches, [height, width]" }
        Arg(INT, "strides") { count = Exactly(2);description = "Stride in the input dimension for extracting image patches, [stride_height, stride_width]" }
        Arg(INT, "rates") { count = AtLeast(0); description = "Usually [1,1]. Equivalent to dilation rate in dilated convolutions - how far apart the output pixels\n" +
                "                 in the patches should be, in the input. A dilation of [a,b] means every {@code a}th pixel is taken\n" +
                "                 along the height/rows dimension, and every {@code b}th pixel is take along the width/columns dimension" }
        Arg(BOOL, "sameMode") { description = "Padding algorithm. If true: use Same padding" }

        Output(NUMERIC, "output"){ description = "The extracted image patches" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Given an input image, extract out image patches (of size kSizes - h x w) and place them in the depth dimension. 
            """.trimIndent()
        }
    }

    Op("nonMaxSuppression") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "NonMaxSuppression"
        Input(NUMERIC, "boxes") { description = "Might be null. Name for the output variable" }
        Input(NUMERIC, "scores") { description = "vector of shape [num_boxes]" }
        Arg(INT, "maxOutSize") { description = "scalar representing the maximum number of boxes to be selected" }
        Arg(NUMERIC, "iouThreshold") { description = "threshold for deciding whether boxes overlap too much with respect to IOU" }
        Arg(NUMERIC, "scoreThreshold") { description = "threshold for deciding when to remove boxes based on score" }

        Output(NUMERIC, "output"){ description = "vector of shape [M] representing the selected indices from the boxes tensor, where M &lt;= max_output_size" }

        Doc(Language.ANY, DocScope.ALL){
            """
            Greedily selects a subset of bounding boxes in descending order of score
            """.trimIndent()
        }
    }

    Op("adjustContrast") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "AdjustContrast"
        Input(NUMERIC, "in") { description = "images to adjust. 3D shape or higher" }
        Arg(FLOATING_POINT, "factor") { description = "multiplier for adjusting contrast" }

        Output(NUMERIC, "output"){ description = "Contrast-adjusted image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Adjusts contrast of RGB or grayscale images.
            """.trimIndent()
        }
    }

    Op("adjustSaturation") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "AdjustSaturation"
        Input(NUMERIC, "in") { description = "RGB image as 3D array" }
        Arg(FLOATING_POINT, "factor") { description = "factor for saturation" }

        Output(NUMERIC, "output"){ description = "adjusted image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Adjust saturation of RGB images
            """.trimIndent()
        }
    }

    Op("adjustHue") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "AdjustHue"
        Input(NUMERIC, "in") { description = "image as 3D array" }
        Arg(NUMERIC, "delta") { description = "value to add to hue channel" }

        Output(NUMERIC, "output"){ description = "adjusted image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Adjust hue of RGB image 
            """.trimIndent()
        }
    }


    Op("pad") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.transforms"
        javaOpClass = "Pad"
        Input(NUMERIC, "input") { description = "input array" }
        Input(NUMERIC, "padding") { description = "padding input" }
        Arg(ENUM,"Mode") {possibleValues = listOf("CONSTANT", "REFLECT", "SYMMETRIC"); description = "padding mode: CONSTANT, REFLECT, SYMMETRIC"}
        Arg(NUMERIC, "padValue") { description = "The value to pad with" }

        Output(NUMERIC, "output"){ description = "the padded array" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Pads an image according to the given padding type
            """.trimIndent()
        }
    }


    Op("randomCrop") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "RandomCrop"
        Input(NUMERIC, "input") { description = "input array" }
        Input(INT, "shape") { description = "shape for crop" }

        Output(NUMERIC, "output"){ description = "cropped array" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Randomly crops image
            """.trimIndent()
        }
    }

    Op("rgbToHsv") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "RgbToHsv"
        Input(NUMERIC, "input") { description = "3D image" }

        Output(NUMERIC, "output"){ description = "3D image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Converting array from HSV to RGB format
            """.trimIndent()
        }
    }

    Op("hsvToRgb") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "HsvToRgb"
        Input(NUMERIC, "input") { description = "3D image" }

        Output(NUMERIC, "output"){ description = "3D image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Converting image from HSV to RGB format 
            """.trimIndent()
        }
    }

    Op("rgbToYiq") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "RgbToYiq"
        Input(NUMERIC, "input") { description = "3D image" }

        Output(NUMERIC, "output"){ description = "3D image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Converting array from RGB to YIQ format 
            """.trimIndent()
        }
    }

    Op("yiqToRgb") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "YiqToRgb"
        Input(NUMERIC, "input") { description = "3D image" }

        Output(NUMERIC, "output"){ description = "3D image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Converting image from YIQ to RGB format 
            """.trimIndent()
        }
    }

    Op("rgbToYuv") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "RgbToYuv"

        Input(NUMERIC, "input") { description = "3D image" }

        Output(NUMERIC, "output"){ description = "3D image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Converting array from RGB to YUV format 
            """.trimIndent()
        }
    }

    Op("yuvToRgb") {
        javaPackage = namespaceJavaPackage
        javaOpClass = "YuvToRgb"

        Input(NUMERIC, "input") { description = "3D image" }

        Output(NUMERIC, "output"){ description = "3D image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Converting image from YUV to RGB format 
            """.trimIndent()
        }
    }

    Op("imageResize") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "ImageResize"

        Input(NUMERIC, "input") { description = "4D image [NHWC]" }
        Input(INT, "size") { description = "new height and width" }
        Arg(BOOL, "preserveAspectRatio") { description = "Whether to preserve the aspect ratio." +
                " If this is set, then images will be resized to a size that fits in size while preserving the aspect ratio" +
                " of the original image. Scales up the image if size is bigger than the current size of the image. Defaults to False."; defaultValue=false; }
        Arg(BOOL, "antialias") { description = "Whether to use an anti-aliasing filter when downsampling an image"; defaultValue=false;  }
        // methodIndex() is the ordinal, so possibleValues follows native's ImageResizeMethods order
        // (ops/declarable/helpers/image_resize.h: kResizeBilinear=0 ... kResizeMitchellcubic=7).
        Arg(ENUM, "ImageResizeMethod") { enumIndexAccessor = "methodIndex"; possibleValues = imageResizeMethodPossibleValues; description = imageResizeMethodDescription }

        Output(NUMERIC, "output"){ description = "Output image" }

        Doc(Language.ANY, DocScope.ALL){
            """
             Resize images to size using the specified method.
            """.trimIndent()
        }
    }

    Op("resizeBiLinear") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "ResizeBilinear"
        Input(NUMERIC,"input") { description = "4D image"}
        Arg(INT ,"height") { description = "target height for resizing to "}
        Arg(INT ,"width") { description = "target width for resizing to"}
        Arg(BOOL ,"alignCorners") { description = "whether to align corners during resizing. Images are aligned to preserve corners."}
        Arg(BOOL,"halfPixelCenters") { description = "When resizing, assumes pixels are centered at 0.5."}
        Output(NUMERIC, "output"){ description = "Output image" }
        Doc(Language.ANY, DocScope.ALL){
            """
             Resize images to size using the specified method.
            """.trimIndent()
        }
    }

    Op("resizeBiCubic") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "ResizeBicubic"
        Input(NUMERIC,"input") { description = "4D image"}
        Input(INT ,"size") { description = "the target size to resize to "}
        Arg(BOOL ,"alignCorners") { description = "whether to align corners during resizing. Images are aligned to preserve corners."}
        Arg(BOOL,"alignPixelCenters") { description = "When resizing, assumes pixels are centered at 0.5."}
        Output(NUMERIC, "output"){ description = "Output image" }
        Doc(Language.ANY, DocScope.ALL){
            """
             Resize images to size using the specified method.
            """.trimIndent()
        }
    }

    Op("resizeArea") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "ResizeArea"
        Input(NUMERIC,"input") { description = "4D image [NHWC]"}
        Arg(INT ,"height") { description = "target height for resizing to "}
        Arg(INT ,"width") { description = "target width for resizing to"}
        Arg(BOOL ,"alignCorners") { description = "whether to align corners during resizing. Images are aligned to preserve corners."; defaultValue = false }
        Output(NUMERIC, "output"){ description = "Output image (FLOAT32)" }
        Doc(Language.ANY, DocScope.ALL){
            """
             Resize images to height x width by area (box-filter) interpolation.
            """.trimIndent()
        }
    }

    Op("resizeImages") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "ResizeImages"
        Input(NUMERIC, "input") { description = "3D or 4D image [NHWC]" }
        Input(INT, "size") { description = "new height and width" }
        Arg(ENUM, "ImageResizeMethod") { enumIndexAccessor = "methodIndex"; possibleValues = imageResizeMethodPossibleValues; description = imageResizeMethodDescription }
        Arg(BOOL, "alignCorners") { description = "whether to align corners during resizing. Images are aligned to preserve corners."; defaultValue = false }
        Arg(BOOL, "preserveAspectRatio") { description = "Whether to preserve the aspect ratio." +
                " If this is set, then images will be resized to a size that fits in size while preserving the aspect ratio" +
                " of the original image. Scales up the image if size is bigger than the current size of the image. Defaults to False."; defaultValue = false }
        Output(NUMERIC, "output"){ description = "Output image (FLOAT32)" }
        Doc(Language.ANY, DocScope.ALL){
            """
             Resize images to size using the specified method. Only ResizeBilinear, ResizeNearest, ResizeBicubic
             and ResizeArea are supported.
            """.trimIndent()
        }
    }

    Op("affineGrid") {
        javaPackage = "org.nd4j.linalg.api.ops.impl.image"
        javaOpClass = "AffineGrid"
        Input(NUMERIC, "theta") { description = "Affine transformation matrix with shape [N, 2, 3] for 2D or [N, 3, 4] for 3D" }
        Input(INT, "size") { description = "Output size - 1D array specifying [N, H, W] for 2D or [N, D, H, W] for 3D" }
        Arg(BOOL, "alignCorners") { description = "If true, align corners of input and output"; defaultValue = false }

        Output(NUMERIC, "output") { description = "Sampling grid with shape [N, H, W, 2] for 2D or [N, D, H, W, 3] for 3D" }

        Doc(Language.ANY, DocScope.ALL) {
            """
             Generates a 2D or 3D sampling grid from affine transformation matrices.
             Used with grid_sample for spatial transformer networks.
             The grid contains normalized coordinates in range [-1, 1].
            """.trimIndent()
        }
    }

}