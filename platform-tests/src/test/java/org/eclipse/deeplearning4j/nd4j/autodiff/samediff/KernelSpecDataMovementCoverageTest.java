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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.enums.ImageResizeMethod;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

/**
 * KernelSpec DATA_MOVEMENT/NORMALIZATION coverage-gate completion (workers cov-dm-layout,
 * cov-dm-layout-2): one (row, dtype, lane) parity case per row moved from "declares no primitive
 * program" to a real emitted/supplied program. Reuses
 * {@link KernelSpecLaneRowParityTest#primitiveConformanceCases} verbatim -- the same Case
 * construction / lane forcing / admission audit / oracle comparison
 * {@link KernelPrimitiveConformanceTest#spatialTransformAclNnapiCases} already demonstrates as the
 * sanctioned cross-class reuse seam -- rather than any new harness logic. A lane that does not cover
 * a given row surfaces as that method's own named {@code assumeTrue(false, ...)} skip, never a
 * silent pass; "every available lane" per row is therefore enforced by the shared harness, not
 * re-implemented here.
 *
 * <p>Row groups covered, matching the central fixes in RowDispatchSelect.cpp / KernelSpecOpTable.cpp
 * / KernelSpec.h / ResizeTemplates.h / WindowInvocation.h / NormContract.cpp / KernelSpecPilots.cpp:
 * <ul>
 *   <li>Block-rearrange family ({@code EagerMovementContracts.h}'s shared
 *       {@code describeBlockRearrangeContract}): {@code batch_to_space(_nd)},
 *       {@code space_to_batch(_nd)}, {@code depth_to_space}, {@code space_to_depth}. Every dtype
 *       {@code DECLARE_TYPES} allows ({@code ANY}/{@code KDT_COMMON_TYPES}), including BOOL.</li>
 *   <li>Color-space family ({@code RowDispatchSelect.cpp}'s {@code describeColorSpace}, bit-for-bit
 *       native formulas): {@code rgb_to_yuv}, {@code yuv_to_rgb}, {@code rgb_to_yiq},
 *       {@code yiq_to_rgb}, {@code rgb_to_hsv}, {@code hsv_to_rgb} ({@code ALL_FLOATS} only, per each
 *       op's own {@code DECLARE_TYPES} -- narrower than the row's registered
 *       {@code KDT_COMMON_TYPES} default, so only the dtypes native actually accepts are probed
 *       here); {@code rgb_to_grs} ({@code ALL_INTS}+{@code ALL_FLOATS}, no BOOL); {@code adjust_hue},
 *       {@code adjust_saturation} ({@code ANY}, same as the block-rearrange family).</li>
 *   <li>{@code identity_n}: {@code KernelSpec.h}'s variadic-outputs machinery
 *       ({@code withVariadicPassthrough}); {@code ANY} dtype.</li>
 *   <li>{@code resize_bicubic}, {@code resize_images}, {@code image_resize}, {@code crop_and_resize}:
 *       {@code ResizeExpansion::BICUBIC} / {@code KernelSpec::resizeMethodIArgIndex}'s runtime-method
 *       dispatch ({@code WindowInvocation.h}'s {@code describeWindowInvocation},
 *       {@code ResizeTemplates.h}'s {@code resizeMethodToProgramKind}) / {@code describeCropAndResize}'s
 *       dynamic per-call {@code ExprGraph} MAP ({@code KernelSpec.h}'s {@code indexInputs} carve-out
 *       keeps {@code boxIndices} out of {@code PROMOTED}'s "every input is float" check while it
 *       still widens normally); all four registered with {@code KDT_FLOAT_TYPES|KDT_INTEGER_TYPES}
 *       (no BOOL). {@code resize_images}/{@code image_resize}'s registered sample default to method 0
 *       (bilinear) -- {@link #areaResizeMatchesNativeAcrossScales} below covers method 3 (AREA) at
 *       up-scale, down-scale and non-integer scale, which a fixed row sample cannot express.</li>
 *   <li>{@code adjust_contrast}, {@code adjust_contrast_v2}: {@code NormExpansion::ADJUST_CONTRAST}(
 *       {@code _V2}), registered under {@code KernelCategory::NORMALIZATION} in
 *       {@code KernelSpecPilots.cpp} (a REDUCE pass over the non-channel axes -- every axis but the
 *       last for v1, {@code {rank-3,rank-2}} for v2 -- then the epilogue
 *       {@code (x - mean) * factor + mean}, {@code NormContract.cpp}'s {@code adjustContrastProgram});
 *       {@code kFloatTypes} (same as the color-space family's narrowed set).</li>
 * </ul>
 *
 * <p>{@link #gatheredReadRowAdmitted} ({@link #gatheredReadAdmissionCases}) is the hard-admission
 * companion for the INPUT_GATHER (coordinate-remapped) subset of the families above -- the eight
 * rows the KernelSpec catalog consistency gate once flagged DELEGATION_ROW_SAMPLE_UNRESOLVED
 * because their describers' MAP programs were rejected by the shared TRAILING operand-placement
 * check ({@code KernelOperandAlignment::GATHERED} now states their placement): every one of them
 * must reach a real compiled CENTRAL_TYPED_ADMISSION and pass the bit-exact oracle, never a
 * DECLINE or a native SUPPLY, on every KernelExpr lane that maps {@code ExprOp::INPUT_GATHER}.
 */
class KernelSpecDataMovementCoverageTest {

    private static final Set<LaneUnderTest> ALL_LANES = EnumSet.allOf(LaneUnderTest.class);

    /** KDT_COMMON_TYPES (KernelSpec.h): every storage dtype, including BOOL. */
    private static final Set<DataType> ALL_DTYPES = new HashSet<>(Arrays.asList(
            DataType.BOOL, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64));
    /** KDT_FLOAT_TYPES / kFloatTypes: HALF, BFLOAT16, FLOAT32, DOUBLE. */
    private static final Set<DataType> ALL_FLOAT_DTYPES = new HashSet<>(Arrays.asList(
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE));
    /** KDT_FLOAT_TYPES | KDT_INTEGER_TYPES: every float and integer dtype, no BOOL. */
    private static final Set<DataType> FLOAT_AND_INT_DTYPES = new HashSet<>(Arrays.asList(
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64));

    private static Map<String, Set<DataType>> rowsWith(Set<DataType> dtypes, String... rows) {
        Map<String, Set<DataType>> rowDtypes = new HashMap<>();
        for (String row : rows) rowDtypes.put(row, dtypes);
        return rowDtypes;
    }

    static Stream<Object[]> coverageCases() {
        Map<String, Set<DataType>> rowDtypes = new HashMap<>();
        rowDtypes.putAll(rowsWith(ALL_DTYPES,
                // block-rearrange family
                "batch_to_space", "batch_to_space_nd", "space_to_batch", "space_to_batch_nd",
                "depth_to_space", "space_to_depth",
                // variadic outputs
                "identity_n",
                // color-space ops the native op itself declares ANY for
                "adjust_hue", "adjust_saturation"));
        rowDtypes.putAll(rowsWith(ALL_FLOAT_DTYPES,
                // color-space ops narrowed to ALL_FLOATS by their own DECLARE_TYPES
                "rgb_to_yuv", "yuv_to_rgb", "rgb_to_yiq", "yiq_to_rgb", "rgb_to_hsv", "hsv_to_rgb",
                // NORMALIZATION: reduce-then-epilogue
                "adjust_contrast", "adjust_contrast_v2"));
        rowDtypes.putAll(rowsWith(FLOAT_AND_INT_DTYPES,
                // rgb_to_grs allows ALL_INTS+ALL_FLOATS (no BOOL); the resize/crop family is
                // registered with the same KDT_FLOAT_TYPES|KDT_INTEGER_TYPES mask
                "rgb_to_grs", "resize_bicubic", "resize_images", "image_resize", "crop_and_resize"));
        return KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, ALL_LANES);
    }

    /**
     * Each row above is asserted admitted (CENTRAL_TYPED_ADMISSION or SUPPLY) on every lane that
     * covers it, and numerically matched bit-exact against the native eager reference -- the same
     * raw-bit equality every non-MATMUL-category row is held to by
     * {@link KernelSpecLaneRowParityTest#laneRowParity}. A lane that does not cover a given row
     * resolves to a named, explained skip rather than a silent pass or a hard failure.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("coverageCases")
    @Tag("fast")
    void dataMovementRowAdmitted(String label, Runnable parity) {
        parity.run();
    }

    // ---- AREA (image_resize.h's ImageResizeMethods::kResizeArea = 3): resize_images / image_resize ----
    //
    // resize_images'/image_resize's registered KernelSpec sample defaults the method iArg to
    // bilinear (both default to 0 when their own iArgs stack does not reach that ordinal), so
    // coverageCases() above -- built from the registered sample alone -- can only ever prove the
    // runtime-method DISPATCH fix (every row reaches WindowInvocation.h regardless of which method
    // it resolves to), never AREA itself: ResizeTemplates.h's emitAreaStage, the describe-time
    // ceil(scale)+1 tap bound and masked tail, and ResizeProgram::rejection()'s area()-is-always-
    // FLOAT32 rule (area's own rule, split out this round from bilinear/bicubic's DOUBLE-for-DOUBLE
    // one, which rejected every real AREA call: resizeArea<T> (cpu/image_resize.cpp) and
    // image_resize's own DECLARE_SHAPE_FN both hardcode FLOAT32 output regardless of input dtype).
    // primitiveConformanceCases' one-sample-per-row contract cannot express a second, AREA-method
    // call for the same row, so this runs both ops directly through SameDiff (DSP enabled, the
    // project default) at an integer down-scale, an integer up-scale and a non-integer-scale
    // configuration, and checks the result against an independent Java reference reproducing
    // resizeAreaAxisSpan/resizeAreaSpanWeight/computePatchSum's exact association (floor/ceil span,
    // FLOAT32 accumulation, one final 1/(heightScale*widthScale) multiply) -- the same algorithm
    // ResizeAreaOutputViewTest#areaReference and ImageResizeParityTest already verify natively;
    // this instead proves the KernelSpec/DSP-compiled path agrees with it.
    //
    // image_resize is reached through the generated SDImage#imageResize with
    // ImageResizeMethod.ResizeArea, whose methodIndex() follows native's ImageResizeMethods order
    // (image_resize.h). resize_images takes its method as iArgs[2] next to the output size.

    /** floor(x*2000-1000)/8: exact in FLOAT32, the same value recipe ResizeAreaOutputViewTest#data
     *  uses so no rounding ambiguity enters the comparison below through the input itself. */
    private static INDArray areaTestImage(Random random, long batch, long height, long width, long channels) {
        int n = (int) (batch * height * width * channels);
        double[] values = new double[n];
        for (int i = 0; i < n; i++) values[i] = Math.floor(random.nextDouble() * 2000 - 1000) / 8;
        return Nd4j.createFromArray(values).reshape(batch, height, width, channels).castTo(DataType.FLOAT);
    }

    /** resizeAreaSpanWeight (image_resize.h): the overlap weight of input position i within
     *  [coordStart, coordEnd), in the same FLOAT32 precision native's own scale/coordStart/coordEnd
     *  locals use. */
    private static float areaSpanWeight(long i, float scale, float coordStart, float coordEnd) {
        if (i < coordStart) return (i + 1 > coordEnd) ? scale : (i + 1 - coordStart);
        return (i + 1 > coordEnd) ? (coordEnd - i) : 1.0f;
    }

    private static long areaBound(long v, long limit) {
        return Math.min(limit - 1, Math.max(0, v));
    }

    /** Independent reference for resizeArea<T>/resizeAreaFunctor (cpu/image_resize.cpp,
     *  computePatchSum): a separable box filter, FLOAT32 throughout, one final
     *  1/(heightScale*widthScale) multiply -- the same association emitAreaStage (ResizeTemplates.h)
     *  reproduces as a describe-time-bounded, masked-tail WINDOW program. */
    private static INDArray areaReference(INDArray imageNHWC, int outHeight, int outWidth) {
        long batch = imageNHWC.size(0);
        long inHeight = imageNHWC.size(1);
        long inWidth = imageNHWC.size(2);
        long channels = imageNHWC.size(3);
        float heightScale = (float) inHeight / (float) outHeight;
        float widthScale = (float) inWidth / (float) outWidth;
        float normalizer = 1.0f / (heightScale * widthScale);
        INDArray in = imageNHWC.castTo(DataType.FLOAT);
        INDArray out = Nd4j.create(DataType.FLOAT, batch, outHeight, outWidth, channels);
        for (int y = 0; y < outHeight; y++) {
            float inY = y * heightScale;
            float inY1 = (y + 1) * heightScale;
            long yStart = (long) Math.floor(inY);
            long yEnd = (long) Math.ceil(inY1);
            for (int x = 0; x < outWidth; x++) {
                float inX = x * widthScale;
                float inX1 = (x + 1) * widthScale;
                long xStart = (long) Math.floor(inX);
                long xEnd = (long) Math.ceil(inX1);
                for (long b = 0; b < batch; b++) {
                    for (long c = 0; c < channels; c++) {
                        float sum = 0f;
                        for (long iy = yStart; iy < yEnd; iy++) {
                            float yWeight = areaSpanWeight(iy, heightScale, inY, inY1);
                            long row = areaBound(iy, inHeight);
                            float rowSum = 0f;
                            for (long ix = xStart; ix < xEnd; ix++) {
                                float xWeight = areaSpanWeight(ix, widthScale, inX, inX1);
                                long col = areaBound(ix, inWidth);
                                rowSum += in.getFloat(b, row, col, c) * xWeight;
                            }
                            sum += rowSum * yWeight;
                        }
                        out.putScalar(new long[] {b, y, x, c}, sum * normalizer);
                    }
                }
            }
        }
        return out;
    }

    private static DynamicCustomOp areaOpReturningFloat(String opName, SameDiff sd, SDVariable... inputs) {
        return new DynamicCustomOp(opName, sd, inputs, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(DataType.FLOAT);
            }
        };
    }

    /** image_resize [image, size] with method AREA through the generated SDImage#imageResize. */
    private static INDArray runImageResizeArea(INDArray image, int outHeight, int outWidth) {
        SameDiff sd = SameDiff.create();
        SDVariable imageVar = sd.var("image", image);
        SDVariable sizeVar = sd.constant("size", Nd4j.createFromArray(new int[] {outHeight, outWidth}));
        return sd.image().imageResize(imageVar, sizeVar, false, false, ImageResizeMethod.ResizeArea).eval();
    }

    /** resize_images [image] (no size tensor) with iArgs {height, width, method=AREA} --
     *  resize_images.cpp:55-63 reads method from iArgs[2] only when block.numI() == 3. */
    private static INDArray runResizeImagesArea(INDArray image, int outHeight, int outWidth) {
        SameDiff sd = SameDiff.create();
        SDVariable imageVar = sd.var("image", image);
        DynamicCustomOp op = areaOpReturningFloat("resize_images", sd, imageVar);
        op.addIArgument(outHeight, outWidth, ImageResizeMethod.ResizeArea.methodIndex());
        return op.outputVariable().eval();
    }

    /** The reference reproduces native's FLOAT32 association exactly, so the comparison is bit-exact
     *  (ADR-0184 decision 5): no epsilon stands between the compiled path and the reference. */
    private static void assertAreaClose(INDArray expected, INDArray actual, String what) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    @Test
    @Tag("fast")
    void areaResizeMatchesNativeAcrossScales() {
        Random random = new Random(1234567L);
        long batch = 2;
        long channels = 2;
        // {inHeight, inWidth, outHeight, outWidth}: integer down-scale (2.0/2.0), integer up-scale
        // (0.5/0.5), non-integer scale (7/3, 5/4).
        int[][] configs = {{8, 6, 4, 3}, {3, 4, 6, 8}, {7, 5, 3, 4}};
        for (int[] config : configs) {
            int inHeight = config[0], inWidth = config[1], outHeight = config[2], outWidth = config[3];
            String what = inHeight + "x" + inWidth + " -> " + outHeight + "x" + outWidth;
            INDArray image = areaTestImage(random, batch, inHeight, inWidth, channels);
            INDArray expected = areaReference(image, outHeight, outWidth);

            INDArray viaImageResize = runImageResizeArea(image, outHeight, outWidth);
            Assertions.assertEquals(DataType.FLOAT, viaImageResize.dataType(), "image_resize AREA output dtype");
            assertAreaClose(expected, viaImageResize, "image_resize AREA " + what);

            INDArray viaResizeImages = runResizeImagesArea(image, outHeight, outWidth);
            Assertions.assertEquals(DataType.FLOAT, viaResizeImages.dataType(), "resize_images AREA output dtype");
            assertAreaClose(expected, viaResizeImages, "resize_images AREA " + what);
        }
    }

    // ---- image_resize's own argument contract (ADR-0134) on the reference lane ----
    //
    // image_resize's registered sample is one bilinear call, but the op's own contract
    // (image_resize.cpp: bArg1 antialias, bArg2 exclude_outside, iArg0 method, iArg1 coordinate
    // mode, iArg2 nearest mode with exactly three iArgs, tArg0 the cubic coefficient) routes every
    // call through resizeFunctor to a different kernel: the image_resize_v2 span gather for
    // bilinear/antialiased bicubic/Mitchell (+0.0-seeded accumulators that still read the
    // zero-weight padding taps), the 16-tap bicubic for plain bicubic under any coordinate mode,
    // the nearest index rules, and the area box filter. Each valid call below runs natively
    // (platform helpers off) and on the backend-free reference lane, which interprets the central
    // window program describeImageResize (WindowInvocation.h) builds for exactly that call. An
    // admitted call must equal native bit for bit -- signed zeros and the NaN a padding tap makes
    // of an infinite pixel included. The only calls the central program may decline are the
    // Gaussian/Lanczos spans, whose weights are host sin/exp values (ResizeProgram::rejection).

    private static final int COORD_ASYMMETRIC = 0;
    private static final int COORD_HALF_PIXEL = 1;
    private static final int COORD_HALF_PIXEL_NN = 2;
    private static final String[] NEAREST_MODES = {"FLOOR", "ROUND_PREFER_FLOOR", "ROUND_PREFER_CEIL", "CEIL"};
    private static final String[] COORD_MODES = {"ASYMMETRIC", "HALF_PIXEL", "HALF_PIXEL_NN"};
    private static final Set<ImageResizeMethod> LIBM_SPAN_METHODS = EnumSet.of(
            ImageResizeMethod.ResizeGaussian, ImageResizeMethod.ResizeLanczos3, ImageResizeMethod.ResizeLanczos5);

    /** One image_resize call: its iArgs, antialias/exclude_outside bArgs and optional coefficient tArg. */
    private static final class ImageResizeCall {
        final ImageResizeMethod method;
        final long[] iArgs;
        final boolean antialias;
        final boolean excludeOutside;
        final Double coefficient;

        ImageResizeCall(ImageResizeMethod method, long[] iArgs, boolean antialias, boolean excludeOutside,
                        Double coefficient) {
            this.method = method;
            this.iArgs = iArgs;
            this.antialias = antialias;
            this.excludeOutside = excludeOutside;
            this.coefficient = coefficient;
        }

        String label() {
            StringBuilder s = new StringBuilder(method.name());
            if (iArgs.length >= 2) s.append('/').append(COORD_MODES[(int) iArgs[1]]);
            if (iArgs.length == 3) s.append('/').append(NEAREST_MODES[(int) iArgs[2]]);
            if (antialias) s.append("/antialias");
            if (!excludeOutside) s.append("/includeOutside");
            if (coefficient != null) s.append("/coef=").append(coefficient);
            return s.toString();
        }
    }

    /** Every call image_resize.cpp accepts, per method: the REQUIRE_TRUEs admit any coordinate mode
     *  for nearest and plain bicubic, and HALF_PIXEL with exclude_outside for every other method and
     *  for antialiased bicubic. */
    private static List<ImageResizeCall> imageResizeCalls() {
        List<ImageResizeCall> calls = new ArrayList<>();
        for (ImageResizeMethod method : ImageResizeMethod.values()) {
            long m = method.methodIndex();
            if (method == ImageResizeMethod.ResizeNearest) {
                // No mode iArg: image_resize keeps HALF_PIXEL_NN with FLOOR.
                calls.add(new ImageResizeCall(method, new long[] {m}, false, true, null));
                for (int coord = COORD_ASYMMETRIC; coord <= COORD_HALF_PIXEL_NN; coord++)
                    for (int nearest = 0; nearest < NEAREST_MODES.length; nearest++)
                        calls.add(new ImageResizeCall(method, new long[] {m, coord, nearest}, false, true, null));
            } else if (method == ImageResizeMethod.ResizeBicubic) {
                for (Double coefficient : Arrays.asList(null, -0.75)) {
                    for (int coord = COORD_ASYMMETRIC; coord <= COORD_HALF_PIXEL_NN; coord++)
                        for (boolean exclude : new boolean[] {true, false})
                            calls.add(new ImageResizeCall(method, new long[] {m, coord}, false, exclude, coefficient));
                    calls.add(new ImageResizeCall(method, new long[] {m, COORD_HALF_PIXEL}, true, true, coefficient));
                }
            } else {
                for (boolean antialias : new boolean[] {false, true})
                    calls.add(new ImageResizeCall(method, new long[] {m, COORD_HALF_PIXEL}, antialias, true, null));
            }
        }
        return calls;
    }

    /** NHWC [2, h, w, 3]: floor(x*2000-1000)/8 (exact in HALF and wider) for floating images,
     *  floor(x*200-100) for integer ones. Batch 1 of a floating image carries +Inf and -Inf pixels,
     *  so every tap a kernel reads -- zero-weight padding included -- shows in the output. */
    private static INDArray imageResizeTestImage(Random random, DataType dtype, int height, int width) {
        long batch = 2, channels = 3;
        int n = (int) (batch * height * width * channels);
        double[] values = new double[n];
        for (int i = 0; i < n; i++)
            values[i] = dtype.isFPType() ? Math.floor(random.nextDouble() * 2000 - 1000) / 8
                    : Math.floor(random.nextDouble() * 200 - 100);
        INDArray image = Nd4j.createFromArray(values).reshape(batch, height, width, channels).castTo(dtype);
        if (dtype.isFPType()) {
            image.putScalar(new long[] {1, 0, 0, 0}, Double.POSITIVE_INFINITY);
            image.putScalar(new long[] {1, height - 1, width - 1, 2}, Double.NEGATIVE_INFINITY);
        }
        return image;
    }

    private static DynamicCustomOp imageResizeOp(INDArray image, int outHeight, int outWidth, ImageResizeCall call) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("image_resize")
                .addInputs(image, Nd4j.createFromArray(outHeight, outWidth))
                .addIntegerArguments(call.iArgs)
                // bArg0 preserveAspectRatio (shape function only), bArg1 antialias, bArg2 exclude_outside.
                .addBooleanArguments(false, call.antialias, call.excludeOutside);
        if (call.coefficient != null) builder.addFloatingPointArguments(call.coefficient);
        return builder.build();
    }

    static Stream<Arguments> imageResizeContractCases() {
        // {inHeight, inWidth, outHeight, outWidth}: up-scale, down-scale, mixed non-integer scales.
        int[][] configs = {{4, 5, 7, 9}, {9, 7, 4, 3}, {6, 6, 4, 9}};
        List<Arguments> cases = new ArrayList<>();
        for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.INT32))
            for (int[] config : configs)
                for (ImageResizeCall call : imageResizeCalls())
                    cases.add(Arguments.of(dtype + "/" + config[0] + "x" + config[1] + "->" + config[2] + "x"
                            + config[3] + "/" + call.label(), dtype, config, call));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("imageResizeContractCases")
    @Tag("fast")
    void imageResizeCentralProgramMatchesNative(String label, DataType dtype, int[] config, ImageResizeCall call) {
        INDArray image = imageResizeTestImage(new Random(label.hashCode()), dtype, config[0], config[1]);

        INDArray expected;
        boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            expected = Nd4j.exec(imageResizeOp(image, config[2], config[3], call))[0];
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }

        DynamicCustomOp op = imageResizeOp(image, config[2], config[3], call);
        OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
        String verdict;
        INDArray actual;
        try {
            verdict = Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer());
            actual = verdict.isEmpty() ? context.getOutputArrays().get(0).dup() : null;
        } finally {
            try {
                context.close();
            } catch (Exception e) {
                throw new RuntimeException(label + ": failed to close reference-lane OpContext", e);
            }
        }

        if (LIBM_SPAN_METHODS.contains(call.method)) {
            Assertions.assertTrue(verdict.startsWith("REFERENCE_DECLINES:") && verdict.contains("libm"),
                    label + ": a Gaussian/Lanczos span must decline for its host sin/exp weights, got '" + verdict + "'");
            return;
        }
        Assertions.assertEquals("", verdict, label + ": the central program must take this image_resize call");
        Assertions.assertEquals(expected.dataType(), actual.dataType(), label + ": output dtype");
        Assertions.assertArrayEquals(expected.shape(), actual.shape(), label + ": output shape");
        double[] exp = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        double[] act = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (int i = 0; i < exp.length; i++) {
            if (Double.doubleToLongBits(exp[i]) != Double.doubleToLongBits(act[i]))
                Assertions.fail(label + ": element " + i + " is " + act[i] + ", native " + exp[i]);
        }
    }

    /**
     * Worker cov-dm-cache-2: three new DATA_MOVEMENT admissions the predecessor worker
     * (cov-dm-cache, {@code .kompile/worker-reports/cov-dm-cache.md}) declined as "architectural,
     * out of scope" and this round implements instead.
     * <ul>
     *   <li>{@code kv_scatter_dynamic} ({@code kv_scatter.cpp:146}, {@code KvCacheStageHooks.h}'s
     *       {@code KV_SCATTER_DYNAMIC} family): writes a {@code setInPlaceWrittenInputs}-marked
     *       INPUT, not the declared status output, via the new generic
     *       {@code DispatchIO::writeInput} / {@code LaneInputWrite<Lane>} capability
     *       ({@code RowDispatch.h}). The row's own registered sample
     *       ({@code KernelSpecOpTable.cpp}) was switched from the predecessor's trivial
     *       advance-mode/position-0 probe to mode 0 (scatter), seqLen 4, position 2: position is
     *       a runtime TENSOR read ({@code INPUT_GATHER}), never a baked iArg, and a position of
     *       exactly 0 cannot distinguish a correct runtime read from an accidentally-hardcoded
     *       one. The status output itself is a bit-reinterpreted (BITCAST) FLOAT32 encoding of an
     *       INT32 record ({@code KvCachePositionTemplates.h}'s status-word layout), so this case
     *       also proves {@code ExprOp::BITCAST} end to end.</li>
     *   <li>{@code vision_embedding_merge} ({@code fused_llm_ops.cpp:691-707},
     *       {@code VisionEmbeddingMergeStageHooks.h}): {@code out[b,s,:] = vision[b,count(s),:]}
     *       when {@code tokenIds[b,s]==target}, else {@code text[b,s,:]}; {@code count(s)} is the
     *       exclusive prefix count of matches before {@code s}, computed by one BOUNDED_LOOP
     *       stage (not the two-stage SCAN/Kogge-Stone reuse the task description suggested --
     *       see the report's Design decisions section for why). The row's registered sample
     *       (seqLen 4, 2 vision tokens, tokenIds pinned to {@code {7,3,7,7}} against target 7,
     *       both pinned in {@code KernelSpecOpTable.cpp} rather than left to the generic filler)
     *       carries every count(s) regime in one tensor: s=0 matches at count(s)==0 (vision row
     *       0); s=1 does not match at all (text, independent of any count); s=2 matches at
     *       count(s)==1 (vision row 1, the last vision token); s=3 matches too, but count(s)==2
     *       equals visionTokens, so native's own in-bounds fallback applies (text, not an error)
     *       -- the program must reproduce that fallback, not just the two in-range matches.</li>
     *   <li>Group B whole-space SCATTER on MLX ({@code IndexedWriteStageHooks.h}'s
     *       {@code LaneWholeSpaceScatter<Lane>} branch, {@code MlxKernelExprLane.cpp}): REPLACE
     *       ({@code scatter_upd}), ADD ({@code scatter_add}), MUL ({@code scatter_mul}) and MAX/MIN
     *       ({@code scatter_max}/{@code scatter_min}) admit via {@code mx::scatter}/{@code
     *       scatter_add}/{@code scatter_prod}/{@code scatter_max}/{@code scatter_min}; SUB
     *       ({@code scatter_sub}) admits too, reduced to {@code scatter_add} on negated updates
     *       (exact in IEEE-754, no rounding). {@code scatter_div} and the full-coordinate-tuple
     *       family ({@code scatter_nd}, {@code scatter_nd_update}, indexDepth 1) are asserted as
     *       NAMED DECLINES with their reasons -- "no primitive"/"not IEEE-identical" for DIV, "not
     *       wired" for the ND family -- which {@code primitiveConformanceCases} turns into a
     *       real, explained {@code assumeTrue(false, ...)} skip, not a silent gap. {@code
     *       get_rows_bp} (axis 0, indexDepth 0, ADD, zero-seeded base) now also admits on MLX,
     *       previously declining outright before this worker's whole-space branch existed.</li>
     *   <li>Group B whole-space SCATTER on OpenVINO ({@code IndexedWriteStageHooks.h}'s
     *       {@code LaneWholeSpaceScatter<Lane>} branch, {@code OpenVinoKernelExprLane.cpp}): the
     *       same REPLACE/ADD/SUB/MUL/MAX/MIN set admits via {@code ov::op::v12::ScatterElementsUpdate}
     *       and its {@code Reduction} enum ({@code NONE}/{@code SUM}/{@code PROD}/{@code MAX}/
     *       {@code MIN}, {@code use_init_val=true}), with the row-index list reshaped to
     *       {@code [N,1,1,...]} and broadcast to {@code updates}' own shape first --
     *       {@code ScatterElementsUpdate} is strictly per-element (its shape-inference requires
     *       {@code indices} and {@code updates} to share one shape), while native's scatter_* ops
     *       name whole rows/slices via a flat {@code [N]} index list, so the broadcast is the
     *       reconciliation between the two contracts, not an approximation. {@code scatter_div}
     *       and the full-coordinate-tuple family are declined the same way, with OpenVINO-specific
     *       reasons ({@code Reduction} has no DIV; the family needs {@code ScatterNDUpdate}, not
     *       wired here).</li>
     * </ul>
     *
     * <p>Duplicate-index accumulation order for the admitted monoids is exercised directly by
     * {@link #duplicateIndexScatterCases}: every case is built through
     * {@link KernelSpecLaneRowParityTest#primitiveConformanceCases} unmodified and its
     * {@code Runnable} is wrapped in
     * {@link KernelSpecLaneRowParityTest#armScatterIndexOverride(boolean, int)} /
     * {@link KernelSpecLaneRowParityTest#disarmScatterIndexOverride()}, which
     * {@code operandFor}'s own scatter_nd / scatter_nd_update / generic {@code indexMovement}
     * branches consult when they build the row's index operand. Under the override, row 1's index
     * (or coordinate tuple) is forced equal to row 0's -- colliding two update rows onto one
     * destination instead of the unique ascending permutation ({@code r % ROWS}, which is just
     * {@code r} for {@code r < ROWS}) those branches build by default -- and the scatter_nd /
     * scatter_nd_update cases can additionally arm a full coordinate-tuple depth of 2 against the
     * harness's [ROWS, COLS] base. The default state (duplicate=false, depth=-1) reproduces every
     * existing branch's behavior exactly, so one case-construction machinery serves both operand
     * shapes. The collision exercises {@code
     * libnd4j/include/ops/declarable/helpers/cpu/scatter.cpp}'s documented contract (ADR
     * 0128: ascending index order, folded directly in storage type -- widened to {@code
     * simdOps::AggregateType} only for Add/Subtract, which is the identity for every dtype this
     * suite probes except HALF/BFLOAT16). That contract was read side by side with MLX's own CPU
     * backend ({@code
     * mlx/backend/cpu/indexing.cpp}'s {@code scatter<InT,IdxT,OpT>}: the same ascending-order loop,
     * applying every op directly to storage, every step), and separately with OpenVINO's own
     * reference kernel ({@code openvino/reference/scatter_elements_update.hpp}'s
     * {@code scatter_elem_update_with_reduction}): it builds its (index, output-position) pair list
     * by a row-major walk of the broadcasted indices/updates shape -- row 0..N-1 ascending, every
     * element of a row before the next row -- then folds in that same order, which is ADR-0128's
     * required order exactly. Both vendor primitives decline for HALF/BFLOAT16 specifically where
     * that comparison does not hold ({@code wholeSpaceScatterWidensAccumulator}, defined once per
     * lane file). Likewise, true
     * multi-step kv_scatter_dynamic decode (the plan cache replaying the SAME compiled plan across
     * several position values without recompiling) is a CUDA-graph-replay property this one-shot
     * admission-and-parity harness cannot express by construction -- every row in this class is
     * exactly one native call compared against exactly one lane emission; that property belongs to
     * (and is covered by) the DSP regression gate's {@code DspConcurrentPlanSharingTest} /
     * {@code DspCompositeReplayTest} classes AGENTS.md already mandates for any DSP-touching
     * change, not a new per-row harness here.
     */
    static Stream<Object[]> newAdmissionCases() {
        Map<String, Set<DataType>> rowDtypes = rowsWith(ALL_FLOAT_DTYPES,
                "kv_scatter_dynamic", "vision_embedding_merge",
                "scatter_upd", "scatter_add", "scatter_sub", "scatter_mul", "scatter_max", "scatter_min",
                "scatter_div", "scatter_nd", "scatter_nd_update", "get_rows_bp");
        // Every lane: the rows' admission contract is lane-independent, and a lane this artifact
        // does not register has no census cell (casesOrLanesAbsent).
        Set<LaneUnderTest> lanes = new TreeSet<>(ALL_LANES);
        List<Object[]> cases = new ArrayList<>();
        KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, lanes).forEach(cases::add);
        return KernelSpecLaneRowParityTest.casesOrLanesAbsent(cases, lanes, "newAdmissionCases");
    }

    /**
     * Same contract as {@link #dataMovementRowAdmitted}: admitted (CENTRAL_TYPED_ADMISSION or
     * SUPPLY) rows run the full bit-exact {@link KernelSpecLaneRowParityTest#laneRowParity}
     * assertion; a row/lane combination this round declines (scatter_div, scatter_nd,
     * scatter_nd_update on MLX; every row on a lane this worker did not touch) resolves to a
     * named, explained skip instead of a silent pass.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("newAdmissionCases")
    @Tag("fast")
    void newAdmissionRowAdmitted(String label, Runnable parity) {
        parity.run();
    }

    /**
     * The same {@link KernelSpecLaneRowParityTest#primitiveConformanceCases} parity contract as
     * {@link #newAdmissionRowAdmitted}, with each case's {@code Runnable} wrapped in
     * {@link KernelSpecLaneRowParityTest#armScatterIndexOverride(boolean, int)} /
     * {@link KernelSpecLaneRowParityTest#disarmScatterIndexOverride()} so the row's index operand
     * carries a colliding (duplicate-destination) index: {@code {scatter_add, scatter_sub}} x
     * {@code {HALF, BFLOAT16}} at the default single-axis depth and {@code {scatter_nd,
     * scatter_nd_update}} x {@code {FLOAT, HALF}} at index-tuple depths 1 and 2 (depth 2 is the
     * full coordinate tuple), on every lane. The duplicate variant drives two update rows
     * onto one destination so the fold order is checked against native's ascending-index contract,
     * and the depth-2 variant exercises the full-tuple shape coupling; a declined row/lane
     * combination still resolves to the shared harness's named, explained skip.
     */
    static Stream<Object[]> duplicateIndexScatterCases() {
        Map<String, Set<DataType>> rowDtypes = new HashMap<>();
        rowDtypes.putAll(rowsWith(EnumSet.of(DataType.HALF, DataType.BFLOAT16),
                "scatter_add", "scatter_sub"));
        rowDtypes.putAll(rowsWith(EnumSet.of(DataType.FLOAT, DataType.HALF),
                "scatter_nd", "scatter_nd_update"));
        // ADR-0128's ascending-index fold order binds every lane, as outOfRangeIndexScatterCases
        // already checks with out-of-range rows.
        Set<LaneUnderTest> lanes = new TreeSet<>(ALL_LANES);
        List<Object[]> cases = new ArrayList<>();
        KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, lanes).forEach(parity -> {
            String base = (String) parity[0];
            Runnable delegate = (Runnable) parity[1];
            // scatter_nd / scatter_nd_update sweep the coordinate-tuple depth (1 and 2); the
            // single-axis rows keep the default depth (-1, operandFor's own 1).
            int[] depths = base.contains("scatter_nd") ? new int[] {1, 2} : new int[] {-1};
            for (int depth : depths) {
                for (boolean duplicate : new boolean[] {false, true}) {
                    String label = base + "/duplicate=" + duplicate + "/depth=" + depth;
                    cases.add(new Object[] {label, (Runnable) () -> {
                        KernelSpecLaneRowParityTest.armScatterIndexOverride(duplicate, depth);
                        try {
                            delegate.run();
                        } finally {
                            KernelSpecLaneRowParityTest.disarmScatterIndexOverride();
                        }
                    }});
                }
            }
        });
        return KernelSpecLaneRowParityTest.casesOrLanesAbsent(cases, lanes, "duplicateIndexScatterCases");
    }

    /**
     * Same contract as {@link #newAdmissionRowAdmitted}: each label names its
     * lane/row/dtype/duplicate/depth combination; admitted rows run the full bit-exact parity
     * assertion against a colliding index operand, and a declined combination resolves to the
     * shared harness's named skip instead of a silent pass.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("duplicateIndexScatterCases")
    @Tag("fast")
    void duplicateIndexScatterAdmitted(String label, Runnable parity) {
        parity.run();
    }

    /**
     * Every scatter row with index rows that name no slice of the output (ADR 0128, "Out-of-range and
     * empty indices": an unvalidated index outside the output is skipped), on every lane, through the
     * same {@link KernelSpecLaneRowParityTest#primitiveConformanceCases} parity contract as
     * {@link #duplicateIndexScatterAdmitted}. The index operand is INT64 and holds 2^32 + 1, -1 and
     * the first slice past the end ({@code KernelCatalogConstruction.scatterIndexRow}): a lane that
     * range-tests a narrowed index, wraps a negative one, or hands the index to a vendor scatter
     * unfiltered differs from native in the slices those rows would reach, or fails. The tuple rows
     * run at coordinate depths 1 and 2, and each case also runs with a repeated destination among
     * its in-range rows.
     */
    static Stream<Object[]> outOfRangeIndexScatterCases() {
        Map<String, Set<DataType>> rowDtypes = rowsWith(EnumSet.of(DataType.FLOAT, DataType.HALF, DataType.INT),
                "scatter_upd", "scatter_add", "scatter_sub", "scatter_mul", "scatter_div", "scatter_max",
                "scatter_min", "scatter_nd", "scatter_nd_add", "scatter_nd_sub", "scatter_nd_update");
        Set<LaneUnderTest> lanes = new TreeSet<>(EnumSet.allOf(LaneUnderTest.class));
        List<Object[]> cases = new ArrayList<>();
        KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, lanes).forEach(parity -> {
            String base = (String) parity[0];
            Runnable delegate = (Runnable) parity[1];
            int[] depths = base.contains("scatter_nd") ? new int[] {1, 2} : new int[] {-1};
            for (int depth : depths) {
                for (boolean duplicate : new boolean[] {false, true}) {
                    String label = base + "/outOfRange/duplicate=" + duplicate + "/depth=" + depth;
                    cases.add(new Object[] {label, (Runnable) () -> {
                        KernelSpecLaneRowParityTest.armScatterIndexOverride(duplicate, depth, true);
                        try {
                            delegate.run();
                        } finally {
                            KernelSpecLaneRowParityTest.disarmScatterIndexOverride();
                        }
                    }});
                }
            }
        });
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("outOfRangeIndexScatterCases")
    @Tag("fast")
    void outOfRangeIndexScatterSkipsLikeNative(String label, Runnable parity) {
        parity.run();
    }

    /**
     * Scatter calls whose index operand is stored in 32 bits or fewer. The catalog's sample call
     * holds an INT64 index (scatter_nd's an INT32 one), so the shared parity cases above make no
     * call with an unsigned or a 16- or 8-bit index. The program compares every index in INT64
     * whatever its storage, so a lane takes these calls as it takes the catalog's.
     */
    static Stream<Arguments> narrowIndexScatterCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (String op : Arrays.asList("scatter_upd", "scatter_add", "scatter_sub", "scatter_mul", "scatter_div",
                    "scatter_max", "scatter_min", "scatter_nd_add", "scatter_nd_sub", "scatter_nd_update"))
                for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.INT))
                    for (DataType indexType : Arrays.asList(DataType.INT, DataType.UINT32, DataType.SHORT,
                            DataType.UBYTE))
                        cases.add(Arguments.of(lane, op, dtype, indexType));
        return cases.stream();
    }

    /**
     * Every execution is compared with the native op on every stored byte. A lane whose coverage
     * verdict for the row is its own compiled emission must have compiled the op; one that supplies
     * the row runs it as a native region of its plan, and a lane that declines the row is no case.
     * Index rows 0 and 1 name slice 0, so two update rows fold onto one destination
     * in row order; row 2 holds the index type's largest signed value and row 3 the first slice past
     * the end or, where the type has one, -1: neither names a slice and the op skips both (ADR 0128).
     * A floating maximum or minimum also folds a NaN update, which the op takes over the value held.
     */
    @ParameterizedTest(name = "{0}/{1}/{2}/index={3}")
    @MethodSource("narrowIndexScatterCases")
    @Tag("fast")
    void narrowIndexScatterCompilesAndMatchesNative(LaneUnderTest lane, String op, DataType dtype,
                                                    DataType indexType) {
        lane.requireRunnable();
        String context = lane + "/" + op + "/" + dtype + "/index=" + indexType;
        String verdict = lane.coverageVerdict(op, dtype);
        boolean compiles = "CENTRAL_TYPED_ADMISSION".equals(verdict);
        Assumptions.assumeTrue(compiles || "SUPPLY".equals(verdict), context
                + ": the lane does not take this row, the native op runs it (" + lane.coverageCause(op, dtype) + ")");
        boolean tuple = op.startsWith("scatter_nd");
        int rows = 4;
        int cols = 6;
        long largest = (1L << (8 * indexType.width() - 1)) - 1;
        long[] indexShape = tuple ? new long[] {rows, 2} : new long[] {rows};
        long[] updateShape = tuple ? new long[] {rows} : new long[] {rows, cols};
        Runnable restoreEnvironment = lane.applyEnvironment();
        DspDiagnostics.clear();
        LaneUnderTest.LanePin pin = null;
        try (DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY);
             SameDiff sd = SameDiff.create()) {
            SDVariable base = sd.placeHolder("base", dtype, rows, cols);
            SDVariable indices = sd.placeHolder("indices", indexType, indexShape);
            SDVariable updates = sd.placeHolder("updates", dtype, updateShape);
            DynamicCustomOp scatter = new DynamicCustomOp(op, sd, new SDVariable[] {base, indices, updates}, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            SDVariable written = scatter.outputVariables()[0];
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Pinned before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile): no other backend's
            // admission or emission probe runs on, or decides, this lane's case.
            pin = lane.pinBeforeFirstCompile(sd, context);
            for (int iteration = 0; iteration < 3; ++iteration) {
                long past = iteration % 2 == 1 && !indexType.isUnsigned() ? -1 : rows;
                long[] slices = {0, 0, largest, past};
                long[] indexValues = new long[tuple ? 2 * rows : rows];
                for (int r = 0; r < rows; ++r) {
                    if (tuple) {
                        indexValues[2 * r] = slices[r];
                        indexValues[2 * r + 1] = slices[r];
                    } else {
                        indexValues[r] = slices[r];
                    }
                }
                INDArray indexArray = Nd4j.createFromArray(indexValues).castTo(indexType).reshape(indexShape);
                double[] updateValues = new double[tuple ? rows : rows * cols];
                for (int i = 0; i < updateValues.length; ++i) updateValues[i] = (i + 2 + iteration) * 1.5;
                if (dtype.isFPType() && (op.equals("scatter_max") || op.equals("scatter_min")))
                    updateValues[cols] = Double.NaN;
                INDArray updateArray = Nd4j.createFromArray(updateValues).castTo(dtype).reshape(updateShape);
                INDArray baseArray = Nd4j.linspace(1, rows * cols, rows * cols, DataType.DOUBLE).castTo(dtype)
                        .reshape(rows, cols);
                INDArray expected = Nd4j.exec(DynamicCustomOp.builder(op)
                        .addInputs(baseArray.dup(), indexArray, updateArray).build())[0];
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("base", baseArray);
                feeds.put("indices", indexArray);
                feeds.put("updates", updateArray);
                INDArray actual;
                try {
                    actual = sd.output(feeds, written.name()).get(written.name());
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(op), context);
                }
                if (iteration == 0) {
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    Assertions.assertTrue(declines.isEmpty(), context + ": the lane declined a pinned segment: "
                            + declines);
                }
                Assertions.assertArrayEquals(expected.data().asBytes(), actual.data().asBytes(),
                        context + " at execution " + iteration + ": expected " + expected + " but the lane wrote "
                                + actual);
            }
            if (compiles)
                lane.assertEmittedInLane(sd.dsp(), op, DspDiagnostics.getJsonReport(), context);
        } finally {
            if (pin != null) pin.close();
            restoreEnvironment.run();
        }
    }

    /**
     * Every lane x every storage type {@code kv_scatter_dynamic} moves
     * ({@link FusedLlmKernelSpecLaneParityTest#MOVED_STORAGE}). The row's shared parity cells
     * ({@link #newAdmissionCases}) cover the four floating types with an in-range position, and
     * the sticky-status cell of {@code FusedLlmKernelSpecLaneParityTest} runs every type with a
     * failing position on the mutable-cache lanes only (CPU-MLIR, Triton, Vulkan, MLX, OpenVINO),
     * so neither class ran PTX or NVRTC with a non-zero status word. The dtypes come from a list,
     * not a hash set: {@code CaseFilterExtension}'s {@code fromLog} selects an invocation by its
     * index, and a hash order of enum constants changes from one JVM to the next.
     */
    static Stream<Arguments> kvScatterDynamicStatusCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values())
            for (DataType dtype : FusedLlmKernelSpecLaneParityTest.MOVED_STORAGE)
                cases.add(Arguments.of(lane, dtype));
        return cases.stream();
    }

    /**
     * {@code kv_scatter_dynamic} with a non-zero status word, on every lane that compiles the call.
     * The row's shared parity cells ({@link #newAdmissionRowAdmitted}) scatter at an in-range
     * position, so the status record they compare holds only zero words, and a lane that writes or
     * reads a status word as a number instead of as the int32 bits it carries cannot differ from
     * native there. This case runs {@link FusedLlmKernelSpecLaneParityTest#stickyStatusMatchesNative}'s
     * position sequence: a first position outside the cache writes a record whose code word is a
     * denormal float, a later in-range scatter must leave it, and a second failure must not replace
     * it. Every status byte and every cache byte is compared with native at every step, and the
     * lane must have emitted the row. A lane that does not compile the call (a decline, a native
     * supply) is a named skip: the native op runs it.
     */
    @ParameterizedTest(name = "{0}/kv_scatter_dynamic/{1}/STICKY_STATUS")
    @MethodSource("kvScatterDynamicStatusCases")
    void kvScatterDynamicNonZeroStatusMatchesNative(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        String context = lane + "/kv_scatter_dynamic/" + dtype + "/STICKY_STATUS";
        FusedLlmKernelSpecLaneParityTest.assumeTaken(lane, "kv_scatter_dynamic", dtype, context);
        FusedLlmKernelSpecLaneParityTest.stickyStatusMatchesNative(lane, dtype, true, context);
    }

    /**
     * The INPUT_GATHER (coordinate-remapped) MAP rows -- every one of the eight the KernelSpec
     * catalog consistency gate flagged DELEGATION_ROW_SAMPLE_UNRESOLVED before
     * {@code KernelOperandAlignment::GATHERED} stated their operand placement: the block-rearrange
     * ({@code describeBlockRearrange}), color-space ({@code describeColorSpace}) and
     * {@code crop_and_resize} ({@code describeCropAndResize}) describers in RowDispatchSelect.cpp
     * read their data input through the body's gather leaves at output-coordinate-derived
     * coordinates, and {@code crop_and_resize} additionally gathers its boxes and box indices.
     * Each row is REQUIRED to reach a real compiled admission on the CPU KernelExpr lane (the
     * verdict must be CENTRAL_TYPED_ADMISSION -- never DECLINE, never a native SUPPLY) and to run
     * the full bit-exact {@link KernelSpecLaneRowParityTest#laneRowParity} assertion against the
     * native eager reference; a gathered-read row that falls back to native on the one lane family
     * that maps {@code ExprOp::INPUT_GATHER} is exactly the regression the gate finding describes.
     * Rows are probed at FLOAT (every row's dtype mask admits it; the color-space formulas are
     * bit-identical to native's float path there) -- the dtype cell the gate's own registration
     * sample resolves first. Every other KernelExpr lane that maps INPUT_GATHER (OpenVINO, ARM ACL,
     * Android NNAPI, MLX, Triton, NVRTC, PTX, Vulkan, TPU) joins the lane set; oneDNN Graph rejects it
     * (its op::kind has no Gather op). A lane this artifact does not register has no census cell, and a source left
     * with no case answers {@link KernelSpecLaneRowParityTest#casesOrLanesAbsent}'s explicit skip.
     */
    static Stream<Object[]> gatheredReadAdmissionCases() {
        Set<DataType> floatOnly = EnumSet.of(DataType.FLOAT);
        Map<String, Set<DataType>> rowDtypes = rowsWith(floatOnly,
                "batch_to_space", "batch_to_space_nd", "space_to_batch", "space_to_batch_nd",
                "depth_to_space", "space_to_depth", "crop_and_resize",
                "rgb_to_grs", "rgb_to_yuv", "yuv_to_rgb", "rgb_to_yiq", "yiq_to_rgb",
                "rgb_to_hsv", "hsv_to_rgb", "adjust_hue", "adjust_saturation");
        // Every lane whose table maps ExprOp::INPUT_GATHER (the class contract); oneDNN Graph
        // rejects it (its op::kind has no Gather op), so its verdict is never CENTRAL_TYPED_ADMISSION.
        Set<LaneUnderTest> lanes = new TreeSet<>(EnumSet.complementOf(EnumSet.of(LaneUnderTest.ONEDNN_GRAPH)));
        List<Object[]> cases = new ArrayList<>();
        KernelSpecLaneRowParityTest.primitiveConformanceCases(rowDtypes, lanes).forEach(parity -> {
            String label = (String) parity[0];
            Runnable delegate = (Runnable) parity[1];
            // primitiveConformanceCases labels every case "lane/row/dtype"; parts[2] is the
            // enum's own name ("FLOAT"), which DataType.valueOf accepts.
            String[] parts = label.split("/");
            String verdict = LaneUnderTest.valueOf(parts[0])
                    .coverageVerdict(parts[1], DataType.valueOf(parts[2]));
            cases.add(new Object[] {label + "/verdict=" + verdict, (Runnable) () -> {
                Assertions.assertEquals("CENTRAL_TYPED_ADMISSION", verdict, label
                        + ": a gathered-read (INPUT_GATHER) MAP row must reach a real compiled admission, "
                        + "not DECLINE or a native SUPPLY");
                delegate.run();
            }});
        });
        return KernelSpecLaneRowParityTest.casesOrLanesAbsent(cases, lanes, "gatheredReadAdmissionCases");
    }

    /** Same run loop as {@link #dataMovementRowAdmitted}: the label already carries the
     *  lane/row/dtype/verdict tuple, the hard CENTRAL_TYPED_ADMISSION assertion runs inside the
     *  case, and the parity delegate below it is the shared harness's bit-exact oracle. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("gatheredReadAdmissionCases")
    @Tag("fast")
    void gatheredReadRowAdmitted(String label, Runnable parity) {
        parity.run();
    }
}
