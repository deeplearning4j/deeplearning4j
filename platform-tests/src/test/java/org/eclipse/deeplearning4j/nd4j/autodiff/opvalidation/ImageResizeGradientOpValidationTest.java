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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.enums.ImageResizeMethod;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.linalg.api.ops.impl.image.ImageResize;
import org.nd4j.linalg.api.ops.impl.image.ResizeBicubic;
import org.nd4j.linalg.api.ops.impl.image.ResizeBilinear;
import org.nd4j.linalg.api.ops.impl.image.ResizeArea;
import org.nd4j.linalg.api.ops.impl.image.ResizeNearestNeighbor;
import org.nd4j.linalg.api.ops.impl.image.ResizeImages;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.Collections;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Forward, first-order and second-order coverage for ResizeImages (resize_images), ImageResize
 * (image_resize, every one of its 8 methods) and ResizeBicubic (resize_bicubic). Forward checks compare
 * the SameDiff-graph typed-API path against directly executing the same op on INDArrays (both reach the
 * same native op, so they must agree exactly). First-order uses GradCheckUtil against the real forward
 * op. Second-order calls each op's own {@code doDiff} directly to materialize its analytic gradient as a
 * plain SameDiff value (gradOut held fixed as a constant "seed"), then gradchecks {@code sum(grad * w)}
 * w.r.t. the image input -- since every weight matrix in ImageResizeGradients depends only on shapes
 * (never on input or gradOut values), this is mathematically an exact-zero Hessian, and the point of the
 * check is that SameDiff's own second backward pass through doDiff's mul/sum/div/reshape composition
 * (deliberately never GatherBp, which has no doDiff of its own) succeeds and agrees with that zero.
 */
public class ImageResizeGradientOpValidationTest extends BaseNd4jTestWithBackends {

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    private static INDArray inputImage() {
        return Nd4j.linspace(DataType.DOUBLE, 0.1, 0.037, 60).reshape(1, 5, 6, 2);
    }

    private static INDArray gradOutLike(long outH, long outW) {
        return Nd4j.linspace(DataType.DOUBLE, 0.2, 0.021, 2 * outH * outW).reshape(1, outH, outW, 2);
    }

    private static INDArray weightLike() {
        return Nd4j.linspace(DataType.DOUBLE, 0.3, 0.013, 60).reshape(1, 5, 6, 2);
    }

    private static INDArray size(int h, int w) {
        return Nd4j.createFromArray(new int[]{h, w});
    }

    private static Stream<Arguments> resizeDtypeCases() {
        List<Arguments> rows = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS) {
            for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT,
                    DataType.DOUBLE, DataType.INT32}) {
                for (ImageResizeMethod method : ImageResizeMethod.values()) {
                    Function<INDArray, DynamicCustomOp> imageResize =
                            image -> new ImageResize(image, size(3, 4), false, false, method);
                    rows.add(Arguments.of(backend, "image_resize_" + method, dtype, imageResize));
                    if (method == ImageResizeMethod.ResizeBilinear || method == ImageResizeMethod.ResizeBicubic
                            || method == ImageResizeMethod.ResizeGaussian) {
                        Function<INDArray, DynamicCustomOp> antialias =
                                image -> new ImageResize(image, size(3, 4), false, true, method);
                        rows.add(Arguments.of(backend, "image_resize_antialias_" + method, dtype, antialias));
                    }
                    if (method.methodIndex() <= ImageResizeMethod.ResizeArea.methodIndex()) {
                        Function<INDArray, DynamicCustomOp> resizeImages =
                                image -> new ResizeImages(image, size(3, 4), method, false, false);
                        rows.add(Arguments.of(backend, "resize_images_" + method, dtype, resizeImages));
                    }
                }
                Function<INDArray, DynamicCustomOp> bilinear =
                        image -> new ResizeBilinear(image, 3, 4, false, false);
                Function<INDArray, DynamicCustomOp> bicubic =
                        image -> new ResizeBicubic(image, size(3, 4), false, false);
                Function<INDArray, DynamicCustomOp> area = image -> new ResizeArea(image, 3, 4, false);
                Function<INDArray, DynamicCustomOp> nearest = image -> {
                    ResizeNearestNeighbor op = new ResizeNearestNeighbor();
                    op.addInputArgument(image);
                    op.addIArgument(3, 4);
                    op.addBArgument(false, false);
                    return op;
                };
                rows.add(Arguments.of(backend, "resize_bilinear", dtype, bilinear));
                rows.add(Arguments.of(backend, "resize_bicubic", dtype, bicubic));
                rows.add(Arguments.of(backend, "resize_area", dtype, area));
                rows.add(Arguments.of(backend, "resize_nearest_neighbor", dtype, nearest));
            }
        }
        return rows.stream();
    }

    @ParameterizedTest(name = "{1}_{2}")
    @MethodSource("resizeDtypeCases")
    public void testResizeOutputDtype(Nd4jBackend backend, String name, DataType dtype,
                                      Function<INDArray, DynamicCustomOp> factory) {
        assertResizeOutputDtype(name, dtype, factory, new long[]{1, 5, 6, 2});
        assertResizeOutputDtype(name, dtype, factory, new long[]{5, 6, 2});
    }

    private static void assertResizeOutputDtype(String name, DataType dtype,
                                                Function<INDArray, DynamicCustomOp> factory, long[] inputShape) {
        // Exact integers in every input dtype isolate output/accumulator rounding from input quantization.
        INDArray referenceInput = Nd4j.arange(60).castTo(DataType.DOUBLE).subi(17).reshape(inputShape);
        INDArray input = referenceInput.castTo(dtype);
        DynamicCustomOp op = factory.apply(input);
        // ADR-0203: nearest-neighbor in image_resize / resize_nearest_neighbor is a structural copy
        // that preserves integer input dtypes (image_resize.cpp, resize_neighbor.cpp, ImageResize.java,
        // ResizeNearestNeighbor.java); resize_images always promotes integer inputs to FLOAT.
        boolean preservesIntType = "image_resize_ResizeNearest".equals(name) || "resize_nearest_neighbor".equals(name);
        DataType expectedType = (dtype.isFPType() || preservesIntType) ? dtype : DataType.FLOAT;
        assertEquals(expectedType, op.calculateOutputDataTypes(Arrays.asList(dtype, DataType.INT32)).get(0), name);
        INDArray actual = Nd4j.exec(op)[0];
        assertEquals(expectedType, actual.dataType(), name);
        DataType workType = dtype == DataType.DOUBLE ? DataType.DOUBLE : DataType.FLOAT;
        INDArray reference = Nd4j.exec(factory.apply(referenceInput.castTo(workType)))[0];
        assertEquals(workType, reference.dataType(), name + " reference");
        // The same quantized input must use the FLOAT32 result for low-precision storage,
        // not independently recompute in DOUBLE and round through a different midpoint.
        assertTrue(reference.castTo(expectedType).equalsWithEps(actual, 0.0),
                name + " " + dtype + ": output differs from " + workType + " computation");
        long[] outputShape = inputShape.length == 4 ? new long[]{1, 3, 4, 2} : new long[]{3, 4, 2};
        INDArray fOutput = Nd4j.create(expectedType, outputShape, 'f');
        DynamicCustomOp preallocated = factory.apply(input);
        preallocated.addOutputArgument(fOutput);
        Nd4j.exec(preallocated);
        assertTrue(reference.castTo(expectedType).equalsWithEps(fOutput, 0.0),
                name + " " + dtype + ": F-order output must preserve logical values");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testResizeAreaAccumulatorPrecision(Nd4jBackend backend) {
        // The middle sample is lost in FLOAT32 addition but retained in DOUBLE.
        // All three samples are exactly representable even in HALF/BFLOAT16.
        for (DataType dtype : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            INDArray input = Nd4j.createFromArray(new double[]{32768.0, 1.0 / 1024.0, -32768.0})
                    .castTo(dtype).reshape(1, 1, 3, 1);
            INDArray actual = Nd4j.exec(new ResizeArea(input, 1, 1, false))[0];
            double expected = dtype == DataType.DOUBLE ? 1.0 / 3072.0 : 0.0;
            assertEquals(dtype, actual.dataType());
            assertEquals(expected, actual.getDouble(0), 1e-15, dtype + " accumulator");
        }
        INDArray integers = Nd4j.createFromArray(new int[]{16777216, 1, -16777216}).reshape(1, 1, 3, 1);
        INDArray actual = Nd4j.exec(new ResizeArea(integers, 1, 1, false))[0];
        assertEquals(DataType.FLOAT, actual.dataType());
        assertEquals(0.0, actual.getDouble(0), 0.0, "integer images accumulate in FLOAT32");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testVulkanFloatResizeWithoutShaderFloat64(Nd4jBackend backend) throws Exception {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN,
                "Requires the Vulkan artifact");
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        assumeTrue(NativeOpsHolder.getInstance().getVulkanNativeOps().vulkanIsFp64Supported(device) == 0,
                "Requires a Vulkan device without shaderFloat64 (run with -Dnd4j.environment.vulkanDisableShaderFloat64=true)");
        String coverage = Nd4j.getNativeOps().kernelSpecRowSweepReport("resize_images");
        assertTrue(coverage.contains("COVERAGE vulkan resize_images F32 CENTRAL_TYPED_ADMISSION"), coverage);
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            for (ImageResizeMethod method : new ImageResizeMethod[]{ImageResizeMethod.ResizeBilinear,
                    ImageResizeMethod.ResizeNearest, ImageResizeMethod.ResizeBicubic, ImageResizeMethod.ResizeArea}) {
                INDArray image = Nd4j.linspace(DataType.FLOAT, -2.0, 0.125, 60).reshape(1, 5, 6, 2);
                ResizeImages referenceOp = new ResizeImages(image, size(3, 4), method, false, false);
                INDArray expected;
                try (OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(referenceOp)) {
                    assertEquals("", Nd4j.getNativeOps().evaluateOpOnReferenceLane(
                            null, referenceOp.opHash(), context.contextPointer()), method + " reference lane");
                    expected = context.getOutputArrays().get(0).dup();
                }
                try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                        DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY
                                | DspDiagnostics.FALLBACK)) {
                    DspDiagnostics.clear();
                    SDVariable input = sd.placeHolder("image", DataType.FLOAT, -1, -1, -1, 2);
                    SDVariable output = sd.image().resizeImages(input, sd.constant(size(3, 4)), method, false, false);
                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);
                    for (int step = 0; step < 24; step++) {
                        INDArray result = sd.output(Collections.singletonMap("image", image), output.name()).get(output.name());
                        assertEquals(DataType.FLOAT, result.dataType());
                        assertTrue(expected.equalsWithEps(result, 2e-5), method + " reference/Vulkan parity");
                    }
                    if (method == ImageResizeMethod.ResizeArea) {
                        float hScale = 5.0f / 3.0f;
                        float wScale = 6.0f / 4.0f;
                        float row0 = image.getFloat(0, 0, 0, 1) + image.getFloat(0, 0, 1, 1) * (wScale - 1.0f);
                        float row1 = image.getFloat(0, 1, 0, 1) + image.getFloat(0, 1, 1, 1) * (wScale - 1.0f);
                        float first = (row0 + row1 * (hScale - 1.0f)) * (1.0f / (hScale * wScale));
                        for (long[] position : new long[][]{{0, 0, 2, 1}, {0, 2, 0, 1}}) {
                            for (double outside : new double[]{Double.NaN, Double.POSITIVE_INFINITY}) {
                                image.putScalar(position, outside);
                                INDArray result = sd.output(Collections.singletonMap("image", image), output.name()).get(output.name());
                                assertEquals(first, result.getDouble(0, 0, 0, 1), 2e-5,
                                        "area must skip non-finite values outside the first output's span");
                            }
                        }
                    }
                    DspPlanAssertions.assertOpPresentInPlan(sd, "resize_images", method.toString());
                    DspPlanAssertions.assertFullyReplaying(sd, method.toString());
                    DspPlanAssertions.assertNoSlotBySlotFallback(sd, method.toString());
                    DspPlanAssertions.assertNoFallbacks(sd, method.toString());
                    String diagnosticsJson = DspDiagnostics.getJsonReport();
                    assertTrue(diagnosticsJson.contains("vulkan_backend CAPTURE_DONE"), diagnosticsJson);
                    assertTrue(diagnosticsJson.contains("vulkan_backend REPLAY_DONE"), diagnosticsJson);
                }
            }
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // =========================================== resize_images ===========================================

    private static Stream<Arguments> resizeImagesCases() {
        List<Object[]> rows = Arrays.asList(
                new Object[]{"Bilinear", ImageResizeMethod.ResizeBilinear, false, false, 3, 4},
                new Object[]{"Nearest", ImageResizeMethod.ResizeNearest, false, false, 3, 4},
                new Object[]{"Bicubic", ImageResizeMethod.ResizeBicubic, false, false, 3, 4},
                new Object[]{"Area", ImageResizeMethod.ResizeArea, false, false, 3, 4},
                new Object[]{"Bilinear_alignCorners", ImageResizeMethod.ResizeBilinear, true, false, 3, 4},
                new Object[]{"Area_preserveAspectRatio", ImageResizeMethod.ResizeArea, false, true, 8, 4});
        return BACKENDS.stream().flatMap(b -> rows.stream().map(r -> Arguments.of(b, r[0], r[1], r[2], r[3], r[4], r[5])));
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("resizeImagesCases")
    public void testResizeImagesForwardAndFirstOrder(Nd4jBackend backend, String name, ImageResizeMethod method,
                                                       boolean alignCorners, boolean preserveAspectRatio,
                                                       int outH, int outW) {
        INDArray img = inputImage();
        INDArray sz = size(outH, outW);
        INDArray direct = Nd4j.exec(new ResizeImages(img, sz, method, alignCorners, preserveAspectRatio))[0];

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("input", img);
        SDVariable szVar = sd.constant(sz);
        SDVariable out = sd.image().resizeImages(in, szVar, method, alignCorners, preserveAspectRatio);
        INDArray graph = out.eval();
        assertTrue(direct.equalsWithEps(graph, 1e-5), name + ": graph output != direct native output");

        SameDiff gcSd = SameDiff.create();
        SDVariable gcIn = gcSd.var("input", img);
        SDVariable gcSize = gcSd.constant(sz);
        SDVariable gcOut = gcSd.image().resizeImages(gcIn, gcSize, method, alignCorners, preserveAspectRatio);
        gcSd.setLossVariables(gcSd.sum(gcOut));
        assertTrue(GradCheckUtil.checkGradients(gcSd, null), name + ": first-order gradient check failed");
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("resizeImagesCases")
    public void testResizeImagesSecondOrder(Nd4jBackend backend, String name, ImageResizeMethod method,
                                             boolean alignCorners, boolean preserveAspectRatio,
                                             int outH, int outW) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", inputImage());
        SDVariable size = sd.constant(size(outH, outW));
        ResizeImages op = new ResizeImages(sd, input, size, method, alignCorners, preserveAspectRatio);
        op.outputVariable();

        SDVariable gradOut = sd.var("gradOut", gradOutLike(outH, outW));
        List<SDVariable> grads = op.doDiff(Collections.singletonList(gradOut));
        SDVariable weight = sd.constant(weightLike());
        sd.setLossVariables(sd.sum(grads.get(0).mul(weight)));
        assertTrue(GradCheckUtil.checkGradients(sd, null), name + ": second-order gradient check failed");
    }

    // ======================================= HWC (rank 3) gradients ======================================

    private static Stream<Arguments> hwcGradientCases() {
        List<Arguments> rows = new ArrayList<>();
        for (Nd4jBackend backend : BACKENDS) {
            for (ImageResizeMethod method : ImageResizeMethod.values()) {
                BiFunction<SameDiff, SDVariable, SDVariable> imageResize = (sd, in) ->
                        new ImageResize(sd, in, sd.constant(size(3, 4)), false, false, method).outputVariable();
                rows.add(Arguments.of(backend, "image_resize_" + method, imageResize));
                if (method.methodIndex() <= ImageResizeMethod.ResizeArea.methodIndex()) {
                    BiFunction<SameDiff, SDVariable, SDVariable> resizeImages = (sd, in) ->
                            sd.image().resizeImages(in, sd.constant(size(3, 4)), method, false, false);
                    rows.add(Arguments.of(backend, "resize_images_" + method, resizeImages));
                }
            }
            BiFunction<SameDiff, SDVariable, SDVariable> bilinear = (sd, in) ->
                    new ResizeBilinear(sd, in, 3, 4, false, false).outputVariable();
            BiFunction<SameDiff, SDVariable, SDVariable> bicubic = (sd, in) ->
                    new ResizeBicubic(sd, in, sd.constant(size(3, 4)), false, false).outputVariable();
            BiFunction<SameDiff, SDVariable, SDVariable> area = (sd, in) ->
                    new ResizeArea(sd, in, 3, 4, false).outputVariable();
            BiFunction<SameDiff, SDVariable, SDVariable> nearest = (sd, in) ->
                    new ResizeNearestNeighbor(sd, in, 3, 4, false, false).outputVariable();
            rows.add(Arguments.of(backend, "resize_bilinear", bilinear));
            rows.add(Arguments.of(backend, "resize_bicubic", bicubic));
            rows.add(Arguments.of(backend, "resize_area", area));
            rows.add(Arguments.of(backend, "resize_nearest_neighbor", nearest));
        }
        return rows.stream();
    }

    /**
     * Every resize op accepts an HWC (rank 3) image as well as NHWC (image_resize.cpp, resize_*.cpp:
     * inRank == 4 || inRank == 3), so its doDiff must too: the HWC gradient passes the numerical check
     * and equals the NHWC gradient of the same image with a batch of one.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("hwcGradientCases")
    public void testHwcFirstOrderGradient(Nd4jBackend backend, String name,
                                          BiFunction<SameDiff, SDVariable, SDVariable> resize) {
        INDArray hwc = inputImage().reshape(5, 6, 2);
        SameDiff gcSd = SameDiff.create();
        SDVariable gcIn = gcSd.var("input", hwc.dup());
        SDVariable gcOut = resize.apply(gcSd, gcIn);
        gcSd.setLossVariables(gcSd.sum(gcOut.mul(gcSd.constant(Nd4j.linspace(DataType.DOUBLE, 0.4, 0.017, 24)
                .reshape(3, 4, 2)))));
        assertTrue(GradCheckUtil.checkGradients(gcSd, null), name + ": HWC first-order gradient check failed");

        INDArray hwcGrad = hwcGradient(resize, hwc, new long[]{3, 4, 2});
        INDArray nhwcGrad = hwcGradient(resize, hwc.reshape(1, 5, 6, 2), new long[]{1, 3, 4, 2});
        assertTrue(nhwcGrad.reshape(5, 6, 2).equalsWithEps(hwcGrad, 1e-12),
                name + ": HWC gradient differs from the NHWC gradient of the same image");
    }

    private static INDArray hwcGradient(BiFunction<SameDiff, SDVariable, SDVariable> resize, INDArray image,
                                        long[] outputShape) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("input", image.dup());
        SDVariable out = resize.apply(sd, in);
        sd.setLossVariables(sd.sum(out.mul(sd.constant(Nd4j.linspace(DataType.DOUBLE, 0.4, 0.017, 24)
                .reshape(outputShape)))));
        Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "input");
        return grads.get("input");
    }

    // =========================================== image_resize ============================================

    private static Stream<Arguments> imageResizeCases() {
        List<Object[]> rows = Arrays.asList(
                new Object[]{"Bilinear", ImageResizeMethod.ResizeBilinear, false},
                new Object[]{"Bilinear_antialias", ImageResizeMethod.ResizeBilinear, true},
                new Object[]{"Nearest", ImageResizeMethod.ResizeNearest, false},
                new Object[]{"Bicubic", ImageResizeMethod.ResizeBicubic, false},
                new Object[]{"Bicubic_antialias", ImageResizeMethod.ResizeBicubic, true},
                new Object[]{"Area", ImageResizeMethod.ResizeArea, false},
                new Object[]{"Gaussian", ImageResizeMethod.ResizeGaussian, false},
                new Object[]{"Gaussian_antialias", ImageResizeMethod.ResizeGaussian, true},
                new Object[]{"Lanczos3", ImageResizeMethod.ResizeLanczos3, false},
                new Object[]{"Lanczos5", ImageResizeMethod.ResizeLanczos5, false},
                new Object[]{"Mitchellcubic", ImageResizeMethod.ResizeMitchellcubic, false});
        return BACKENDS.stream().flatMap(b -> rows.stream().map(r -> Arguments.of(b, r[0], r[1], r[2])));
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("imageResizeCases")
    public void testImageResizeForwardAndFirstOrder(Nd4jBackend backend, String name, ImageResizeMethod method,
                                                      boolean antialias) {
        INDArray img = inputImage();
        INDArray sz = size(3, 4);
        INDArray direct = Nd4j.exec(new ImageResize(img, sz, false, antialias, method))[0];

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("input", img);
        SDVariable szVar = sd.constant(sz);
        SDVariable out = sd.image().imageResize(in, szVar, false, antialias, method);
        INDArray graph = out.eval();
        assertTrue(direct.equalsWithEps(graph, 1e-5), name + ": graph output != direct native output");

        SameDiff gcSd = SameDiff.create();
        SDVariable gcIn = gcSd.var("input", img);
        SDVariable gcSize = gcSd.constant(sz);
        SDVariable gcOut = gcSd.image().imageResize(gcIn, gcSize, false, antialias, method);
        gcSd.setLossVariables(gcSd.sum(gcOut));
        assertTrue(GradCheckUtil.checkGradients(gcSd, null), name + ": first-order gradient check failed");
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("imageResizeCases")
    public void testImageResizeSecondOrder(Nd4jBackend backend, String name, ImageResizeMethod method,
                                            boolean antialias) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", inputImage());
        SDVariable size = sd.constant(size(3, 4));
        ImageResize op = new ImageResize(sd, input, size, false, antialias, method);
        op.outputVariable();

        SDVariable gradOut = sd.var("gradOut", gradOutLike(3, 4));
        List<SDVariable> grads = op.doDiff(Collections.singletonList(gradOut));
        SDVariable weight = sd.constant(weightLike());
        sd.setLossVariables(sd.sum(grads.get(0).mul(weight)));
        assertTrue(GradCheckUtil.checkGradients(sd, null), name + ": second-order gradient check failed");
    }

    // =========================================== resize_bicubic ===========================================

    private static Stream<Arguments> resizeBicubicCases() {
        List<Object[]> rows = Arrays.asList(
                new Object[]{"default", false, false},
                new Object[]{"alignPixelCenters", false, true},
                new Object[]{"alignCorners", true, false});
        return BACKENDS.stream().flatMap(b -> rows.stream().map(r -> Arguments.of(b, r[0], r[1], r[2])));
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("resizeBicubicCases")
    public void testResizeBicubicForwardAndFirstOrder(Nd4jBackend backend, String name, boolean alignCorners,
                                                        boolean alignPixelCenters) {
        INDArray img = inputImage();
        INDArray sz = size(3, 4);
        INDArray direct = Nd4j.exec(new ResizeBicubic(img, sz, alignCorners, alignPixelCenters))[0];

        SameDiff sd = SameDiff.create();
        SDVariable in = sd.var("input", img);
        SDVariable szVar = sd.constant(sz);
        SDVariable out = sd.image().resizeBiCubic(in, szVar, alignCorners, alignPixelCenters);
        INDArray graph = out.eval();
        assertTrue(direct.equalsWithEps(graph, 1e-5), name + ": graph output != direct native output");

        SameDiff gcSd = SameDiff.create();
        SDVariable gcIn = gcSd.var("input", img);
        SDVariable gcSize = gcSd.constant(sz);
        SDVariable gcOut = gcSd.image().resizeBiCubic(gcIn, gcSize, alignCorners, alignPixelCenters);
        gcSd.setLossVariables(gcSd.sum(gcOut));
        assertTrue(GradCheckUtil.checkGradients(gcSd, null), name + ": first-order gradient check failed");
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("resizeBicubicCases")
    public void testResizeBicubicSecondOrder(Nd4jBackend backend, String name, boolean alignCorners,
                                              boolean alignPixelCenters) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", inputImage());
        SDVariable size = sd.constant(size(3, 4));
        ResizeBicubic op = new ResizeBicubic(sd, input, size, alignCorners, alignPixelCenters);
        op.outputVariable();

        SDVariable gradOut = sd.var("gradOut", gradOutLike(3, 4));
        List<SDVariable> grads = op.doDiff(Collections.singletonList(gradOut));
        SDVariable weight = sd.constant(weightLike());
        sd.setLossVariables(sd.sum(grads.get(0).mul(weight)));
        assertTrue(GradCheckUtil.checkGradients(sd, null), name + ": second-order gradient check failed");
    }
}
