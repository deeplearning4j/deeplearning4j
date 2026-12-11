/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Image/color rows must compile their shared program, not merely run a native region. */
class ImageColorKernelSpecLaneParityTest {
    private static final List<String> ROWS = Arrays.asList(
            "adjust_contrast", "adjust_contrast_v2", "adjust_hue", "adjust_saturation", "hsv_to_rgb",
            "rgb_to_hsv", "rgb_to_yiq", "yiq_to_rgb", "rgb_to_yuv", "yuv_to_rgb", "affine_grid");
    private static final List<DataType> DTYPES = Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16);
    // oneDNN Graph has a translated SUM monoid (TensorOp::REDUCE) for F32/F16/BF16,
    // so it compiles adjust_contrast directly; it lacks INPUT_GATHER and F64 compute,
    // so all other image/color rows and DOUBLE cells cannot claim central emission.
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR,
            LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.MLX, LaneUnderTest.OPENVINO, LaneUnderTest.TRITON,
            LaneUnderTest.VULKAN, LaneUnderTest.NVRTC, LaneUnderTest.PTX);

    private static boolean exactTuple(LaneUnderTest lane, String row, DataType dtype) {
        if (lane == LaneUnderTest.ONEDNN_GRAPH) {
            return row.equals("adjust_contrast") && dtype != DataType.DOUBLE;
        }
        // OpenVINO's CPU plugin computes floating arithmetic only in FLOAT32.
        // Contrast-v2 accumulates in DOUBLE; affine coordinates are DOUBLE
        // expressions even when the final image storage is narrower.
        return lane != LaneUnderTest.OPENVINO
                || (dtype != DataType.DOUBLE && !row.equals("adjust_contrast_v2") && !row.equals("affine_grid"));
    }

    static Stream<Arguments> imageColorCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : ROWS)
                for (DataType dtype : DTYPES)
                    if (exactTuple(lane, row, dtype)) cases.add(Arguments.of(lane, row, dtype));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}")
    @MethodSource("imageColorCases")
    void imageColorLaneRowParity(LaneUnderTest lane, String row, DataType dtype) {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype),
                lane + "/" + row + "/" + dtype + ": image math must be emitted from its shared program");
        Map<String, Set<DataType>> rows = Collections.singletonMap(row, Collections.singleton(dtype));
        List<Object[]> cases = KernelSpecLaneRowParityTest.primitiveConformanceCases(
                rows, Collections.singleton(lane)).collect(Collectors.toList());
        assertTrue(!cases.isEmpty(), "The required catalog cell must not disappear from the parity harness");
        for (Object[] c : cases) ((Runnable) c[1]).run();
    }

    static Stream<Arguments> vendorPrimitiveLimitCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO))
            for (String row : ROWS)
                for (DataType dtype : DTYPES)
                    if (!exactTuple(lane, row, dtype)) cases.add(Arguments.of(lane, row, dtype));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/primitive-contract")
    @MethodSource("vendorPrimitiveLimitCases")
    void vendorPrimitiveContractsDoNotClaimNativeSupplyAsEmission(LaneUnderTest lane, String row, DataType dtype) {
        lane.requireRunnable();
        String code = LaneUnderTest.coverageDtypeCode(dtype);
        String base = "COVERAGE " + lane.coverageEngineName + " " + row + " " + code;
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
        assertTrue(report.contains(base + " ") || report.contains(base + ">" + code + " "), base + " must exist");
        assertNotEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype),
                base + " cannot claim a primitive or computation width the vendor does not implement");
    }

    static Stream<Arguments> channelBoundaryCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : DTYPES)
                for (String row : ROWS.subList(0, ROWS.size() - 1)) {
                    if (!exactTuple(lane, row, dtype)) continue;
                    double[] controls = row.equals("adjust_hue") ? new double[] {-1, -0.25, 0, 0.25, 1}
                            : row.equals("adjust_saturation") ? new double[] {-0.5, 0, 1, 2}
                            : new double[] {1.5};
                    int[] layouts = row.startsWith("adjust_contrast") ? new int[] {0, 1, 4, 5}
                            : new int[] {0, 1, 2, 3, 4, 5};
                    for (double control : controls)
                        for (int layout : layouts)
                            for (boolean tensorControl : new boolean[] {false, true}) {
                                if (!row.startsWith("adjust_") && tensorControl) continue;
                                cases.add(Arguments.of(lane, row, dtype, control, layout, tensorControl));
                            }
                }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/control={3}/layout={4}/tensor={5}")
    @MethodSource("channelBoundaryCases")
    void channelBoundariesAndControlForms(LaneUnderTest lane, String row, DataType dtype,
                                         double control, int layout, boolean tensorControl) throws Exception {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype));
        boolean contrast = row.startsWith("adjust_contrast");
        double[] values = row.equals("hsv_to_rgb")
                ? new double[] {-0.125, 0.75, 0.5, 0, 1, 1, 1.0 / 6, 0.5, 0.75, 1.0 / 3, 1, 0.5,
                        0.5, 0, 0.25, 2.0 / 3, 0.5, 1, 5.0 / 6, 1, 0.75, 1.25, 0.75, 0.5}
                : new double[] {0, 0, 0, 0.5, 0.5, 0.5, 1, 0, 0, 0, 1, 0,
                        0, 0, 1, 0.25, 0.75, 0.5, 0.3331, 0.3337, 0.3329, 0.9375, 0.0625, 0.375};
        INDArray base = Nd4j.createFromArray(values).reshape(2, 4, 3).castTo(dtype);
        // Rank four distinguishes the contrast variants' batch reduction axes.
        INDArray image = contrast ? base.reshape(2, 2, 2, 3) : base;
        long[] iArgs = new long[0];
        if (layout == 1) image = image.dup('f');
        if (layout == 2 && !contrast) {
            image = image.permute(0, 2, 1);
            iArgs = new long[] {-2};
        }
        if (layout == 3 && !contrast) {
            image = base.reshape(2, 2, 2, 3).permute(0, 3, 1, 2);
            iArgs = new long[] {1};
        }
        if (layout >= 4) {
            long[] parentShape = image.shape().clone();
            parentShape[0] = image.size(0) * 2 + 1;
            INDArray parent = Nd4j.create(dtype, parentShape);
            INDArrayIndex[] indices = new INDArrayIndex[image.rank()];
            for (int axis = 1; axis < indices.length; axis++) indices[axis] = NDArrayIndex.all();
            indices[0] = layout == 4 ? NDArrayIndex.interval(1, image.size(0) + 1)
                    : NDArrayIndex.interval(1, 2, image.size(0) * 2 + 1);
            INDArray view = parent.get(indices);
            view.assign(image);
            image = view;
        }
        boolean adjustment = row.startsWith("adjust_");
        INDArray[] inputs = {image};
        if (adjustment && tensorControl) {
            // Channel adjustments read element zero, even from a control tensor
            // whose shape does not broadcast to the image. Contrast takes a scalar.
            INDArray factor = !contrast && layout == 5
                    ? Nd4j.createFromArray(control, control + 0.125).castTo(dtype) : Nd4j.scalar(dtype, control);
            inputs = new INDArray[] {image, factor};
        }
        double[] tArgs = adjustment && !tensorControl ? new double[] {control} : new double[0];
        String context = lane + "/" + row + "/" + dtype + "/" + layout + "/" + control + "/" + tensorControl;
        assertNativeLane(lane, row, inputs, tArgs, iArgs, image.shape(), false, context);
    }

    static Stream<Arguments> affineGeometryCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : DTYPES)
                for (int rank : new int[] {2, 3})
                    for (boolean corners : new boolean[] {false, true})
                        for (boolean singleton : new boolean[] {false, true})
                            if (exactTuple(lane, "affine_grid", dtype)
                                    || (lane == LaneUnderTest.OPENVINO && dtype != DataType.DOUBLE && corners && singleton))
                                cases.add(Arguments.of(lane, dtype, rank, corners, singleton));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/affine_grid/{1}/rank={2}/corners={3}/singleton={4}")
    @MethodSource("affineGeometryCases")
    void affineGridGeometryParity(LaneUnderTest lane, DataType dtype, int rank, boolean corners,
                                  boolean singleton) throws Exception {
        lane.requireRunnable();
        int[] size = rank == 2 ? new int[] {2, 1, singleton ? 1 : 3, 5}
                : new int[] {2, 1, singleton ? 1 : 3, 2, 5};
        if (lane == LaneUnderTest.OPENVINO) {
            // All singleton axes with alignCorners use the native constant-zero
            // branch, so this call has no DOUBLE scope. The general catalog
            // sample still must decline; this concrete call must really compile.
            assertTrue(corners && singleton && dtype != DataType.DOUBLE);
            Arrays.fill(size, 2, size.length, 1);
        } else {
            assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict("affine_grid", dtype));
        }
        double[] coefficients = new double[2 * rank * (rank + 1)];
        for (int i = 0; i < coefficients.length; i++) coefficients[i] = ((i * 7) % 23 - 9) * 0.0625;
        INDArray theta = Nd4j.createFromArray(coefficients).reshape(2, rank, rank + 1).castTo(dtype);
        long[] outputShape = rank == 2 ? new long[] {2, size[2], size[3], 2}
                : new long[] {2, size[2], size[3], size[4], 3};
        assertNativeLane(lane, "affine_grid", new INDArray[] {theta, Nd4j.createFromArray(size)},
                new double[0], new long[] {corners ? 1 : 0}, outputShape, true,
                lane + "/affine_grid/" + dtype + "/" + rank + "/" + corners + "/" + singleton);
    }

    static Stream<Arguments> contrastMaterializationCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : Arrays.asList("adjust_contrast", "adjust_contrast_v2"))
                for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE))
                    if (exactTuple(lane, row, dtype)) cases.add(Arguments.of(lane, row, dtype));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}/{2}/materialized-arithmetic")
    @MethodSource("contrastMaterializationCases")
    void contrastMaterializationIsNotFused(LaneUnderTest lane, String row, DataType dtype) throws Exception {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype));
        // Mean is exactly one. A separately rounded product is exactly -1,
        // but a contracted multiply-add leaves a nonzero residual at pixel 0.
        double delta = Math.scalb(3.0, dtype == DataType.FLOAT ? -23 : -52);
        double factor = dtype == DataType.FLOAT ? -2796202.75 : -1501199875790165.25;
        double high = 1.0 + delta, low = 1.0 - delta;
        INDArray image = Nd4j.createFromArray(high, high, high, low, low, low).reshape(1, 2, 3).castTo(dtype);
        assertNativeLane(lane, row, new INDArray[] {image}, new double[] {factor}, new long[0],
                image.shape(), false, lane + "/" + row + "/" + dtype + "/materialization", true);
    }

    private static void assertNativeLane(LaneUnderTest lane, String row, INDArray[] inputs, double[] tArgs,
                                         long[] iArgs, long[] outputShape, boolean structuralSecond,
                                         String context) throws Exception {
        assertNativeLane(lane, row, inputs, tArgs, iArgs, outputShape, structuralSecond, context, false);
    }

    private static void assertNativeLane(LaneUnderTest lane, String row, INDArray[] inputs, double[] tArgs,
                                         long[] iArgs, long[] outputShape, boolean structuralSecond,
                                         String context, boolean bitExact) throws Exception {
        DataType dtype = inputs[0].dataType();
        INDArray expected = Nd4j.create(dtype, outputShape);
        DynamicCustomOp nativeOp = DynamicCustomOp.builder(row).addInputs(inputs).build();
        nativeOp.addIArgument(iArgs);
        nativeOp.addTArgument(tArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(expected);
            ctx.setIArguments(iArgs);
            ctx.setTArguments(tArgs);
            Nd4j.exec(nativeOp, ctx);
        }
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            SDVariable[] variables = new SDVariable[inputs.length];
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                variables[i] = structuralSecond && i == 1 ? sd.constant("in" + i, inputs[i])
                        : sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                if (variables[i].isPlaceHolder()) feeds.put(variables[i].name(), inputs[i]);
            }
            DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            graphOp.addIArgument(iArgs);
            graphOp.addTArgument(tArgs);
            String output = graphOp.outputVariable().name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, output).get(output), context);
            assertEquals(dtype, actual.dataType(), context);
            assertArrayEquals(expected.shape(), actual.shape(), context);
            KernelCatalogComparison.assertBitExact(context + ": native/lane values differ", expected, actual);
            if (bitExact) {
                assertEquals(0.0, expected.getDouble(0), context + ": native materialization fixture");
                double[] expectedValues = expected.toDoubleVector(), actualValues = actual.toDoubleVector();
                for (int i = 0; i < expectedValues.length; i++)
                    assertEquals(Double.doubleToRawLongBits(expectedValues[i]), Double.doubleToRawLongBits(actualValues[i]),
                            context + ": element " + i + " crossed a native rounding boundary");
            }
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
