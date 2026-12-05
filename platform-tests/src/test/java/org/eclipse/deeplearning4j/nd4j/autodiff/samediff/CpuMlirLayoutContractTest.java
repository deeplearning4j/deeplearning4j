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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Map;
import java.util.List;
import java.util.Collections;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Shared {@code kernelspec::LayoutContract}: proves the CPU-MLIR lane actually lowers
 * the layout-moving rows the contract decodes -- permute/transpose, reshape of a
 * non-contiguous view, unstack, repeat (uniform and non-uniform), strided_slice, and a genuinely
 * 'f'-order input -- onto {@code CpuIRBuilder.cpp}'s MLIR CPU JIT backend rather than falling back
 * to native, with raw-bit parity against eager execution with native platform helpers disabled.
 *
 * <p>Follows {@link CpuMlirParallelLoweringTest}'s established conventions exactly:
 * {@code eagerHelpersOff}/{@code compiledMlirCpu}/{@code assertRawBitEqual} for single-output rows,
 * the same manual multi-output pattern {@code CpuMlirParallelLoweringTest}'s MOMENTS case uses (with
 * an explicit {@code segmentCompiledBackend} check, since {@link #compiledMlirCpu} cannot be reused
 * for unstack's multiple outputs) for unstack. {@link DspHandle}
 * / {@link BackendPlanManager} / {@link DspPlanCompilation} are the same shared harness pieces.
 *
 * <p>Every structural slot is admitted and emitted through the shared LayoutContract. Every
 * segment's audit must attribute every slot to compiled MLIR (EMITTED), not just one arithmetic
 * producer adjacent to a native-supplied layout op. Comparisons inspect raw storage bytes,
 * including HALF/BFLOAT16 payloads, signed zero and DOUBLE low mantissa bits.
 */
@Tag("dsp")
class CpuMlirLayoutContractTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";

    private static SDVariable layout(SameDiff sd, String name, DataType dtype,
                                     SDVariable[] inputs, long... iArgs) {
        DynamicCustomOp op = new DynamicCustomOp(name, sd, inputs) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(dtype);
            }
        };
        op.addIArgument(iArgs);
        return op.outputVariable();
    }

    private static INDArray payloads(DataType dtype, long... shape) {
        int length = Math.toIntExact(Arrays.stream(shape).reduce(1L, (a, b) -> a * b));
        double[] values = new double[length];
        double[] pattern = {0.0, -0.0, Double.longBitsToDouble(0x7ff8000000000123L),
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.MIN_VALUE,
                -Double.MIN_VALUE, 1.0000000000000002, -3.25, 0.333251953125};
        for (int i = 0; i < length; ++i) values[i] = pattern[i % pattern.length];
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    static Stream<Arguments> layoutKindsAndDtypes() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16})
            for (String kind : new String[]{"concat", "tile", "split", "split_v", "stack", "flatten_f",
                    "pad_constant", "pad_reflect", "pad_symmetric", "mirror_reflect", "mirror_symmetric",
                    "reverse", "roll", "band", "fill", "win_part", "win_unpart"})
                cases.add(Arguments.of(kind, dtype));
        return cases.build();
    }

    private static SameDiff layoutKindGraph(String kind, DataType dtype, long[] shape) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, shape);
        SDVariable output;
        switch (kind) {
            case "concat": output = sd.concat(-1, x, x); break;
            case "tile": output = layout(sd, "tile", dtype, new SDVariable[]{x}, 1, 2); break;
            case "split": {
                SDVariable[] parts = sd.split(x, 3, -1);
                output = sd.concat(-1, parts[2], parts[0], parts[1]);
                break;
            }
            case "split_v": {
                SDVariable sizes = sd.constant("sizes", Nd4j.createFromArray(1L, 2L, 3L));
                SDVariable[] parts = sd.splitV(x, sizes, 3, -1);
                output = sd.concat(-1, parts[2], parts[0], parts[1]);
                break;
            }
            case "stack": output = sd.stack(-1, x, x); break;
            case "flatten_f": output = layout(sd, "flatten", dtype, new SDVariable[]{x, x}, 'f'); break;
            case "pad_constant":
            case "pad_reflect":
            case "pad_symmetric":
            case "mirror_reflect":
            case "mirror_symmetric": {
                SDVariable paddings = sd.constant("paddings", Nd4j.createFromArray(new long[][]{{1, 0}, {2, 1}}));
                boolean mirror = kind.startsWith("mirror");
                int mode = kind.endsWith("constant") ? 0 : kind.endsWith("reflect") ? (mirror ? 0 : 1) : (mirror ? 1 : 2);
                output = layout(sd, mirror ? "mirror_pad" : "pad", dtype, new SDVariable[]{x, paddings}, mode);
                break;
            }
            case "reverse": output = layout(sd, "reverse", dtype, new SDVariable[]{x}, -1, 0); break;
            case "roll": output = layout(sd, "roll", dtype, new SDVariable[]{x}, -17, -1, -1, 0); break;
            case "band": output = layout(sd, "matrix_band_part", dtype, new SDVariable[]{x}, 1, 2); break;
            case "fill": {
                SDVariable targetShape = sd.constant("shape", Nd4j.createFromArray(2L, 4L, 6L));
                output = layout(sd, "fill", dtype, new SDVariable[]{targetShape, x});
                break;
            }
            case "win_part": output = layout(sd, "win_part", dtype, new SDVariable[]{x}, 2); break;
            case "win_unpart": output = layout(sd, "win_unpart", dtype, new SDVariable[]{x}, 2, 4, 6); break;
            default: throw new IllegalArgumentException(kind);
        }
        sd.updateVariableNameAndReference(output, "out");
        sd.setOutputs("out");
        return sd;
    }

    @ParameterizedTest(name = "layout={0} dtype={1}")
    @MethodSource("layoutKindsAndDtypes")
    void sharedLayoutKindsPreserveRawStorage(String kind, DataType dtype) {
        long[] shape = kind.equals("win_part") ? new long[]{1, 4, 6, 2}
                : kind.equals("win_unpart") ? new long[]{6, 2, 2, 2} : new long[]{4, 6};
        INDArray input = payloads(dtype, shape).dup('f');
        Supplier<SameDiff> factory = () -> layoutKindGraph(kind, dtype, shape);
        Map<String, INDArray> feeds = Map.of("x", input);
        INDArray expected = eagerHelpersOff(factory, feeds, "out");
        INDArray actual = compiledMlirCpu(factory, feeds, "out", kind + " " + dtype);
        assertRawBitEqual(expected, actual, kind + " " + dtype);
    }

    @Test
    void layoutsReadOffsetSteppedViewsWithoutRebasingTwice() {
        INDArray parent = payloads(DataType.DOUBLE, 10, 14);
        INDArray view = parent.get(NDArrayIndex.interval(1, 2, 9), NDArrayIndex.interval(1, 2, 13));
        for (String kind : new String[]{"split_v", "stack", "flatten_f", "pad_reflect", "reverse", "roll", "band"}) {
            Supplier<SameDiff> factory = () -> layoutKindGraph(kind, DataType.DOUBLE, new long[]{4, 6});
            Map<String, INDArray> feeds = Map.of("x", view);
            INDArray expected = eagerHelpersOff(factory, feeds, "out");
            INDArray actual = compiledMlirCpu(factory, feeds, "out", kind + " offset/stepped");
            assertRawBitEqual(expected, actual, kind + " offset/stepped");
        }
    }

    /** A deterministic payload that is also valid for BOOL (0/1 pattern rather than float edge cases). */
    private static INDArray bandInputPayload(DataType dtype, long[] shape) {
        if (dtype != DataType.BOOL) return payloads(dtype, shape);
        int length = Math.toIntExact(Arrays.stream(shape).reduce(1L, (a, b) -> a * b));
        double[] values = new double[length];
        for (int i = 0; i < length; ++i) values[i] = (i % 3 == 0) ? 0.0 : 1.0;
        return Nd4j.createFromArray(values).castTo(DataType.BOOL).reshape(shape);
    }

    /** matrix_band_part's tensor-bound form (3 inputs): lower/upper are live placeholders, not iArgs. */
    private static SameDiff bandTensorBoundGraph(DataType dtype, DataType boundType) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, 4, 6);
        SDVariable lowerBound = sd.placeHolder("lower", boundType);
        SDVariable upperBound = sd.placeHolder("upper", boundType);
        SDVariable output = layout(sd, "matrix_band_part", dtype, new SDVariable[]{x, lowerBound, upperBound});
        sd.updateVariableNameAndReference(output, "out");
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> bandTensorBoundDtypes() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF,
                DataType.INT32, DataType.BOOL})
            for (DataType boundType : new DataType[]{DataType.INT32, DataType.INT64})
                cases.add(Arguments.of(dtype, boundType));
        return cases.build();
    }

    /**
     * matrix_band_part's tensor-bound form (ADR-0145): the bound VALUES are runtime operands, decoded
     * once by {@code kernelspec::describeLayoutContract} and evaluated by every lane through the shared
     * {@code bandLayoutKeep} predicate -- not a per-lane re-derivation of the band equation. This proves
     * the CPU-MLIR lane admits and compiles this form (not a native fallback) for FLOAT/DOUBLE/HALF,
     * plus the task's explicit INT32/BOOL dtype coverage, crossed with INT32 and INT64 bound tensors.
     */
    @ParameterizedTest(name = "band tensor-bounds dtype={0} boundType={1}")
    @MethodSource("bandTensorBoundDtypes")
    void bandTensorBoundsCompileOnMlirCpuWithRawBitParity(DataType dtype, DataType boundType) {
        long[] shape = {4, 6};
        INDArray input = bandInputPayload(dtype, shape).dup('f');
        INDArray lower = Nd4j.scalar(boundType, 1);
        INDArray upper = Nd4j.scalar(boundType, 2);
        Supplier<SameDiff> factory = () -> bandTensorBoundGraph(dtype, boundType);
        Map<String, INDArray> feeds = Map.of("x", input, "lower", lower, "upper", upper);
        String context = "band tensor-bounds " + dtype + " " + boundType;
        INDArray expected = eagerHelpersOff(factory, feeds, "out");
        INDArray actual = compiledMlirCpu(factory, feeds, "out", context);
        assertRawBitEqual(expected, actual, context);
    }

    /**
     * ADR-0145: the runtime guard that rejects an out-of-range tensor bound is evaluated on the host,
     * by the plan's per-call guard check ({@code NativeDynamicShapePlan::
     * checkExternalInputRuntimeGuardsForReplay}, called from executeSegmentWithSpecificBackend for
     * every graph backend), strictly before the compiled kernel runs --
     * so a rejected call raises the exact native REQUIRE_TRUE text, never writes the output, and the
     * segment still shows as compiled by MLIR CPU (a guard failure is a rejection, never a silent
     * fallback to native). Checks the lower bound's message, the upper bound's message, and that a
     * later valid execution on the same compiled segment still produces the correct, bit-exact result.
     */
    @Test
    void tensorBoundRuntimeGuardRaisesTheNativeMessageOnTheCompiledMlirCpuSegment() {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = bandTensorBoundGraph(DataType.FLOAT, DataType.INT32)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray x = payloads(DataType.FLOAT, 4, 6);
            Map<String, INDArray> valid = Map.of("x", x, "lower", Nd4j.scalar(DataType.INT32, 1),
                    "upper", Nd4j.scalar(DataType.INT32, 2));
            sd.output(valid, "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "tensor-bound band warm-up");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int s = 0; s < handle.numSegments(); ++s) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, MLIR_CPU);
                handle.invalidateSegmentCache(s);
            }
            sd.output(valid, "out");
            for (int s = 0; s < handle.numSegments(); ++s) assertEmittedSegment(handle, s);

            long[][] invalidPairs = {{5, 0}, {-1, 7}};
            for (long[] bounds : invalidPairs) {
                String context = "tensor-bound guard " + Arrays.toString(bounds);
                String expected = bounds[0] > 4
                        ? "matrix_band_part: lower diagonal count " + bounds[0]
                                + " should be negative (keep all) or at most 4."
                        : "matrix_band_part: upper diagonal count " + bounds[1]
                                + " should be negative (keep all) or at most 6.";
                Map<String, INDArray> badFeeds = Map.of("x", x, "lower", Nd4j.scalar(DataType.INT32, bounds[0]),
                        "upper", Nd4j.scalar(DataType.INT32, bounds[1]));
                Throwable thrown = assertThrows(RuntimeException.class, () -> sd.output(badFeeds, "out"), context);
                String text = errorText(thrown);
                assertTrue(text.contains(expected), context + ": expected '" + expected + "' in:\n" + text);
                for (int s = 0; s < handle.numSegments(); ++s) assertEmittedSegment(handle, s);
            }

            INDArray recovered = sd.output(valid, "out").get("out").dup();
            INDArray eager = eagerHelpersOff(() -> bandTensorBoundGraph(DataType.FLOAT, DataType.INT32), valid, "out");
            assertRawBitEqual(eager, recovered, "band tensor-bounds recovery after a rejected execution");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static String errorText(Throwable thrown) {
        StringBuilder text = new StringBuilder();
        Throwable current = thrown;
        for (int depth = 0; current != null && depth < 16; depth++) {
            text.append(current.getClass().getName()).append(": ").append(current.getMessage()).append('\n');
            current = current.getCause() == current ? null : current.getCause();
        }
        return text.toString();
    }

    @Test
    void shortNegativePermutationPreservesLeadingUnitDimension() {
        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 1, 4, 6);
            SDVariable out = layout(sd, "permute", DataType.DOUBLE, new SDVariable[]{x}, -1, -2);
            sd.updateVariableNameAndReference(out, "out");
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> feeds = Map.of("x", payloads(DataType.DOUBLE, 1, 4, 6).dup('f'));
        assertRawBitEqual(eagerHelpersOff(factory, feeds, "out"),
                compiledMlirCpu(factory, feeds, "out", "short negative permutation"),
                "short negative permutation");
    }

    @Test
    void negativeAndRankChangingSlicesUseNativeSharedIndexResolution() {
        for (long[] masks : new long[][]{{0, 0, 0, 0, 1}, {0, 0, 0, 1, 0}}) {
            Supplier<SameDiff> factory = () -> {
                SameDiff sd = SameDiff.create();
                SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 4, 6);
                long[] args = masks[4] == 1
                        ? new long[]{0, 0, 0, 0, 1, 2, 0, 3, 6, 1, 2}
                        : new long[]{0, 0, 0, 1, 0, 0, 0, 0, 1, 4, 6, 1, 1, 2};
                SDVariable out = layout(sd, "strided_slice", DataType.DOUBLE, new SDVariable[]{x}, args);
                sd.updateVariableNameAndReference(out, "out");
                sd.setOutputs("out");
                return sd;
            };
            Map<String, INDArray> feeds = Map.of("x", payloads(DataType.DOUBLE, 4, 6));
            assertRawBitEqual(eagerHelpersOff(factory, feeds, "out"),
                    compiledMlirCpu(factory, feeds, "out", "slice masks " + Arrays.toString(masks)),
                    "slice masks " + Arrays.toString(masks));
        }
        Supplier<SameDiff> negative = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 4, 6);
            SDVariable out = layout(sd, "strided_slice", DataType.DOUBLE, new SDVariable[]{x},
                    3, 0, 3, 0, 0, 0, 0, 0, 0, -1, -2);
            sd.updateVariableNameAndReference(out, "out");
            sd.setOutputs("out");
            return sd;
        };
        Map<String, INDArray> feeds = Map.of("x", payloads(DataType.DOUBLE, 4, 6));
        assertRawBitEqual(eagerHelpersOff(negative, feeds, "out"),
                compiledMlirCpu(negative, feeds, "out", "negative-stride slice"), "negative-stride slice");
    }

    private static SameDiff dynamicControlGraph(String kind) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 4, 6);
        SDVariable control = sd.placeHolder("control", DataType.INT64, kind.equals("pad") ? new long[]{2, 2} : new long[]{1});
        SDVariable output;
        if (kind.equals("pad")) {
            SDVariable value = sd.placeHolder("value", DataType.DOUBLE);
            output = layout(sd, "pad", DataType.DOUBLE, new SDVariable[]{x, control, value}, 0);
        } else if (kind.equals("reverse")) output = layout(sd, "reverse", DataType.DOUBLE, new SDVariable[]{x, control});
        else {
            SDVariable axis = sd.constant("axis", Nd4j.createFromArray(-1L));
            output = layout(sd, "roll", DataType.DOUBLE, new SDVariable[]{x, control, axis});
        }
        sd.updateVariableNameAndReference(output, "out");
        sd.setOutputs("out");
        return sd;
    }

    @Test
    void runtimeAndShapeControlsCannotBecomeStaleAtEqualOutputShape() {
        for (String kind : new String[]{"pad", "reverse", "roll"}) {
            boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = dynamicControlGraph(kind)) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                INDArray x = payloads(DataType.DOUBLE, 4, 6);
                for (int iteration = 0; iteration < 4; ++iteration) {
                    INDArray control = kind.equals("pad")
                            ? Nd4j.createFromArray(iteration % 2 == 0 ? new long[][]{{1, 0}, {0, 2}} : new long[][]{{0, 1}, {2, 0}})
                            : Nd4j.createFromArray(kind.equals("reverse") ? (iteration % 2 == 0 ? -1L : 0L) : (long) iteration - 2);
                    Map<String, INDArray> feeds = kind.equals("pad")
                            ? Map.of("x", x, "control", control, "value", Nd4j.scalar(DataType.DOUBLE, iteration % 2 == 0 ? -0.0 : 7.25))
                            : Map.of("x", x, "control", control);
                    INDArray expected = eagerHelpersOff(() -> dynamicControlGraph(kind), feeds, "out");
                    INDArray first = sd.output(feeds, "out").get("out");
                    DspHandle handle = sd.dsp();
                    DspPlanCompilation.requireCompiled(handle, kind);
                    if (iteration == 0) {
                        DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                        for (int s = 0; s < handle.numSegments(); ++s)
                            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, MLIR_CPU);
                    } else {
                        // Check the very first execution after mutation, not just a later replay.
                        // Reapplying an override would itself invalidate captures and hide staleness.
                        assertRawBitEqual(expected, first, kind + " first changed-control execution " + iteration);
                        for (int s = 0; s < handle.numSegments(); ++s) assertEmittedSegment(handle, s);
                    }
                    INDArray actual = sd.output(feeds, "out").get("out");
                    for (int s = 0; s < handle.numSegments(); ++s) assertEmittedSegment(handle, s);
                    assertRawBitEqual(expected, actual, kind + " changed control " + iteration);
                }
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    @Test
    void splitShapeTraitsFollowNativeOptionalControlWiring() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        int valueDependentShape = 1 << 8;
        assertTrue((nativeOps.getOpTraits("split") & valueDependentShape) != 0);
        assertTrue((nativeOps.getOpTraits("split_v") & valueDependentShape) != 0);
        assertFalse(nativeOps.opShapeDependsOnInputValues("split", 1, 1), "default static axis");
        assertFalse(nativeOps.opShapeDependsOnInputValues("split", 1, 2), "explicit static axis");
        assertTrue(nativeOps.opShapeDependsOnInputValues("split", 2, 1), "tensor axis in either position");
        assertFalse(nativeOps.opShapeDependsOnInputValues("split", 2, 2), "iArg axis overrides tensor axis");
        assertTrue(nativeOps.opShapeDependsOnInputValues("split_v", 2, 0), "sizes with default axis");
        assertTrue(nativeOps.opShapeDependsOnInputValues("split_v", 2, 1), "iArg axis never replaces sizes");
        assertTrue(nativeOps.opShapeDependsOnInputValues("split_v", 3, 0), "sizes and tensor axis");
        assertTrue(nativeOps.opShapeDependsOnInputValues("split_v", 3, 1), "ignored tensor axis, live sizes");
    }

    static Stream<Arguments> splitControlCases() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(dtype ->
                Stream.of("split_axis_first", "split_axis_last", "split_v_axis", "split_v_sizes", "split_v_both")
                        .map(kind -> Arguments.of(kind, dtype)));
    }

    private static SameDiff splitControlGraph(String kind, DataType dtype) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, 4, 4);
        boolean variableSizes = kind.equals("split_v_sizes") || kind.equals("split_v_both");
        SDVariable axis = kind.equals("split_v_sizes") ? null : sd.placeHolder("axis", DataType.INT64);
        SDVariable[] inputs;
        String name;
        long[] iArgs;
        if (kind.startsWith("split_axis")) {
            name = "split";
            inputs = kind.endsWith("first") ? new SDVariable[]{axis, x} : new SDVariable[]{x, axis};
            iArgs = new long[]{2};
        } else {
            name = "split_v";
            SDVariable sizes = variableSizes ? sd.placeHolder("sizes", DataType.INT64, 2)
                    : sd.constant("sizes", Nd4j.createFromArray(1L, 3L));
            inputs = axis == null ? new SDVariable[]{x, sizes} : new SDVariable[]{x, sizes, axis};
            iArgs = axis == null ? new long[]{-1} : new long[0];
        }
        DynamicCustomOp op = new DynamicCustomOp(name, sd, inputs) {
            @Override
            public int getNumOutputs() { return 2; }

            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Arrays.asList(dtype, dtype);
            }
        };
        op.addIArgument(iArgs);
        SDVariable[] parts = op.outputVariables();
        sd.updateVariableNameAndReference(parts[0], "out");
        sd.setOutputs("out");
        return sd;
    }

    @ParameterizedTest(name = "first-change {0} {1}")
    @MethodSource("splitControlCases")
    void splitTensorShapeControlsInvalidateOnFirstChangedExecution(String kind, DataType dtype) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        boolean variableSizes = kind.equals("split_v_sizes") || kind.equals("split_v_both");
        try (SameDiff sd = splitControlGraph(kind, dtype);
             INDArray x = payloads(dtype, 4, 4).dup('f');
             INDArray axis = Nd4j.scalar(DataType.INT64, 0);
             INDArray sizes = Nd4j.createFromArray(1L, 3L)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            for (int iteration = 0; iteration < 4; ++iteration) {
                // Mutate the SAME control buffers. Pointer or shape changes must not be
                // necessary to invalidate a plan specialized on the controls' values.
                axis.assign(iteration % 2);
                sizes.putScalar(0, iteration % 2 == 0 ? 1 : 3);
                sizes.putScalar(1, iteration % 2 == 0 ? 3 : 1);
                Map<String, INDArray> feeds = kind.equals("split_v_sizes")
                        ? Map.of("x", x, "sizes", sizes) : variableSizes
                        ? Map.of("x", x, "sizes", sizes, "axis", axis) : Map.of("x", x, "axis", axis);
                INDArray expected = eagerHelpersOff(() -> splitControlGraph(kind, dtype), feeds, "out");
                INDArray first = sd.output(feeds, "out").get("out");
                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, kind);
                if (iteration == 0) {
                    DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                    for (int s = 0; s < handle.numSegments(); ++s)
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, MLIR_CPU);
                } else {
                    // No override, invalidation, clearing or extra warm-up after mutation.
                    assertRawBitEqual(expected, first, kind + " FIRST changed execution " + iteration);
                    assertTrue(handle.numSegments() > 0, kind + ": no compiled segments");
                    for (int s = 0; s < handle.numSegments(); ++s) assertEmittedSegment(handle, s);
                }
                INDArray replay = sd.output(feeds, "out").get("out");
                assertRawBitEqual(expected, replay, kind + " replay " + iteration);
                assertTrue(handle.numSegments() > 0, kind + ": no compiled segments");
                for (int s = 0; s < handle.numSegments(); ++s) assertEmittedSegment(handle, s);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static Environment env() {
        return Nd4j.getEnvironment();
    }

    private static INDArray eagerHelpersOff(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName) {
        Environment env = env();
        boolean previousHelpersAllowed = env.helpersAllowed();
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graphFactory.get()) {
            return sd.output(feeds, outputName).get(outputName).dup();
        } finally {
            env.allowHelpers(previousHelpersAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
        }
    }

    /**
     * Runs {@code graphFactory} through DSP, forces every segment onto the MLIR CPU JIT backend,
     * and returns the output after the override has taken effect -- identical to
     * {@code CpuMlirParallelLoweringTest}'s own helper of the same name.
     */
    private static INDArray compiledMlirCpu(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFactory.get()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            sd.output(feeds, outputName).get(outputName);

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles after invalidate only warms up and compiles the
            // segment (NativeDynamicShapePlan_segments.cpp's invocationSatisfiedByWarmup); it
            // does not itself run the overridden lane. Settle on a call proven to have actually
            // executed the MLIR CPU lane before handing back its output for comparison.
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, outputName).get(outputName).dup(), context);

            boolean compiledByMlir = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                assertEmittedSegment(handle, i);
                compiledByMlir = true;
            }
            assertTrue(compiledByMlir, context + ": segment must be compiled by " + MLIR_CPU
                    + ", not a fallback. Segments: " + backends);
            return actual;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void assertEmittedSegment(DspHandle handle, int segment) {
        String backend = handle.segmentCompiledBackend(segment);
        String audit = handle.segmentCompilationAudit(segment);
        assertTrue(backend != null && backend.contains(MLIR_CPU),
                "segment " + segment + " did not compile in CPU lane: " + backend + " audit=" + audit);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true")
                        && !audit.contains("\"wasCompiled\":false"),
                "every layout slot must be EMITTED, never native-supplied: " + audit);
    }

    private static void assertRawBitEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio();
            ByteBuffer ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int i = 0; i < bytes; ++i)
                assertEquals(eb.get(i), ab.get(i), context + ": raw storage byte " + i);
        }
    }

    private static INDArray fill(long... shape) {
        long total = 1;
        for (long s : shape) total *= s;
        float[] values = new float[(int) total];
        for (int i = 0; i < values.length; i++) {
            values[i] = 1000.0f + ((i * 7) % 11) * 0.0625f + (i % 5) * 0.001f;
        }
        return Nd4j.createFromArray(values).reshape(shape);
    }

    // ── PERMUTE / TRANSPOSE (emitPermuteCopy) ─────────────────────────────────────────────

    private static SameDiff permuteGraph(long rows, long cols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, cols);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        sd.permute("out", v, 1, 0);
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> permuteShapes() {
        return Stream.of(Arguments.of(17L, 9L), Arguments.of(64L, 32L), Arguments.of(1L, 100L));
    }

    @ParameterizedTest(name = "rows={0} cols={1}")
    @MethodSource("permuteShapes")
    void permuteTransposeBitExact(long rows, long cols) {
        INDArray x = fill(rows, cols);
        String ctx = "PERMUTE rows=" + rows + " cols=" + cols;
        INDArray expected = eagerHelpersOff(() -> permuteGraph(rows, cols), Map.of("x", x), "out");
        INDArray actual = compiledMlirCpu(() -> permuteGraph(rows, cols), Map.of("x", x), "out", ctx);
        assertRawBitEqual(expected, actual, ctx);
    }

    // ── 'f'-order input, same PERMUTE graph (emitPermuteCopy against genuine F-order strides) ────

    @ParameterizedTest(name = "rows={0} cols={1}")
    @MethodSource("permuteShapes")
    void fortranOrderInputBitExact(long rows, long cols) {
        INDArray x = fill(rows, cols).dup('f');
        assertEquals('f', x.ordering(), "fixture must be genuinely F-order");
        String ctx = "F-ORDER-input rows=" + rows + " cols=" + cols;
        INDArray expected = eagerHelpersOff(() -> permuteGraph(rows, cols), Map.of("x", x), "out");
        INDArray actual = compiledMlirCpu(() -> permuteGraph(rows, cols), Map.of("x", x), "out", ctx);
        assertRawBitEqual(expected, actual, ctx);
    }

    // ── RESHAPE of a non-contiguous view (emitFlatCopy honoring the input's own strides) ─────────

    private static SameDiff reshapeGraph(long n, long outRows, long outCols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, n);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        sd.reshape("out", v, outRows, outCols);
        sd.setOutputs("out");
        return sd;
    }

    /** A genuinely non-contiguous, stride-2 view: column 0 of an [n, 2] array. */
    private static INDArray strideTwoView(long n) {
        INDArray base = fill(n, 2L);
        INDArray view = base.get(NDArrayIndex.all(), NDArrayIndex.point(0));
        return view;
    }

    static Stream<Arguments> reshapeViewCases() {
        return Stream.of(Arguments.of(12L, 3L, 4L), Arguments.of(60L, 6L, 10L), Arguments.of(96L, 8L, 12L));
    }

    @ParameterizedTest(name = "n={0} outRows={1} outCols={2}")
    @MethodSource("reshapeViewCases")
    void reshapeNonContiguousViewBitExact(long n, long outRows, long outCols) {
        INDArray x = strideTwoView(n);
        assertEquals(2, x.stride(0), "fixture n=" + n + ": expected a stride-2 non-contiguous view");
        String ctx = "RESHAPE-view n=" + n;
        INDArray expected = eagerHelpersOff(() -> reshapeGraph(n, outRows, outCols), Map.of("x", x), "out");
        INDArray actual = compiledMlirCpu(() -> reshapeGraph(n, outRows, outCols), Map.of("x", x), "out", ctx);
        assertRawBitEqual(expected, actual, ctx);
    }

    // ── UNSTACK (the lane's only multi-output DATA_MOVEMENT row) ──────────────────────────────────

    private static SameDiff unstackGraph(long outer, long axisLen, long inner, String[] names) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, outer, axisLen, inner);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        sd.unstack(names, v, 1, (int) axisLen);
        sd.setOutputs(names);
        return sd;
    }

    static Stream<Arguments> unstackShapes() {
        return Stream.of(Arguments.of(5L, 3L, 7L), Arguments.of(2L, 6L, 4L));
    }

    @ParameterizedTest(name = "outer={0} axisLen={1} inner={2}")
    @MethodSource("unstackShapes")
    void unstackBitExact(long outer, long axisLen, long inner) {
        INDArray x = fill(outer, axisLen, inner);
        Map<String, INDArray> feeds = Map.of("x", x);
        String[] names = new String[(int) axisLen];
        for (int i = 0; i < axisLen; i++) names[i] = "out" + i;
        String ctx = "UNSTACK outer=" + outer + " axisLen=" + axisLen + " inner=" + inner;

        boolean prevHelpers = env().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        INDArray[] expected = new INDArray[(int) axisLen];
        env().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = unstackGraph(outer, axisLen, inner, names)) {
            Map<String, INDArray> out = sd.output(feeds, names);
            for (int i = 0; i < axisLen; i++) expected[i] = out.get(names[i]).dup();
        } finally {
            env().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = unstackGraph(outer, axisLen, inner, names)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            sd.output(feeds, names);
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, ctx);
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call that first recompiles after invalidate only warms up and compiles the
            // segment; it does not itself run the overridden lane. Settle on a call proven to
            // have actually executed the MLIR CPU lane before comparing outputs.
            Map<String, INDArray> out = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, names), ctx);

            boolean compiledByMlir = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                assertEmittedSegment(handle, i);
                compiledByMlir = true;
            }
            assertTrue(compiledByMlir, ctx + ": segment must be compiled by " + MLIR_CPU
                    + ", not a fallback. Segments: " + backends);

            for (int i = 0; i < axisLen; i++) {
                assertRawBitEqual(expected[i], out.get(names[i]).dup(), ctx + " output " + i);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── REPEAT (uniform and non-uniform repeats.size() encodings) ─────────────────────────────────

    private static SameDiff repeatGraph(long axisLen, long inner, long[] repeats, int axis) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, axisLen, inner);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        SDVariable repeatsVar = sd.constant("repeats", Nd4j.createFromArray(repeats));
        sd.repeat("out", v, repeatsVar, axis);
        sd.setOutputs("out");
        return sd;
    }

    @Test
    void repeatUniformBitExact() {
        long axisLen = 5, inner = 4;
        long[] repeats = {3L};
        INDArray x = fill(axisLen, inner);
        String ctx = "REPEAT-uniform axisLen=" + axisLen;
        INDArray expected = eagerHelpersOff(() -> repeatGraph(axisLen, inner, repeats, 0), Map.of("x", x), "out");
        INDArray actual = compiledMlirCpu(() -> repeatGraph(axisLen, inner, repeats, 0), Map.of("x", x), "out", ctx);
        assertRawBitEqual(expected, actual, ctx);
    }

    @Test
    void repeatNonUniformBitExact() {
        long axisLen = 4, inner = 3;
        long[] repeats = {1L, 3L, 2L, 4L};
        INDArray x = fill(axisLen, inner);
        String ctx = "REPEAT-nonuniform axisLen=" + axisLen;
        INDArray expected = eagerHelpersOff(() -> repeatGraph(axisLen, inner, repeats, 0), Map.of("x", x), "out");
        INDArray actual = compiledMlirCpu(() -> repeatGraph(axisLen, inner, repeats, 0), Map.of("x", x), "out", ctx);
        assertRawBitEqual(expected, actual, ctx);
    }

    // ── SLICE / STRIDED_SLICE (begin + general positive stride per axis) ─────────────────────────

    private static SameDiff stridedSliceGraph(long rows, long cols, long[] begin, long[] end, long[] strides) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, cols);
        SDVariable v = x.mul("scaled", 1.5).add("shifted", 0.25);
        sd.stridedSlice("out", v, begin, end, strides);
        sd.setOutputs("out");
        return sd;
    }

    static Stream<Arguments> stridedSliceCases() {
        return Stream.of(
                Arguments.of(10L, 12L, new long[]{0, 0}, new long[]{10, 12}, new long[]{1, 1}),
                Arguments.of(10L, 12L, new long[]{2, 0}, new long[]{10, 12}, new long[]{2, 1}),
                Arguments.of(10L, 12L, new long[]{1, 3}, new long[]{9, 11}, new long[]{3, 2}));
    }

    @ParameterizedTest(name = "begin={2}")
    @MethodSource("stridedSliceCases")
    void stridedSliceBitExact(long rows, long cols, long[] begin, long[] end, long[] strides) {
        INDArray x = fill(rows, cols);
        String ctx = "STRIDED_SLICE begin=" + Arrays.toString(begin) + " end=" + Arrays.toString(end)
                + " strides=" + Arrays.toString(strides);
        INDArray expected = eagerHelpersOff(() -> stridedSliceGraph(rows, cols, begin, end, strides),
                Map.of("x", x), "out");
        INDArray actual = compiledMlirCpu(() -> stridedSliceGraph(rows, cols, begin, end, strides),
                Map.of("x", x), "out", ctx);
        assertRawBitEqual(expected, actual, ctx);
    }
}
