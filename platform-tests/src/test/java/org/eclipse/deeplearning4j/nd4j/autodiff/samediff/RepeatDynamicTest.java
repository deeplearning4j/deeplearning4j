/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.ShapeCacheKey;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.shape.Repeat;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.IOException;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Tag(TagNames.VULKAN)
class RepeatDynamicTest extends BaseNd4jTestWithBackends {
    private static Stream<Arguments> countCases() {
        return BACKENDS.stream().flatMap(b -> Stream.of(false, true).flatMap(computed ->
                Stream.of(0, 1, -1).flatMap(axis -> Stream.of(false, true).map(scalar ->
                        Arguments.of(b, computed, axis, scalar)))));
    }

    @ParameterizedTest
    @MethodSource("countCases")
    void runtimeCountsAndLegacyParity(Nd4jBackend backend, boolean computed, int axis, boolean scalar) throws IOException {
        INDArray input = Nd4j.createFromArray(1., 2., 3., 4., 5., 6.).reshape(2, 3);
        int normalized = axis < 0 ? input.rank() + axis : axis;
        long[] counts = scalar ? new long[]{2} : normalized == 0 ? new long[]{1, 2} : new long[]{2, 0, 1};
        INDArray countArray = scalar ? Nd4j.scalar(DataType.LONG, counts[0]) : Nd4j.createFromArray(counts);
        INDArray expected = reference(input, counts, axis);
        Repeat tensor = new Repeat(new INDArray[]{input, countArray}, null, axis);
        assertEquals(expected, Nd4j.exec(tensor)[0]);
        Repeat legacy = new Repeat(new INDArray[]{input}, null, axis);
        legacy.addIArgument(counts);
        legacy.addIArgument(axis);
        assertEquals(expected, Nd4j.exec(legacy)[0]);
        assertEquals(expected, Nd4j.exec(new Repeat(input, countArray, axis))[0]);

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, -1);
            SDVariable c = scalar ? sd.placeHolder("counts", DataType.LONG)
                    : sd.placeHolder("counts", DataType.LONG, -1);
            SDVariable runtime = computed ? c.add(1) : c;
            if (computed) assertEquals(VariableType.ARRAY, runtime.getVariableType());
            SDVariable out = sd.repeat(x, runtime, axis);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", input);
            feeds.put("counts", computed ? countArray.sub(1) : countArray);
            assertEquals(expected, sd.outputSingle(feeds, out.name()));
            assertEquals(2, sd.getVariableOutputOp(out.name()).args().length);
            try (SameDiff restored = SameDiff.fromFlatBuffers(sd.asFlatBuffers(false))) {
                assertEquals(expected, restored.outputSingle(feeds, out.name()));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void stridedDataAndCountsAndEmptyResults(Nd4jBackend backend) {
        INDArray parent = Nd4j.linspace(DataType.DOUBLE, 1, 24, 24).reshape(4, 6);
        INDArray input = parent.get(NDArrayIndex.interval(1, 4), NDArrayIndex.interval(0, 2, 6));
        INDArray countsParent = Nd4j.createFromArray(2L, 99L, 0L, 99L, 1L, 99L);
        INDArray counts = countsParent.get(NDArrayIndex.interval(0, 2, 6));
        Repeat tensor = new Repeat(new INDArray[]{input, counts}, null, -1);
        assertEquals(reference(input, new long[]{2, 0, 1}, -1), Nd4j.exec(tensor)[0]);
        INDArray f = input.dup('f');
        assertEquals(reference(f, new long[]{1, 2, 0}, 0),
                Nd4j.exec(new Repeat(new INDArray[]{f, Nd4j.createFromArray(1, 2, 0)}, null, 0))[0]);
        INDArray empty = Nd4j.exec(new Repeat(new INDArray[]{f, Nd4j.scalar(DataType.INT, 0)}, null, -1))[0];
        assertArrayEquals(new long[]{3, 0}, empty.shape());
        assertEquals(DataType.DOUBLE, empty.dataType());
        assertThrows(Exception.class, () -> Nd4j.exec(new Repeat(
                new INDArray[]{f, Nd4j.createFromArray(-1, 1, 1)}, null, 0)));
        assertThrows(Exception.class, () -> Nd4j.exec(new Repeat(
                new INDArray[]{f, Nd4j.createFromArray(1., 1., 1.)}, null, 0)));
        assertThrows(Exception.class, () -> Nd4j.exec(new Repeat(
                new INDArray[]{f, Nd4j.createFromArray(1, 2)}, null, 0)));
        assertThrows(Exception.class, () -> Nd4j.exec(new Repeat(
                new INDArray[]{f, Nd4j.createFromArray(1)}, null, 2)));
        assertThrows(Exception.class, () -> Nd4j.exec(new Repeat(
                new INDArray[]{f, Nd4j.scalar(DataType.INT, 1)},
                new INDArray[]{Nd4j.create(DataType.FLOAT, 3, 3)}, 0)));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void longShapeExtentAndLegacySerialization(Nd4jBackend backend) throws IOException {
        Repeat large = new Repeat(new INDArray[]{Nd4j.createFromArray(1., 2.),
                Nd4j.createFromArray((long) Integer.MAX_VALUE, 2L)}, null, 0);
        assertEquals((long) Integer.MAX_VALUE + 2, large.calculateOutputShape().get(0).getLong(1));
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, -1);
            Repeat legacy = new Repeat(sd, new SDVariable[]{x}, -1);
            legacy.addIArgument(2, 0, 1, -1);
            SDVariable out = legacy.outputVariable();
            INDArray input = Nd4j.createFromArray(1., 2., 3., 4., 5., 6.).reshape(2, 3);
            try (SameDiff restored = SameDiff.fromFlatBuffers(sd.asFlatBuffers(false))) {
                assertEquals(reference(input, new long[]{2, 0, 1}, -1),
                        restored.outputSingle(Collections.singletonMap("x", input), out.name()));
            }
        }
    }

    private static Stream<Arguments> replanningCases() {
        return BACKENDS.stream().flatMap(b -> Stream.of(false, true).map(computed -> Arguments.of(b, computed)));
    }

    @ParameterizedTest
    @MethodSource("replanningCases")
    void countsValuesRekeyDspEvenWhenOutputShapeIsUnchanged(Nd4jBackend backend, boolean computed) throws Exception {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, -1);
            SDVariable c = sd.placeHolder("counts", DataType.LONG, -1);
            SDVariable out = sd.repeat(x, computed ? c.add(1) : c, -1).mul("out", 1.0);
            INDArray input = Nd4j.createFromArray(1., 2., 3., 4., 5., 6.).reshape(2, 3);
            INDArray counts = Nd4j.createFromArray(2L, 0L, 1L);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", input);
            feeds.put("counts", counts);
            ShapeCacheKey previousKey = null;
            long[][] variations = {{2, 0, 1}, {1, 2, 0}, {1, 1, 3}, {2, 0, 1}};
            for (long[] values : variations) {
                counts.assign(computed ? Nd4j.createFromArray(values).sub(1) : Nd4j.createFromArray(values));
                for (int iteration = 0; iteration < 8; iteration++) {
                    assertEquals(reference(input, values, -1), sd.outputSingle(feeds, out.name()));
                    assertTrue(sd.dsp().isCompiled(), sd.dsp().planSummary());
                }
                ShapeCacheKey current = repeatShapeKey(input, counts, -1);
                if (previousKey != null) assertNotEquals(previousKey, current, "Counts must change shape-cache identity");
                previousKey = current;
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static Stream<Arguments> longControls() {
        return BACKENDS.stream().flatMap(b -> Stream.of(DataType.SHORT, DataType.INT, DataType.LONG)
                .flatMap(dtype -> Stream.of(33, 97).map(length -> Arguments.of(b, dtype, length))));
    }

    @ParameterizedTest
    @MethodSource("longControls")
    void declaredCountsAreKeyedAtEveryLengthAndIntegerWidth(Nd4jBackend backend, DataType dtype, int length) throws Exception {
        assertTrue(OpTraits.shapeDependsOnInputValues("repeat", 2, 1));
        assertFalse(OpTraits.shapeDependsOnInputValues("repeat", 1, 2));
        assertTrue(OpTraits.isShapeValueControlInput("repeat", 1, 2, 1, new boolean[0], dtype, length));
        assertFalse(OpTraits.isShapeValueControlInput("repeat", 0, 2, 1, new boolean[0], DataType.LONG, 3));
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1);
            SDVariable c = sd.placeHolder("counts", dtype, -1);
            SDVariable y = sd.repeat(x, c, 0).mul("out", 1.0);
            INDArray data = Nd4j.linspace(DataType.FLOAT, 1, length, length);
            INDArray counts = Nd4j.ones(dtype, length);
            long[] values = new long[length];
            Arrays.fill(values, 1L);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", data);
            feeds.put("counts", counts);
            for (int iteration = 0; iteration < 8; iteration++) {
                assertEquals(reference(data, values, 0), sd.outputSingle(feeds, y.name()));
            }
            assertTrue(sd.dsp().isCompiled(), sd.dsp().planSummary());
            ShapeCacheKey originalKey = repeatShapeKey(data, counts, 0);
            counts.putScalar(0, 0);
            counts.putScalar(length - 1, 2);
            values[0] = 0;
            values[length - 1] = 2;
            for (int iteration = 0; iteration < 8; iteration++) {
                assertEquals(reference(data, values, 0), sd.outputSingle(feeds, y.name()));
            }
            assertNotEquals(originalKey, repeatShapeKey(data, counts, 0));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest
    @MethodSource("countCases")
    void firstAndSecondOrderGradientChecks(Nd4jBackend backend, boolean computed, int axis, boolean scalar) {
        DataType oldFloat = Nd4j.defaultFloatingPointType();
        DataType oldDefault = Nd4j.dataType();
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        try {
            INDArray data = Nd4j.createFromArray(.2, .4, .6, .8, 1., 1.2).reshape(2, 3);
            long[] values = scalar ? new long[]{2} : axis == 0 ? new long[]{1, 2} : new long[]{2, 0, 1};
            INDArray counts = scalar ? Nd4j.scalar(DataType.LONG, 2) : Nd4j.createFromArray(values);
            Map<String, INDArray> feeds = Collections.singletonMap("counts", computed ? counts.sub(1) : counts);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.var("x", data.dup());
                SDVariable c = scalar ? sd.placeHolder("counts", DataType.LONG)
                        : sd.placeHolder("counts", DataType.LONG, -1);
                SDVariable y = sd.repeat(x, computed ? c.add(1) : c, axis);
                sd.setLossVariables(y.mul(y).sum());
                assertTrue(GradCheckUtil.checkGradients(sd, feeds));
                assertEquals(weighted(data.mul(2), values, axis), sd.calculateGradients(feeds, "x").get("x"));
            }
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.var("x", data.dup());
                SDVariable c = scalar ? sd.placeHolder("counts", DataType.LONG)
                        : sd.placeHolder("counts", DataType.LONG, -1);
                Repeat op = new Repeat(sd, x, computed ? c.add(1) : c, axis);
                SDVariable y = op.outputVariable();
                // d(sum(y^3))/dx, differentiated once more by the gradient checker.
                SDVariable first = op.doDiff(Collections.singletonList(y.mul(y).mul(3))).get(0);
                sd.setLossVariables(first.sum());
                assertTrue(GradCheckUtil.checkGradients(sd, feeds));
                KernelCatalogComparison.assertBitExact("parity", weighted(data.mul(6), values, axis), sd.calculateGradients(feeds, "x").get("x"));
            }
        } finally {
            Nd4j.setDefaultDataTypes(oldDefault, oldFloat);
        }
    }

    @ParameterizedTest
    @MethodSource("replanningCases")
    void rankThreeLegacyAndTensorGradients(Nd4jBackend backend, boolean tensorCounts) {
        DataType oldFloat = Nd4j.defaultFloatingPointType();
        DataType oldDefault = Nd4j.dataType();
        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        try {
            for (int order = 1; order <= 2; order++) {
                try (SameDiff sd = SameDiff.create()) {
                    SDVariable x = sd.placeHolder("x", DataType.DOUBLE, -1, -1, -1);
                    Repeat op;
                    Map<String, INDArray> feeds = new HashMap<>();
                    if (tensorCounts) {
                        SDVariable counts = sd.placeHolder("counts", DataType.LONG, -1);
                        op = new Repeat(sd, x, counts.add(1), -2);
                        feeds.put("counts", Nd4j.createFromArray(1L, -1L, 0L));
                    } else {
                        op = new Repeat(sd, new SDVariable[]{x}, -2);
                        op.addIArgument(2, 0, 1, -2);
                    }
                    SDVariable y = op.outputVariable();
                    SDVariable first = op.doDiff(Collections.singletonList(y.mul(y).mul(3))).get(0);
                    sd.setLossVariables(order == 1 ? y.mul(y).mul(y).sum() : first.sum());
                    for (long[] shape : new long[][]{{2, 3, 2}, {1, 3, 4}}) {
                        INDArray data = Nd4j.linspace(DataType.DOUBLE, .1, 1.2, 12).reshape(shape);
                        feeds.put("x", data);
                        assertTrue(GradCheckUtil.checkGradients(sd, feeds));
                        INDArray expected = weighted(order == 1 ? data.mul(data).mul(3) : data.mul(6),
                                new long[]{2, 0, 1}, -2);
                        KernelCatalogComparison.assertBitExact("parity", expected, sd.calculateGradients(feeds, "x").get("x"));
                    }
                }
            }
        } finally {
            Nd4j.setDefaultDataTypes(oldDefault, oldFloat);
        }
    }

    private static Stream<Arguments> lanes() {
        return BACKENDS.stream().flatMap(b -> Stream.of(LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON,
                LaneUnderTest.VULKAN).flatMap(lane -> Stream.of(false, true)
                        .flatMap(scalar -> Stream.of(false, true)
                                .map(computed -> Arguments.of(b, lane, scalar, computed)))));
    }

    @ParameterizedTest
    @MethodSource("lanes")
    void tensorCountsRunInSharedLayoutLanes(Nd4jBackend backend, LaneUnderTest lane, boolean scalar, boolean computed) {
        lane.requireRunnable();
        assumeTrue(lane != LaneUnderTest.CPU_MLIR || Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU,
                "CPU-MLIR requires the native CPU artifact");
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restore = lane.applyEnvironment();
        DspDiagnostics.clear();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable c = scalar ? sd.placeHolder("counts", DataType.LONG)
                    : sd.placeHolder("counts", DataType.LONG, 3);
            SDVariable y = sd.repeat(x, computed ? c.add(1) : c, -1).mul("out", 1.0);
            INDArray data = Nd4j.createFromArray(1f, 2f, 3f, 4f, 5f, 6f).reshape(2, 3);
            Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", data);
            INDArray counts = scalar ? Nd4j.scalar(DataType.LONG, 2) : Nd4j.createFromArray(2L, 0L, 1L);
            if (computed) counts.subi(1);
            feeds.put("counts", counts);
            INDArray expected = reference(data, scalar ? new long[]{2} : new long[]{2, 0, 1}, -1);
            assertEquals(expected, sd.outputSingle(feeds, y.name()));
            DspHandle handle = sd.dsp();
            assertTrue(handle.isCompiled(), handle.planSummary());
            if (lane != LaneUnderTest.VULKAN) {
                String target = lane == LaneUnderTest.CPU_MLIR ? "MLIR CPU JIT"
                        : Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU";
                handle.setBackendPriority(target);
                assertTrue(handle.numSegments() > 0);
                for (int segment = 0; segment < handle.numSegments(); segment++) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), segment, target);
                }
            }
            for (int iteration = 0; iteration < 16; iteration++) {
                assertEquals(expected, sd.outputSingle(feeds, y.name()));
            }
            lane.assertEmittedInLane(sd.dsp(), "repeat", DspDiagnostics.getJsonReport(), lane.name());
            DspDiagnostics.clear();
            if (scalar) counts.assign(computed ? 2 : 3);
            else counts.assign(computed ? Nd4j.createFromArray(0L, 1L, -1L) : Nd4j.createFromArray(1L, 2L, 0L));
            expected = reference(data, scalar ? new long[]{3} : new long[]{1, 2, 0}, -1);
            for (int iteration = 0; iteration < 16; iteration++) {
                assertEquals(expected, sd.outputSingle(feeds, y.name()));
            }
            lane.assertEmittedInLane(sd.dsp(), "repeat", DspDiagnostics.getJsonReport(), lane.name());
            if (lane == LaneUnderTest.TRITON) {
                assertTrue(Stream.iterate(0, i -> i + 1).limit(sd.dsp().numSegments())
                        .anyMatch(i -> sd.dsp().segmentCompiledBackend(i).contains("Triton")));
            }
        } finally {
            restore.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static ShapeCacheKey repeatShapeKey(INDArray data, INDArray counts, int axis) throws Exception {
        try (OpContext context = Nd4j.getExecutioner().buildContext()) {
            context.setInputArray(0, data);
            context.setInputArray(1, counts);
            context.setIArguments(axis);
            return ShapeCacheKey.fromOpContext("repeat", context, false, null, true);
        }
    }

    private static INDArray reference(INDArray data, long[] counts, int axis) {
        int normalized = axis < 0 ? data.rank() + axis : axis;
        long[] outShape = data.shape().clone();
        outShape[normalized] = counts.length == 1 ? counts[0] * data.size(normalized) : Arrays.stream(counts).sum();
        INDArray out = Nd4j.create(data.dataType(), outShape);
        long[] coordinates = new long[data.rank()];
        for (long linear = 0; linear < out.length(); linear++) {
            long remaining = linear;
            for (int dimension = coordinates.length - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % outShape[dimension];
                remaining /= outShape[dimension];
            }
            long position = coordinates[normalized];
            if (counts.length == 1) {
                coordinates[normalized] /= counts[0];
            } else {
                int inputPosition = 0;
                while (position >= counts[inputPosition]) position -= counts[inputPosition++];
                coordinates[normalized] = inputPosition;
            }
            out.putScalar(linear, data.getDouble(coordinates));
        }
        return out;
    }

    private static INDArray weighted(INDArray data, long[] counts, int axis) {
        int normalized = axis < 0 ? data.rank() + axis : axis;
        INDArray out = data.dup();
        long[] coordinates = new long[data.rank()];
        for (long linear = 0; linear < data.length(); linear++) {
            long remaining = linear;
            for (int dimension = coordinates.length - 1; dimension >= 0; dimension--) {
                coordinates[dimension] = remaining % data.size(dimension);
                remaining /= data.size(dimension);
            }
            long count = counts[counts.length == 1 ? 0 : (int) coordinates[normalized]];
            out.putScalar(coordinates, count * data.getDouble(coordinates));
        }
        return out;
    }
}
