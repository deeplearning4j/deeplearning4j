/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.TestReporter;
import org.junit.jupiter.api.parallel.Isolated;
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
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.indexing.INDArrayIndex;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Strict INDEX_READ MAP and vendor DELEGATE parity, including storage bits and replay. */
@Isolated("Changes the process-wide DSP/helper switches and diagnostics")
class GatherCentralLaneParityTest {
    private static final DataType[] DATA = {DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT,
            DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64,
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final LaneUnderTest[] LANES = {LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON,
            LaneUnderTest.VULKAN, LaneUnderTest.OPENVINO, LaneUnderTest.MLX, LaneUnderTest.ONEDNN_GRAPH};
    // Expected-decline table: absence is an artifact/SDK condition, never a row/dtype filter.
    // Every absent cell is reported by JUnit; any decline on an installed emitting lane fails.
    private static final Map<LaneUnderTest, String> ABSENT = Map.of(
            LaneUnderTest.CPU_MLIR, "CPU-MLIR requires the CPU artifact and its registered catalog lane",
            LaneUnderTest.TRITON, "Triton lane is absent from this artifact's catalog",
            LaneUnderTest.VULKAN, "Vulkan requires the Vulkan artifact and device",
            LaneUnderTest.OPENVINO, "OpenVINO requires the CPU artifact and its registered SDK lane",
            LaneUnderTest.MLX, "MLX requires the CPU artifact and its registered SDK lane",
            LaneUnderTest.ONEDNN_GRAPH, "oneDNN Graph requires the CPU artifact and its registered SDK lane");
    static Stream<Arguments> cells() {
        List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType data : DATA)
                for (DataType index : new DataType[]{DataType.INT, DataType.LONG})
                    for (int axis : new int[]{-3, -1, 0, 1, 2})
                        for (String layout : new String[]{"c", "f", "stepped"})
                            cells.add(Arguments.of(lane, data, index, axis, layout));
        return cells.stream();
    }

    private static volatile String cachedGatherSweepReport;

    private static String gatherSweepReport() {
        String report = cachedGatherSweepReport;
        if (report == null) {
            report = Nd4j.getNativeOps().kernelSpecRowSweepReport("gather");
            cachedGatherSweepReport = report;
        }
        return report;
    }

    private static boolean present(LaneUnderTest lane, TestReporter reporter) {
        String report = gatherSweepReport();
        boolean present = report.contains("COVERAGE " + lane.coverageEngineName + " ");
        boolean cpuLane = lane == LaneUnderTest.CPU_MLIR || lane == LaneUnderTest.OPENVINO
                || lane == LaneUnderTest.MLX || lane == LaneUnderTest.ONEDNN_GRAPH;
        if (cpuLane && !Nd4j.getEnvironment().isCPU()) present = false;
        if (lane == LaneUnderTest.VULKAN) present = lane.runnableHere();
        if (!present) {
            assertNotNull(ABSENT.get(lane), "An absent lane needs an explicit expected-decline row");
            reporter.publishEntry("expected-decline", lane + ": " + ABSENT.get(lane));
        }
        return present;
    }

    private static INDArray data(DataType type, String layout) {
        long[] values = new long[120];
        for (int i = 0; i < values.length; ++i)
            values[i] = (type == DataType.LONG || type == DataType.UINT64) && i % 3 != 0
                    ? (1L << 54) + 17L * i : i % 19 - 7;
        INDArray storage;
        if (type.isFPType()) {
            double[] floating = new double[values.length];
            for (int i = 0; i < floating.length; ++i) floating[i] = values[i];
            floating[1] = -0.0;
            floating[3] = Double.POSITIVE_INFINITY;
            floating[5] = Double.NEGATIVE_INFINITY;
            floating[7] = Double.longBitsToDouble(0x7ff8000000000042L);
            storage = Nd4j.createFromArray(floating).castTo(type);
        } else storage = Nd4j.createFromArray(values).castTo(type);
        INDArray parent = storage.reshape(3, 4, 10);
        INDArray array = parent.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 10));
        return "stepped".equals(layout) ? array : array.dup(layout.charAt(0));
    }

    private static INDArray ids(DataType type, boolean invalid) {
        // Nonzero offset and non-unit stride, independent of the data layout.
        INDArray parent = type == DataType.INT
                ? Nd4j.createFromArray(9, invalid ? -1 : 2, 9, 0, 9, 1, 9)
                : Nd4j.createFromArray(9L, invalid ? -1L : 2L, 9L, 0L, 9L, 1L, 9L);
        return parent.get(NDArrayIndex.interval(1, 2, 6));
    }

    private static INDArray eager(String row, INDArray data, INDArray ids, long[] args, boolean checked,
                                  boolean helpers) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(helpers);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return Nd4j.exec(DynamicCustomOp.builder(row)
                    .addInputs(ids == null ? new INDArray[]{data} : new INDArray[]{data, ids}).addIntegerArguments(args)
                    .addBooleanArguments(checked).build())[0].dup('c');
        } finally {
            env.allowHelpers(previous);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void exact(INDArray expected, INDArray actual, String cell) {
        assertEquals(expected.dataType(), actual.dataType(), cell);
        assertArrayEquals(expected.shape(), actual.shape(), cell);
        try (INDArray a = expected.dup('c'); INDArray b = actual.dup('c')) {
            assertArrayEquals(a.data().asBytes(), b.data().asBytes(), cell + " storage bits");
        }
    }

    private static SDVariable graph(SameDiff sd, String row, INDArray data, INDArray ids,
                                     long[] args, boolean checked) {
        SDVariable x = sd.placeHolder("data", data.dataType(), data.shape());
        SDVariable[] inputs = ids == null ? new SDVariable[]{x}
                : new SDVariable[]{x, sd.placeHolder("ids", ids.dataType(), ids.shape())};
        DynamicCustomOp op = new DynamicCustomOp(row, sd, inputs) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> types) {
                return List.of(types.get(0));
            }
        };
        op.addIArgument(args);
        op.addBArgument(checked);
        return sd.updateVariableNameAndReference(op.outputVariable(), "out");
    }

    private static void parity(LaneUnderTest lane, String row, INDArray data, INDArray indices,
                                long[] args, boolean checked, String cell, TestReporter reporter) {
        if (!present(lane, reporter)) return;
        INDArray expected = eager(row, data, indices, args, checked, false);
        // A call the lane does not take runs the native op (ADR-0168, "Acceptance and coverage"):
        // there is nothing to prove for it, and no decline is expected or matched by its text.
        String verdict = lane.coverageVerdict(row, data.dataType());
        if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) {
            reporter.publishEntry("native", cell + ": the lane does not take this call (" + verdict + ")");
            return;
        }
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restore = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            graph(sd, row, data, indices, args, checked);
            sd.setGraphExecutionMode(lane.mode);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            Map<String, INDArray> feed = indices == null ? Map.of("data", data) : Map.of("data", data, "ids", indices);
            Supplier<INDArray> call = () -> sd.output(feed, "out").get("out");
            INDArray actual = lane.executeInLane(sd, call, cell);
            exact(expected, actual, cell);
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), cell);
            for (int replay = 0; replay < 3; ++replay) exact(expected, call.get(), cell + " replay=" + replay);
            if (checked && indices != null) {
                INDArray bad = ids(indices.dataType(), true);
                assertThrows(RuntimeException.class, () -> eager(row, data, bad, args, true, false), cell);
                assertThrows(RuntimeException.class,
                        () -> sd.output(Map.of("data", data, "ids", bad), "out"), cell + " checked replay");
            }
        } finally {
            restore.run();
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    @ParameterizedTest(name = "{0} {1} ids={2} axis={3} layout={4}")
    @MethodSource("cells")
    void gatherBitExact(LaneUnderTest lane, DataType type, DataType index, int axis, String layout,
                        TestReporter reporter) {
        String cell = lane + " gather " + type + " " + index + " axis=" + axis + " " + layout;
        parity(lane, "gather", data(type, layout), ids(index, false), new long[]{axis}, true, cell, reporter);
        parity(lane, "gather", data(type, layout), ids(index, true), new long[]{axis}, false,
                cell + " zero-fill-negative", reporter);
        INDArray upper = index == DataType.LONG
                ? Nd4j.createFromArray(Long.MAX_VALUE, Long.MIN_VALUE, 1L)
                : Nd4j.createFromArray(Integer.MAX_VALUE, Integer.MIN_VALUE, 1);
        parity(lane, "gather", data(type, layout), upper, new long[]{axis}, false,
                cell + " zero-fill-upper", reporter);
    }

    static Stream<Arguments> literalCells() {
        List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType type : DATA)
                for (int axis : new int[]{0, 1, 2}) cells.add(Arguments.of(lane, type, axis));
        return cells.stream();
    }

    @ParameterizedTest(name = "{0} literal INT64 {1} axis={2}")
    @MethodSource("literalCells")
    void fullWidthLiteralRead(LaneUnderTest lane, DataType type, int axis, TestReporter reporter) {
        parity(lane, "gather", data(type, "stepped"), null,
                new long[]{axis, Long.MAX_VALUE, Long.MIN_VALUE, 1L}, false,
                lane + " literal INT64 " + type + " axis=" + axis, reporter);
    }

    static Stream<Arguments> familyCells() {
        List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType type : DATA)
                for (DataType index : new DataType[]{DataType.INT, DataType.LONG})
                    for (int depth : new int[]{1, 2, 3}) cells.add(Arguments.of(lane, type, index, depth));
        return cells.stream();
    }

    @ParameterizedTest(name = "{0} gather_nd {1} ids={2} depth={3}")
    @MethodSource("familyCells")
    void tupleRead(LaneUnderTest lane, DataType type, DataType index, int depth, TestReporter reporter) {
        long[] raw = new long[2 * depth];
        for (int j = 0; j < depth; ++j) { raw[j] = 0; raw[depth + j] = 1; }
        INDArray indices = Nd4j.createFromArray(raw).castTo(index).reshape(2, depth);
        parity(lane, "gather_nd", data(type, "stepped"), indices, new long[0], false,
                lane + " gather_nd " + type + " " + index + " depth=" + depth, reporter);
    }

    static Stream<Arguments> tableCells() {
        List<Arguments> cells = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (String row : new String[]{"embedding_lookup", "legacy_pull_rows"})
                for (DataType type : DATA)
                    for (DataType index : new DataType[]{DataType.INT, DataType.LONG})
                        cells.add(Arguments.of(lane, row, type, index));
        return cells.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2} ids={3}")
    @MethodSource("tableCells")
    void tableReads(LaneUnderTest lane, String row, DataType type, DataType index, TestReporter reporter) {
        INDArray table = data(type, "stepped").get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all());
        INDArray indices = ids(index, true);
        boolean legacy = "legacy_pull_rows".equals(row);
        long[] args = legacy ? new long[]{3, 1} : new long[]{0};
        // Explicit expected native-rejection table: legacy_indexing.cpp's
        // descriptor admits numeric data (no BOOL) and INT64 index storage only.
        if (legacy && (type == DataType.BOOL || index != DataType.LONG)) {
            assertThrows(RuntimeException.class, () -> eager(row, table, indices, args, false, false));
            reporter.publishEntry("expected-native-rejection", "legacy_pull_rows requires numeric data and INT64 ids");
            return;
        }
        parity(lane, row, table, indices, args, false, lane + " " + row + " " + type + " " + index, reporter);
    }

    static Stream<Arguments> delegateCells() {
        List<Arguments> cells = new ArrayList<>();
        for (DataType type : DATA)
            for (DataType index : new DataType[]{DataType.INT, DataType.LONG})
                for (int axis : new int[]{-3, -1, 0, 1, 2}) cells.add(Arguments.of(type, index, axis));
        return cells.stream();
    }

    @ParameterizedTest(name = "oneDNN DELEGATE {0} ids={1} axis={2}")
    @MethodSource("delegateCells")
    void oneDnnIndexedRead(DataType type, DataType index, int axis, TestReporter reporter) {
        if (!Nd4j.getEnvironment().isCPU() ||
                !Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN")) {
            reporter.publishEntry("expected-decline", "oneDNN DELEGATE requires the CPU artifact with HAVE_ONEDNN");
            return;
        }
        INDArray input = data(type, "stepped");
        for (boolean invalid : new boolean[]{false, true}) {
            INDArray indices = ids(index, invalid);
            INDArray expected = eager("gather", input, indices, new long[]{axis}, false, false);
            INDArray[] actual = new INDArray[1];
            assertTrue(HelperEngineTiming.helperRanOn("gather", HelperEngineTiming.ONEDNN,
                    () -> actual[0] = eager("gather", input, indices, new long[]{axis}, false, true)),
                    "oneDNN INDEX_READ declined: " + type + " ids=" + index + " axis=" + axis);
            exact(expected, actual[0], "oneDNN INDEX_READ " + type + " " + index + " axis=" + axis);
        }
        assertThrows(RuntimeException.class,
                () -> eager("gather", input, ids(index, true), new long[]{axis}, true, false));
        assertThrows(RuntimeException.class,
                () -> eager("gather", input, ids(index, true), new long[]{axis}, true, true));
    }

    private static INDArray eagerInputs(String row, INDArray[] inputs, long[] args, boolean helpers,
                                        INDArray output) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(helpers);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(row).addInputs(inputs)
                    .addIntegerArguments(args).addBooleanArguments(false);
            if (output != null) builder.addOutputs(output);
            return Nd4j.exec(builder.build())[0].dup('c');
        } finally {
            env.allowHelpers(previous);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void vendorFamily(String row, INDArray[] inputs, long[] args, String cell) {
        INDArray expected = eagerInputs(row, inputs, args, false, null);
        INDArray[] actual = new INDArray[1];
        assertTrue(HelperEngineTiming.helperRanOn(row, HelperEngineTiming.ONEDNN,
                () -> actual[0] = eagerInputs(row, inputs, args, true, null)), cell + ": vendor declined");
        exact(expected, actual[0], cell);
    }

    @ParameterizedTest(name = "oneDNN INDEX_READ family {0} ids={1} axis={2}")
    @MethodSource("delegateCells")
    void oneDnnIndexReadForms(DataType type, DataType index, int axis, TestReporter reporter) {
        if (!Nd4j.getEnvironment().isCPU() ||
                !Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN")) {
            reporter.publishEntry("expected-decline", "oneDNN DELEGATE requires the CPU artifact with HAVE_ONEDNN");
            return;
        }
        INDArray input = data(type, "stepped");
        INDArray indices = ids(index, true);
        vendorFamily("gather", new INDArray[]{input}, new long[]{axis, 2, 0, -1}, "literal ids " + type);
        vendorFamily("gather", new INDArray[]{input}, new long[]{axis, Long.MAX_VALUE, Long.MIN_VALUE, 1},
                "full-width literal ids " + type);
        vendorFamily("gather", new INDArray[]{input, indices, Nd4j.scalar(DataType.LONG, axis)}, new long[0],
                "axis tensor " + type + " " + index);
        INDArray tuple = Nd4j.createFromArray(0L, 0L, 2L, 3L, -1L, 0L).castTo(index).reshape(3, 2);
        vendorFamily("gather_nd", new INDArray[]{input, tuple}, new long[0], "tuple " + type + " " + index);
        vendorFamily("embedding_lookup", new INDArray[]{input, indices}, new long[]{0},
                "embedding " + type + " " + index);
        INDArray partition = input.get(NDArrayIndex.point(0), NDArrayIndex.all(), NDArrayIndex.all());
        vendorFamily("embedding_lookup", new INDArray[]{partition, partition.dup('f'), indices}, new long[]{0},
                "stacked embedding " + type + " " + index);
        // The legacy descriptor accepts INT64 ids and numeric data, but not BOOL.
        if (index == DataType.LONG && type != DataType.BOOL)
            vendorFamily("legacy_pull_rows", new INDArray[]{partition, indices}, new long[]{3, 1},
                    "clamped TAD " + type);

        INDArray expected = eager("gather", input, indices, new long[]{axis}, false, false);
        long[] shape = expected.shape();
        long[] padded = shape.clone();
        padded[padded.length - 1] *= 2;
        int sentinel = type == DataType.BOOL ? 1 : 7;
        INDArray parent = Nd4j.valueArrayOf(padded, sentinel, type);
        INDArrayIndex[] selection = new INDArrayIndex[shape.length];
        for (int j = 0; j < selection.length; ++j) selection[j] = NDArrayIndex.all();
        selection[selection.length - 1] = NDArrayIndex.interval(0, 2, padded[padded.length - 1]);
        INDArray output = parent.get(selection);
        INDArray[] actual = new INDArray[1];
        assertTrue(HelperEngineTiming.helperRanOn("gather", HelperEngineTiming.ONEDNN,
                () -> actual[0] = eagerInputs("gather", new INDArray[]{input, indices}, new long[]{axis}, true, output)),
                "oneDNN caller-provided strided output declined");
        exact(expected, actual[0], "caller-provided output " + type + " " + index);
        selection[selection.length - 1] = NDArrayIndex.interval(1, 2, padded[padded.length - 1]);
        INDArray sentinels = parent.get(selection);
        exact(Nd4j.valueArrayOf(shape, sentinel, type), sentinels, "untouched output sentinel " + type);
    }
}
