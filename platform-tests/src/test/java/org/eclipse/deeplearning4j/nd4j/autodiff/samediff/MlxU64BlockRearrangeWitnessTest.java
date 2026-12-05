/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.serde.json.JsonMappers;
import org.nd4j.shade.jackson.databind.JsonNode;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Witness for MLX {@code U64} position-division emission ({@code MlxKernelExprLane.cpp}):
 * verifies that all six block-rearrange rows ({@code batch_to_space}, {@code batch_to_space_nd},
 * {@code depth_to_space}, {@code space_to_batch}, {@code space_to_batch_nd},
 * {@code space_to_depth}) are {@code ADMITTED} at {@code U64} on {@code mlx} with zero
 * {@code EMISSION_DEFECT} and match native bit-for-bit on high-bit {@code UINT64} payloads.
 */
class MlxU64BlockRearrangeWitnessTest {

    private static final List<String> ROWS = Arrays.asList(
            "batch_to_space",
            "batch_to_space_nd",
            "depth_to_space",
            "space_to_batch",
            "space_to_batch_nd",
            "space_to_depth");

    @Test
    void mlxU64BlockRearrangeCensusCellsAreAdmittedWithoutEmissionDefect() throws Exception {
        LaneUnderTest lane = LaneUnderTest.MLX;
        lane.requireRunnable();
        assumeTrue(lane.executionRefusal() == null, "MLX lane not built: " + lane.executionRefusal());

        for (String row : ROWS) {
            String json = Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(row);
            assertNotNull(json, row + ": row census returned null");
            assertFalse(json.startsWith("{\"coverage\":[],\"error\":"), row + ": row census error: " + json);
            JsonNode coverage = JsonMappers.getMapper().readTree(json).get("coverage");
            assertNotNull(coverage, row + ": missing coverage array");

            JsonNode mlxU64 = null;
            for (JsonNode cell : coverage) {
                if (row.equals(cell.path("row").asText())
                        && "mlx".equals(cell.path("engine").asText())
                        && "U64".equals(cell.path("key").asText())) {
                    mlxU64 = cell;
                    break;
                }
            }
            assertNotNull(mlxU64, row + ": missing mlx U64 census cell");
            String verdict = mlxU64.path("verdict").asText();
            String cause = mlxU64.path("cause").asText("");
            String detail = mlxU64.path("detail").asText("");
            assertFalse(cause.startsWith("EMISSION_DEFECT:") || "EMISSION_DEFECT".equals(cause),
                    "mlx/" + row + "/U64 emitted EMISSION_DEFECT: cause=" + cause + " detail=" + detail);
            assertEquals("CENTRAL_TYPED_ADMISSION", verdict,
                    "mlx/" + row + "/U64 must be CENTRAL_TYPED_ADMISSION (cause=" + cause + " detail=" + detail + ")");
        }
    }

    static Stream<String> rows() {
        return ROWS.stream();
    }

    @ParameterizedTest(name = "MLX/{0}/UINT64")
    @MethodSource("rows")
    void mlxU64BlockRearrangeMatchesNativeBitExact(String row) {
        LaneUnderTest lane = LaneUnderTest.MLX;
        lane.requireRunnable();
        assumeTrue(lane.executionRefusal() == null, "MLX lane not built: " + lane.executionRefusal());
        assertTrue(lane.takes(row, DataType.UINT64),
                "MLX must take " + row + " at UINT64: " + lane.coverageCause(row, DataType.UINT64));

        try (INDArray data = makeHighBitUint64(dataShapeFor(row));
             INDArray blockShape = blockShapeFor(row);
             INDArray edges = edgesFor(row)) {
            long[] iArgs = iArgsFor(row);
            INDArray[] nativeInputs = nativeInputsFor(data, blockShape, edges);
            INDArray expected = execNativeOp(row, nativeInputs, iArgs);
            try {
                boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
                Runnable restoreEnvironment = lane.applyEnvironment();
                try (SameDiff sd = SameDiff.create();
                     DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                             DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT
                                     | DspDiagnostics.FALLBACK | DspDiagnostics.GRAPH_REPLAY)) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    DspDiagnostics.clear();
                    DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));

                    SDVariable dataVar = sd.placeHolder("data", DataType.UINT64, data.shape());
                    SDVariable[] graphInputs = graphInputsFor(sd, dataVar, blockShape, edges);
                    List<DataType> outputTypes = List.of(DataType.UINT64);
                    DynamicCustomOp op = new DynamicCustomOp(row, sd, graphInputs, false) {
                        @Override
                        public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                            return outputTypes;
                        }

                        @Override
                        public int getNumOutputs() {
                            return outputTypes.size();
                        }
                    };
                    if (iArgs.length > 0) op.addIArgument(iArgs);
                    String outName = op.outputVariables()[0].name();
                    sd.setGraphExecutionMode(lane.mode);
                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);

                    Map<String, INDArray> feeds = new LinkedHashMap<>();
                    feeds.put("data", data);
                    String context = "MLX/" + row + "/UINT64";
                    try (INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, outName).get(outName).dup(), context)) {
                        KernelCatalogComparison.assertBitExact(context + ": lane vs native", expected, actual);
                    }
                    lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
                } finally {
                    restoreEnvironment.run();
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            } finally {
                expected.close();
            }
        }
    }

    private static INDArray makeHighBitUint64(long[] shape) {
        long len = 1;
        for (long d : shape) len *= d;
        long[] values = new long[(int) len];
        long base = 1L << 54;
        for (int i = 0; i < values.length; ++i) {
            values[i] = base + (i * 17L) + 3L;
        }
        try (INDArray i64 = Nd4j.createFromArray(values).reshape(shape)) {
            return i64.castTo(DataType.UINT64);
        }
    }

    private static long[] dataShapeFor(String row) {
        switch (row) {
            case "batch_to_space":
            case "batch_to_space_nd":
                return new long[] {4, 2, 3, 2};
            case "space_to_batch":
            case "space_to_batch_nd":
                return new long[] {1, 3, 5, 2};
            case "depth_to_space":
                return new long[] {1, 2, 2, 4};
            case "space_to_depth":
                return new long[] {1, 4, 4, 3};
            default:
                throw new IllegalArgumentException("unexpected row: " + row);
        }
    }

    private static INDArray blockShapeFor(String row) {
        if ("batch_to_space_nd".equals(row) || "space_to_batch_nd".equals(row)) {
            return Nd4j.createFromArray(new int[] {2, 2});
        }
        return null;
    }

    private static INDArray edgesFor(String row) {
        if ("batch_to_space".equals(row) || "batch_to_space_nd".equals(row)
                || "space_to_batch".equals(row) || "space_to_batch_nd".equals(row)) {
            return Nd4j.createFromArray(new int[][] {{0, 1}, {1, 0}});
        }
        return null;
    }

    private static long[] iArgsFor(String row) {
        switch (row) {
            case "batch_to_space":
            case "space_to_batch":
                return new long[] {2};
            case "depth_to_space":
            case "space_to_depth":
                return new long[] {2, 1};
            default:
                return new long[0];
        }
    }

    private static INDArray[] nativeInputsFor(INDArray data, INDArray blockShape, INDArray edges) {
        if (blockShape != null && edges != null) return new INDArray[] {data, blockShape, edges};
        if (edges != null) return new INDArray[] {data, edges};
        return new INDArray[] {data};
    }

    private static SDVariable[] graphInputsFor(SameDiff sd, SDVariable dataVar, INDArray blockShape, INDArray edges) {
        if (blockShape != null && edges != null) {
            return new SDVariable[] {dataVar, sd.constant("blockShape", blockShape), sd.constant("edges", edges)};
        }
        if (edges != null) {
            return new SDVariable[] {dataVar, sd.constant("edges", edges)};
        }
        return new SDVariable[] {dataVar};
    }

    private static INDArray execNativeOp(String row, INDArray[] inputs, long[] iArgs) {
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(row).addInputs(inputs);
        if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
        INDArray[] out = Nd4j.exec(builder.build());
        assertEquals(1, out.length, row + ": expected 1 native output");
        return out[0];
    }
}
