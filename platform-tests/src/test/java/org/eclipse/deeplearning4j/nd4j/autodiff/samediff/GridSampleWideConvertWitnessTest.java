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
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.serde.json.JsonMappers;
import org.nd4j.shade.jackson.databind.JsonNode;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Witness for scoped {@code ExprOp::CONVERT} source-type resolution ({@code KernelExprEmitter.h}
 * {@code exprConvertSource} + {@code NodePolicyTemplates.h} {@code admitNode}): verifies that
 * {@code grid_sample@alt0} at {@code F32}/{@code F16}/{@code BF16} emits with zero
 * {@code EMISSION_DEFECT:} across {@code cpu_mlir}, {@code hexagon}, {@code triton}, {@code nvrtc},
 * {@code ptx}, and {@code onednn_graph} (and {@code CENTRAL_TYPED_ADMISSION} on every wide-index
 * admitting lane), and matches native bit-for-bit across all three floating dtypes in the INT64
 * wide-index domain ({@code H = 2^24 - 3}, the smallest height satisfying {@code H + 4 > 2^24} for
 * {@code zeros} padding in {@code gridSampleAxisFitsFloat} and {@code KernelSpecOpTable.cpp}'s
 * {@code grid_sample@alt0} alternative extent).
 */
class GridSampleWideConvertWitnessTest {
    private static final String ROW = "grid_sample";
    private static final String WIDE_CELL = "grid_sample@alt0";
    private static final long WIDE_H = (1L << 24) - 3;
    private static final long W = 2;
    private static final double[] GRID_Y = {-1.1, -0.5, 0.0, 0.999, 1.0, 1.2};
    private static final List<String> TARGET_ENGINES = Arrays.asList(
            "cpu_mlir", "hexagon", "triton", "nvrtc", "ptx", "onednn_graph");
    private static final Set<String> ADMITTING_ENGINES = new HashSet<>(Arrays.asList(
            "cpu_mlir", "hexagon", "triton", "nvrtc", "ptx"));
    private static final List<String> TARGET_DTYPE_CODES = Arrays.asList("F32", "F16", "BF16");

    private static boolean isEmissionDefect(String cause) {
        return cause != null && (cause.startsWith("EMISSION_DEFECT:") || "EMISSION_DEFECT".equals(cause));
    }

    @Test
    void gridSampleAlt0WideConvertHasNoEmissionDefectAcrossConvertLanes() throws Exception {
        // Request the registered row "grid_sample" (never "grid_sample@alt0", which throws as unregistered)
        // and filter the returned cells for row == "grid_sample@alt0". The row's own cells are under "coverage";
        // each swept alternative's cells (row token "grid_sample@alt0") are under "alternatives"
        // (NativeOps_dsp_shared.cpp coverageCensusJson).
        String json = Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(ROW);
        assertNotNull(json, ROW + ": row census returned null");
        assertFalse(json.startsWith("{\"coverage\":[],\"error\":"), ROW + ": row census error: " + json);
        JsonNode document = JsonMappers.getMapper().readTree(json);
        JsonNode coverage = document.get("coverage");
        assertNotNull(coverage, ROW + ": missing coverage array");
        assertTrue(coverage.isArray() && coverage.size() > 0, ROW + ": empty coverage array");
        JsonNode alternatives = document.get("alternatives");
        assertNotNull(alternatives, ROW + ": missing alternatives array");
        assertTrue(alternatives.isArray(), ROW + ": alternatives is not an array");

        Map<String, JsonNode> byEngineAndKey = new HashMap<>();
        for (JsonNode cells : Arrays.asList(coverage, alternatives)) {
            for (JsonNode cell : cells) {
                if (!WIDE_CELL.equals(cell.path("row").asText())) continue;
                byEngineAndKey.put(cell.path("engine").asText() + "|" + cell.path("key").asText(), cell);
            }
        }

        int checked = 0;
        for (String engine : TARGET_ENGINES) {
            boolean enginePresent = false;
            for (String dtype : TARGET_DTYPE_CODES) {
                JsonNode cell = byEngineAndKey.get(engine + "|" + dtype);
                if (cell == null) continue;
                enginePresent = true;
                String verdict = cell.path("verdict").asText();
                String cause = cell.path("cause").asText("");
                String detail = cell.path("detail").asText("");
                assertFalse(isEmissionDefect(cause),
                        engine + "/" + WIDE_CELL + "/" + dtype + " emitted EMISSION_DEFECT: cause=" + cause
                                + " detail=" + detail);
                if (ADMITTING_ENGINES.contains(engine)) {
                    assertEquals("CENTRAL_TYPED_ADMISSION", verdict,
                            engine + "/" + WIDE_CELL + "/" + dtype
                                    + " must be CENTRAL_TYPED_ADMISSION (cause=" + cause + " detail=" + detail + ")");
                }
                ++checked;
            }
            if (enginePresent) {
                for (String dtype : TARGET_DTYPE_CODES) {
                    assertNotNull(byEngineAndKey.get(engine + "|" + dtype),
                            engine + ": missing " + WIDE_CELL + " cell for " + dtype);
                }
            }
        }
        assertTrue(checked > 0,
                "expected at least one built target lane (cpu_mlir/hexagon/triton/nvrtc/ptx/onednn_graph) for "
                        + WIDE_CELL);
    }

    static Stream<Arguments> parityCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(
                LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX)) {
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.FLOAT16, DataType.BFLOAT16)) {
                cases.add(Arguments.of(lane, dtype));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/grid_sample@alt0/{1}")
    @MethodSource("parityCases")
    void wideIndexDomainMatchesNativeAcrossFloat16Bfloat16AndFloat32(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        String refusal = lane.executionRefusal();
        assumeTrue(refusal == null, "lane not built: " + refusal);
        assertTrue(lane.hasCoverageCell(WIDE_CELL, dtype),
                lane + ": missing coverage cell for " + WIDE_CELL + " at " + dtype);
        assertTrue(lane.takes(WIDE_CELL, dtype),
                lane + " must take " + WIDE_CELL + " at " + dtype + ": " + lane.coverageCause(WIDE_CELL, dtype));
        long[] outputShape = {1, 1, 1, GRID_Y.length};
        try (INDArray x = makeInput(dtype);
             INDArray g = makeGrid(dtype)) {
            GridSampleViewLaneParityTest.assertLaneMatchesNative(
                    lane, ROW, new INDArray[] {x, g}, false, new long[] {0, 0, 0}, outputShape,
                    lane + "/" + WIDE_CELL + "/" + dtype);
        }
    }

    private static INDArray makeInput(DataType dtype) {
        Nd4j.getRandom().setSeed(7919L + WIDE_H);
        try (INDArray f32 = Nd4j.rand(DataType.FLOAT, 1, 1, WIDE_H, W).subi(0.5)) {
            return dtype == DataType.FLOAT ? f32.dup('c') : f32.castTo(dtype);
        }
    }

    private static INDArray makeGrid(DataType dtype) {
        double[] flat = new double[GRID_Y.length * 2];
        for (int p = 0; p < GRID_Y.length; ++p) {
            flat[2 * p] = 0.25;
            flat[2 * p + 1] = GRID_Y[p];
        }
        try (INDArray raw = Nd4j.createFromArray(flat)) {
            return raw.castTo(dtype).reshape(1, 1, GRID_Y.length, 2).dup('c');
        }
    }
}
