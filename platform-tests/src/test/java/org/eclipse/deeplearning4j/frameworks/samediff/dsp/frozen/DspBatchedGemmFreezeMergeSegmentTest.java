/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp.frozen;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Does batched GEMM grouping change how the frozen plan is segmented?
 *
 * <p>A small decoder-like graph (per layer: shared-input Q/K/V projections, which form
 * batched GEMM groups, plus elementwise mixing, an output projection and a residual) is
 * run under exactly the OPTIMAL benchmark settings ({@link BenchmarkConfig#optimal()}
 * applied through {@link BenchmarkConfigApplier}), once with batched GEMM on and once
 * with it off. Shapes are fixed, so the plan freezes and the freeze-merge resegments it.
 * Grouping only decides how GEMMs inside formed segments execute; it must not change the
 * number of segments, leave segments stuck in warmup, or change the outputs.</p>
 *
 * <p>Seconds to run; no model is loaded.</p>
 */
@Slf4j
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("DSP batched GEMM vs freeze-merge segmentation")
public class DspBatchedGemmFreezeMergeSegmentTest {

    private static final int DIM = 64;
    private static final int LAYERS = 4;
    private static final int STEPS = 20;
    private static final double TOL = 1e-3;

    private static final class Arm {
        final List<INDArray> outputs = new ArrayList<>();
        DspDebugger.GraphReplayReport report;
    }

    @Test
    @DisplayName("batched GEMM on/off: same segment count after freeze, all segments replay, same outputs")
    public void testBatchedGemmDoesNotChangeFrozenSegmentation() {
        Arm off = run(false);
        Arm on = run(true);

        log.info("SEGMENTS bgemm=off: phase={} segments={} replaying={} stuck={} captureFailures={}",
                off.report.planPhase, off.report.numSegments, off.report.getReplayingSegments().size(),
                off.report.getStuckSegments().size(), off.report.getCaptureFailures().size());
        log.info("SEGMENTS bgemm=on:  phase={} segments={} replaying={} stuck={} captureFailures={}",
                on.report.planPhase, on.report.numSegments, on.report.getReplayingSegments().size(),
                on.report.getStuckSegments().size(), on.report.getCaptureFailures().size());

        assertNull(off.report.errorMessage, "bgemm=off replay report: " + off.report.errorMessage);
        assertNull(on.report.errorMessage, "bgemm=on replay report: " + on.report.errorMessage);
        assertEquals(PlanPhase.REPLAYING, off.report.planPhase, "bgemm=off never reached replay");
        assertEquals(PlanPhase.REPLAYING, on.report.planPhase, "bgemm=on never reached replay");
        assertEquals(off.report.numSegments, on.report.numSegments,
                "batched GEMM changed the frozen segment count");
        assertTrue(off.report.getStuckSegments().isEmpty(),
                "bgemm=off has " + off.report.getStuckSegments().size() + " segments stuck in warmup");
        assertTrue(on.report.getStuckSegments().isEmpty(),
                "bgemm=on has " + on.report.getStuckSegments().size() + " segments stuck in warmup");

        for (int step = 0; step < STEPS; step++) {
            double diff = on.outputs.get(step).sub(off.outputs.get(step)).amaxNumber().doubleValue();
            assertTrue(diff <= TOL, "step " + step + ": bgemm on vs off maxDiff=" + diff);
        }
    }

    private static Arm run(boolean batchedGemm) {
        BenchmarkConfig config = BenchmarkConfig.optimal();
        BenchmarkConfigApplier.apply(config);
        // OPTIMAL sets dspBatchedGemm(true) through the applier; the off arm overrides only that.
        Nd4j.getEnvironment().setDspBatchedGemm(batchedGemm);

        SameDiff sd = buildGraph();
        Arm arm = new Arm();
        try {
            BenchmarkConfigApplier.compileModel(sd, "bgemm=" + batchedGemm,
                    Collections.singletonList("out"), config);
            for (int step = 0; step < STEPS; step++) {
                Map<String, INDArray> ph = Collections.singletonMap("x", input(step));
                arm.outputs.add(sd.output(ph, "out").get("out").dup());
            }
            arm.report = DspDebugger.attach(sd).analyzeGraphReplay();
        } finally {
            sd.close();
            Nd4j.getEnvironment().setDspBatchedGemm(true);
        }
        return arm;
    }

    private static INDArray input(int step) {
        Random rng = new Random(42L + step);
        float[] data = new float[DIM];
        for (int i = 0; i < DIM; i++) data[i] = (float) rng.nextGaussian();
        return Nd4j.createFromArray(data).reshape(1, DIM);
    }

    private static INDArray det(Random rng, int rows, int cols, float scale) {
        float[] data = new float[rows * cols];
        for (int i = 0; i < data.length; i++) data[i] = (float) rng.nextGaussian() * scale;
        return Nd4j.createFromArray(data).reshape(rows, cols);
    }

    private static SameDiff buildGraph() {
        Random rng = new Random(777L);
        SameDiff sd = SameDiff.create();
        SDVariable h = sd.placeHolder("x", DataType.FLOAT, 1, DIM);
        for (int i = 0; i < LAYERS; i++) {
            SDVariable scale = sd.var("scale_" + i, det(rng, 1, DIM, 0.1f).addi(1.0f));
            SDVariable normed = h.mul("norm_" + i, scale);
            // Shared-input projections: the batched GEMM grouping candidates.
            SDVariable q = sd.mmul("q_" + i, normed, sd.var("wq_" + i, det(rng, DIM, DIM, 0.05f)));
            SDVariable k = sd.mmul("k_" + i, normed, sd.var("wk_" + i, det(rng, DIM, DIM, 0.05f)));
            SDVariable v = sd.mmul("v_" + i, normed, sd.var("wv_" + i, det(rng, DIM, DIM, 0.05f)));
            SDVariable mixed = q.mul("qk_" + i, k).add("qkv_" + i, v);
            SDVariable proj = sd.mmul("o_" + i, mixed, sd.var("wo_" + i, det(rng, DIM, DIM, 0.05f)));
            h = sd.nn().relu("act_" + i, h.add("res_" + i, proj), 0);
        }
        h.mul("out", sd.var("scale_out", det(rng, 1, DIM, 0.1f).addi(1.0f)));
        sd.setOutputs("out");
        return sd;
    }
}
