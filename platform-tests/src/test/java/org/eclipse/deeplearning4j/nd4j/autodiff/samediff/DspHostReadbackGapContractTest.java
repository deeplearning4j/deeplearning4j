/*
 *  SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Guards the OP_TRAIT_HOST_READBACK contract.
 *
 * The CUDA unsorted_segment_* ops validate their segment ids by reading the
 * device-computed maximum index back on the host. That helper rejects CUDA
 * graph capture when the ids are produced on the device, so the op carries
 * OP_TRAIT_HOST_READBACK and NativeSlot::isCapturable() keeps it out of every
 * captured segment / merged gap: it must always run live between the captured
 * matmul segments around it.
 *
 * The graph feeds unsorted_segment_sum with device-produced segment ids
 * (abs of a placeholder) between two matmul chains, and changes both the data
 * and the ids every step, so a slot frozen into a capture would replay stale
 * results. Every step must match op-by-op (SLOT_BY_SLOT) execution.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("Host-readback ops stay live gaps under DSP capture")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
public class DspHostReadbackGapContractTest {

    private static final String SEGMENT_OP = "unsorted_segment_sum";
    private static final int ROWS = 8;
    private static final int DIM = 32;
    private static final int NUM_SEGMENTS = 4;
    private static final int STEPS = 12;

    private SameDiff sd;

    @AfterEach
    void cleanup() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    /** matmul chain -> unsorted_segment_sum(device ids) -> matmul chain. */
    private SameDiff buildGraph(long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff g = SameDiff.create();
        SDVariable input = g.placeHolder("input", DataType.FLOAT, ROWS, DIM);
        SDVariable ids = g.placeHolder("ids", DataType.INT32, ROWS);
        SDVariable w1 = g.var("w1", Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f));
        SDVariable w2 = g.var("w2", Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f));

        SDVariable h1 = g.math().tanh("h1", g.mmul("mm1", input, w1));
        // Device-produced ids: the CUDA validation then has no host-current copy
        // and would have to read the device maximum back mid-op.
        SDVariable segIds = g.math().abs("segIds", ids);
        SDVariable pooled = g.unsortedSegmentSum("pooled", h1, segIds, NUM_SEGMENTS);
        SDVariable h2 = g.math().tanh("h2", g.mmul("mm2", pooled, w2));
        g.identity("out", h2);
        return g;
    }

    private Map<String, INDArray> stepInputs(int step) {
        Map<String, INDArray> ph = new HashMap<>();
        Nd4j.getRandom().setSeed(1000L + step);
        ph.put("input", Nd4j.randn(DataType.FLOAT, ROWS, DIM));
        int[] idValues = new int[ROWS];
        for (int r = 0; r < ROWS; r++) {
            // Rotate segment membership every step; values stay in [0, NUM_SEGMENTS).
            idValues[r] = (r + step) % NUM_SEGMENTS;
        }
        ph.put("ids", Nd4j.createFromArray(idValues));
        return ph;
    }

    private INDArray[] referenceOutputs(long seed) {
        SameDiff ref = buildGraph(seed);
        ref.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        INDArray[] out = new INDArray[STEPS];
        try {
            for (int s = 0; s < STEPS; s++) {
                out[s] = ref.output(stepInputs(s), "out").get("out").dup();
            }
        } finally {
            ref.close();
        }
        return out;
    }

    /**
     * Contract: under graph-capturing DSP modes, unsorted_segment_sum runs as a
     * live gap between captured matmul segments; no segment records a capture
     * failure, and every step matches op-by-op execution. Under CUDA_GRAPHS
     * (recorder topology) the host-readback slot forms its own non-capturable
     * segment while the matmul segments around it are captured.
     */
    @ParameterizedTest(name = "prefixAxisAdmission mode={0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"CUDA_GRAPHS", "AUTO", "TRITON"})
    void testPrefixTensorAxesStayLiveAndStaticAxesCapture(GraphExecutionMode mode) {
        String backend = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        assumeTrue(backend.contains("cuda") || backend.contains("jcublas"),
                "DSP graph capture requires CUDA backend");
        for (boolean product : new boolean[]{false, true}) {
            for (boolean tensorAxis : new boolean[]{false, true}) {
                SameDiff graph = SameDiff.create();
                try {
                    SDVariable input = graph.placeHolder("input", DataType.FLOAT, 3, 4);
                    SDVariable scan = product
                            ? graph.cumprod("scan", input, false, false, 1)
                            : graph.cumsum("scan", input, false, false, 1);
                    if (tensorAxis) {
                        SDVariable axis = graph.placeHolder("axis", DataType.INT32, 1);
                        SDVariable deviceAxis = graph.math().abs("deviceAxis", axis);
                        // Exercise the native tensor-axis contract through normal graph wiring.
                        // The static factory's iArgs remain present; the wired tensor must win.
                        graph.addArgsFor(new SDVariable[]{input, deviceAxis}, scan.getCreator());
                    }
                    graph.setGraphExecutionMode(mode);
                    graph.setDspAutoCompileEnabled(true);
                    graph.setDspNativeAutoCompileEnabled(true);
                    for (int step = 0; step < STEPS; step++) {
                        int axis = tensorAxis ? step % 2 : 1;
                        float[] values = new float[12];
                        for (int i = 0; i < values.length; i++) {
                            values[i] = 1.0f + (i + step) / 128.0f;
                        }
                        float[] reference = new float[values.length];
                        for (int r = 0; r < 3; r++) {
                            for (int c = 0; c < 4; c++) {
                                float accumulator = product ? 1.0f : 0.0f;
                                int end = axis == 0 ? r : c;
                                for (int k = 0; k <= end; k++) {
                                    float value = values[axis == 0 ? k * 4 + c : r * 4 + k];
                                    accumulator = product ? accumulator * value : accumulator + value;
                                }
                                reference[r * 4 + c] = accumulator;
                            }
                        }
                        try (INDArray data = Nd4j.createFromArray(values).reshape(3, 4);
                             INDArray axisInput = Nd4j.createFromArray(new int[]{-axis});
                             INDArray expected = Nd4j.createFromArray(reference).reshape(3, 4)) {
                            Map<String, INDArray> inputs = new HashMap<>();
                            inputs.put("input", data);
                            if (tensorAxis) inputs.put("axis", axisInput);
                            INDArray actual = graph.output(inputs, "scan").get("scan");
                            assertTrue(expected.equalsWithEps(actual, 1e-5),
                                    mode + " product=" + product + " tensorAxis=" + tensorAxis
                                            + " step=" + step + " used a stale prefix axis");
                        }
                    }
                    DspPlanAssertions.assertNoCaptureFailures(graph, "prefix axis admission");
                    DspPlanAssertions.assertNoPhaseContractViolations(graph);
                    if (mode == GraphExecutionMode.CUDA_GRAPHS) {
                        DspDebugger.PlanReport report = DspDebugger.attach(graph).analyzePlan();
                        if (tensorAxis) {
                            assertTrue(report.segments.stream().anyMatch(segment -> !segment.capturable),
                                    "device-produced axes must execute live: " + report.segments);
                        } else {
                            assertTrue(DspPlanAssertions.getCapturedGraphSegmentCount(graph) >= 1,
                                    "static-axis prefix must remain capturable: " + report.segments);
                        }
                    }
                } finally {
                    graph.close();
                }
            }
        }
    }

    @ParameterizedTest(name = "hostReadbackLiveGap mode={0}")
    @EnumSource(value = GraphExecutionMode.class, names = {"CUDA_GRAPHS", "AUTO", "TRITON"})
    void testHostReadbackOpStaysLiveGap(GraphExecutionMode mode) {
        String backend = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        assumeTrue(backend.contains("cuda") || backend.contains("jcublas"),
                "DSP graph capture requires CUDA backend");

        long seed = 4242L;
        INDArray[] expected = referenceOutputs(seed);

        SameDiff g = buildGraph(seed);
        sd = g;
        g.setGraphExecutionMode(mode);
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);

        for (int s = 0; s < STEPS; s++) {
            INDArray actual = g.output(stepInputs(s), "out").get("out");
            assertTrue(expected[s].equalsWithEps(actual, 1e-4),
                    mode + " diverged from SLOT_BY_SLOT at step " + s
                            + " (host-readback op replayed from a capture?)\nexpected="
                            + expected[s] + "\nactual=" + actual);
        }

        DspDebugger.PlanReport report = DspDebugger.attach(g).analyzePlan();
        boolean hasSegmentOp = report.slots.stream().anyMatch(slot -> SEGMENT_OP.equals(slot.opName));
        assertTrue(hasSegmentOp, "plan must contain a " + SEGMENT_OP + " slot: " + report.slots);

        // A capture that recorded the host-readback op would throw inside the
        // CUDA helper and mark the segment captureFailed.
        DspPlanAssertions.assertNoCaptureFailures(g, mode + " host-readback gap");
        DspPlanAssertions.assertNoPhaseContractViolations(g);

        if (mode == GraphExecutionMode.CUDA_GRAPHS) {
            boolean hasLiveSegment = false;
            for (DspDebugger.SegmentReport seg : report.segments) {
                if (!seg.capturable) {
                    hasLiveSegment = true;
                    break;
                }
            }
            log.info("hostReadbackLiveGap mode={} segments={} captured={}",
                    mode, report.segments, DspPlanAssertions.getCapturedGraphSegmentCount(g));
            assertTrue(hasLiveSegment,
                    "CUDA_GRAPHS must place " + SEGMENT_OP + " in a non-capturable (live) segment: "
                            + report.segments);
            assertTrue(DspPlanAssertions.getCapturedGraphSegmentCount(g) >= 1,
                    "the matmul segments around the live gap must still be captured: " + report.segments);
        }
    }
}
