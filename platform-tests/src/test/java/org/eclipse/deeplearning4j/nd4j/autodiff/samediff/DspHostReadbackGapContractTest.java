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
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.segment.SegmentSoftmax;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Guards the OP_TRAIT_HOST_READBACK contract.
 *
 * The CUDA segment ops (sorted, unsorted and segment_softmax) validate their
 * segment ids on the device and read the first violation back on the host.
 * That helper rejects CUDA graph capture when the ids are produced on the
 * device, so the ops carry OP_TRAIT_HOST_READBACK and
 * NativeSlot::isCapturable() keeps them out of every captured segment / merged
 * gap: they must always run live between the captured matmul segments around
 * them.
 *
 * The graph feeds the segment op with device-produced segment ids (abs of a
 * placeholder) between two matmul chains, and changes both the data and the
 * ids every step, so a slot frozen into a capture would replay stale results.
 * Every step must match op-by-op (SLOT_BY_SLOT) execution.
 *
 * The weighted loss ops are held to the same rule: their mean reductions divide
 * the weighted loss sum by the weight sum or by the count of non-zero weights,
 * all three produced on the device. With device-produced predictions and
 * weights that change every step, a loss that took any of the three from the
 * host while a capture was recording would replay the recorded value.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("Host-readback ops stay live gaps under DSP capture")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
public class DspHostReadbackGapContractTest {

    /** The segment op between the matmul chains and the kind of ids it takes. */
    enum SegmentOp {
        UNSORTED_SUM("unsorted_segment_sum", false),
        SORTED_SUM("segment_sum", true),
        SOFTMAX("segment_softmax", true);

        final String opName;
        final boolean sortedIds;

        SegmentOp(String opName, boolean sortedIds) {
            this.opName = opName;
            this.sortedIds = sortedIds;
        }
    }

    /** A weighted loss op; its mean reductions divide by the weight sum or by the count of non-zero weights. */
    enum WeightedLoss {
        ABSOLUTE_DIFFERENCE, COSINE_DISTANCE, HINGE, HUBER, LOG, LOG_POISSON, MEAN_PAIRWISE_SQUARED_ERROR,
        MEAN_SQUARED_ERROR, SIGMOID_CROSS_ENTROPY, SOFTMAX_CROSS_ENTROPY
    }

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

    /** matmul chain -> segment op(device ids) -> matmul chain. */
    private SameDiff buildGraph(long seed, SegmentOp op) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff g = SameDiff.create();
        SDVariable input = g.placeHolder("input", DataType.FLOAT, ROWS, DIM);
        SDVariable ids = g.placeHolder("ids", DataType.INT32, ROWS);
        SDVariable w1 = g.var("w1", Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f));
        SDVariable w2 = g.var("w2", Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f));

        SDVariable h1 = g.math().tanh("h1", g.mmul("mm1", input, w1));
        // Device-produced ids: the CUDA validation then has no host-current copy
        // and has to read its report back mid-op.
        SDVariable segIds = g.math().abs("segIds", ids);
        SDVariable pooled;
        switch (op) {
            case UNSORTED_SUM:
                pooled = g.unsortedSegmentSum("pooled", h1, segIds, NUM_SEGMENTS);
                break;
            case SORTED_SUM:
                pooled = g.segmentSum("pooled", h1, segIds);
                break;
            case SOFTMAX:
                pooled = new SegmentSoftmax(g, h1, segIds, NUM_SEGMENTS).outputVariable();
                break;
            default:
                throw new IllegalArgumentException("unknown segment op " + op);
        }
        SDVariable h2 = g.math().tanh("h2", g.mmul("mm2", pooled, w2));
        g.identity("out", h2);
        return g;
    }

    private Map<String, INDArray> stepInputs(int step, SegmentOp op) {
        Map<String, INDArray> ph = new HashMap<>();
        Nd4j.getRandom().setSeed(1000L + step);
        ph.put("input", Nd4j.randn(DataType.FLOAT, ROWS, DIM));
        int[] idValues = new int[ROWS];
        for (int r = 0; r < ROWS; r++) {
            if (op.sortedIds) {
                // Move the segment boundaries every step ([0,0,1,1,2,2,3,3], [0,1,1,2,2,3,3,3],
                // [1,1,2,2,3,3,3,3]); the last id stays NUM_SEGMENTS - 1, so the sorted output
                // keeps NUM_SEGMENTS rows.
                idValues[r] = Math.min(NUM_SEGMENTS - 1, (r + step % 3) * NUM_SEGMENTS / ROWS);
            } else {
                // Rotate segment membership every step; values stay in [0, NUM_SEGMENTS).
                idValues[r] = (r + step) % NUM_SEGMENTS;
            }
        }
        ph.put("ids", Nd4j.createFromArray(idValues));
        return ph;
    }

    private INDArray[] referenceOutputs(long seed, SegmentOp op) {
        SameDiff ref = buildGraph(seed, op);
        ref.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        INDArray[] out = new INDArray[STEPS];
        try {
            for (int s = 0; s < STEPS; s++) {
                out[s] = ref.output(stepInputs(s, op), "out").get("out").dup();
            }
        } finally {
            ref.close();
        }
        return out;
    }

    private static SDVariable weightedLoss(SameDiff g, WeightedLoss loss, SDVariable labels, SDVariable predictions,
                                           SDVariable weights, LossReduce reduction) {
        switch (loss) {
            case ABSOLUTE_DIFFERENCE:
                return g.loss().absoluteDifference("loss", labels, predictions, weights, reduction);
            case COSINE_DISTANCE:
                return g.loss().cosineDistance("loss", labels, predictions, weights, reduction, 1);
            case HINGE:
                return g.loss().hingeLoss("loss", labels, predictions, weights, reduction);
            case HUBER:
                return g.loss().huberLoss("loss", labels, predictions, weights, reduction, 0.3);
            case LOG:
                return g.loss().logLoss("loss", labels, predictions, weights, reduction, 1e-7);
            case LOG_POISSON:
                return g.loss().logPoisson("loss", labels, predictions, weights, reduction, false);
            case MEAN_PAIRWISE_SQUARED_ERROR:
                return g.loss().meanPairwiseSquaredError("loss", labels, predictions, weights, reduction);
            case MEAN_SQUARED_ERROR:
                return g.loss().meanSquaredError("loss", labels, predictions, weights, reduction);
            case SIGMOID_CROSS_ENTROPY:
                return g.loss().sigmoidCrossEntropy("loss", labels, predictions, weights, reduction, 0.0);
            case SOFTMAX_CROSS_ENTROPY:
                return g.loss().softmaxCrossEntropy("loss", labels, predictions, weights, reduction, 0.0);
            default:
                throw new IllegalArgumentException("unknown loss " + loss);
        }
    }

    /** The softmax loss of [ROWS, DIM] logits is one value per row; the others keep a [ROWS, 1] weight column. */
    private static boolean weightsPerRowVector(WeightedLoss loss) {
        return loss == WeightedLoss.SOFTMAX_CROSS_ENTROPY;
    }

    /** matmul chain -> loss(device predictions, device weights) -> matmul chain scaled by the loss. */
    private SameDiff buildLossGraph(long seed, WeightedLoss loss, LossReduce reduction) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff g = SameDiff.create();
        SDVariable input = g.placeHolder("input", DataType.FLOAT, ROWS, DIM);
        SDVariable labels = g.placeHolder("labels", DataType.FLOAT, ROWS, DIM);
        SDVariable weightSeed = weightsPerRowVector(loss)
                ? g.placeHolder("weightSeed", DataType.FLOAT, ROWS)
                : g.placeHolder("weightSeed", DataType.FLOAT, ROWS, 1);
        SDVariable w1 = g.var("w1", Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f));
        SDVariable w2 = g.var("w2", Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f));

        // Predictions in (0, 1), produced on the device, as log_loss requires.
        SDVariable predictions = g.nn().sigmoid("predictions", g.mmul("mm1", input, w1));
        // Device-produced weights: no host copy is current when the loss divides by their sum or count.
        SDVariable weights = g.math().abs("weights", weightSeed);
        SDVariable lossValue = weightedLoss(g, loss, labels, predictions, weights, reduction);
        SDVariable h2 = g.math().tanh("h2", g.mmul("mm2", predictions.mul("scaled", lossValue), w2));
        g.identity("out", h2);
        return g;
    }

    private Map<String, INDArray> stepLossInputs(int step, WeightedLoss loss) {
        Map<String, INDArray> ph = new HashMap<>();
        Nd4j.getRandom().setSeed(2000L + step);
        ph.put("input", Nd4j.randn(DataType.FLOAT, ROWS, DIM));
        ph.put("labels", Nd4j.rand(DataType.FLOAT, ROWS, DIM));
        float[] seedValues = new float[ROWS];
        for (int r = 0; r < ROWS; r++) {
            // 4, 3 or 2 zero weights depending on the step, so the non-zero count changes as
            // well as the weight sum; the signs alternate so abs() has work to do.
            boolean zero = r % (2 + step % 3) == 0;
            float magnitude = 0.25f + ((r * 7 + step * 3) % 5) * 0.5f;
            seedValues[r] = zero ? 0.0f : (r % 2 == 0 ? magnitude : -magnitude);
        }
        INDArray seedArray = Nd4j.createFromArray(seedValues);
        ph.put("weightSeed", weightsPerRowVector(loss) ? seedArray : seedArray.reshape(ROWS, 1));
        return ph;
    }

    /** Per step: the loss and the output of the chain behind it, executed op by op. */
    private INDArray[][] referenceLossOutputs(long seed, WeightedLoss loss, LossReduce reduction) {
        SameDiff ref = buildLossGraph(seed, loss, reduction);
        ref.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        INDArray[][] out = new INDArray[STEPS][];
        try {
            for (int s = 0; s < STEPS; s++) {
                Map<String, INDArray> result = ref.output(stepLossInputs(s, loss), "loss", "out");
                out[s] = new INDArray[]{result.get("loss").dup(), result.get("out").dup()};
            }
        } finally {
            ref.close();
        }
        return out;
    }

    static Stream<Arguments> weightedLossCases() {
        List<Arguments> cases = new ArrayList<>();
        for (GraphExecutionMode mode : new GraphExecutionMode[]{
                GraphExecutionMode.CUDA_GRAPHS, GraphExecutionMode.AUTO, GraphExecutionMode.TRITON}) {
            for (WeightedLoss loss : WeightedLoss.values()) {
                for (LossReduce reduction : new LossReduce[]{
                        LossReduce.SUM, LossReduce.MEAN_BY_WEIGHT, LossReduce.MEAN_BY_NONZERO_WEIGHT_COUNT}) {
                    cases.add(Arguments.of(mode, loss, reduction));
                }
            }
        }
        return cases.stream();
    }

    static Stream<Arguments> liveGapCases() {
        List<Arguments> cases = new ArrayList<>();
        for (GraphExecutionMode mode : new GraphExecutionMode[]{
                GraphExecutionMode.CUDA_GRAPHS, GraphExecutionMode.AUTO, GraphExecutionMode.TRITON}) {
            for (SegmentOp op : SegmentOp.values()) {
                cases.add(Arguments.of(mode, op));
            }
        }
        return cases.stream();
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
                    } else if (mode == GraphExecutionMode.TRITON && tensorAxis) {
                        // The scan stays live, but the device op producing its axis is
                        // capture-safe and must still be recorded into a graph.
                        assertTrue(DspPlanAssertions.getCapturedGraphSegmentCount(graph) >= 1,
                                "the axis producer must stay captured beside the live scan: "
                                        + DspDebugger.attach(graph).analyzePlan().segments);
                    }
                } finally {
                    graph.close();
                }
            }
        }
    }

    /**
     * Contract: a weighted loss whose predictions and weights are produced on the device and change
     * every step returns, at every step and in every DSP mode, the loss op-by-op execution returns.
     * The weight sum and the non-zero count differ from step to step, so a divisor (or a loss sum)
     * taken from the host while a capture records, and replayed afterwards, shows as a wrong loss.
     */
    @ParameterizedTest(name = "weightedLossEveryStep mode={0} loss={1} reduction={2}")
    @MethodSource("weightedLossCases")
    void testWeightedLossMatchesSlotBySlotEveryStep(GraphExecutionMode mode, WeightedLoss loss,
                                                    LossReduce reduction) {
        String backend = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        boolean cuda = backend.contains("cuda") || backend.contains("jcublas");
        assumeTrue(cuda || mode != GraphExecutionMode.CUDA_GRAPHS, "CUDA_GRAPHS requires the CUDA backend");

        long seed = 5151L;
        INDArray[][] expected = referenceLossOutputs(seed, loss, reduction);

        SameDiff g = buildLossGraph(seed, loss, reduction);
        sd = g;
        g.setGraphExecutionMode(mode);
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);

        for (int s = 0; s < STEPS; s++) {
            Map<String, INDArray> actual = g.output(stepLossInputs(s, loss), "loss", "out");
            assertTrue(expected[s][0].equalsWithEps(actual.get("loss"), 1e-4),
                    mode + " " + loss + " " + reduction + " loss diverged from SLOT_BY_SLOT at step " + s
                            + "\nexpected=" + expected[s][0] + "\nactual=" + actual.get("loss"));
            assertTrue(expected[s][1].equalsWithEps(actual.get("out"), 1e-4),
                    mode + " " + loss + " " + reduction + " chain behind the loss diverged from SLOT_BY_SLOT"
                            + " at step " + s + "\nexpected=" + expected[s][1] + "\nactual=" + actual.get("out"));
        }

        DspPlanAssertions.assertNoCaptureFailures(g, mode + " " + loss + " " + reduction + " weighted loss");
        DspPlanAssertions.assertNoPhaseContractViolations(g);
    }

    @ParameterizedTest(name = "hostReadbackLiveGap mode={0} op={1}")
    @MethodSource("liveGapCases")
    void testHostReadbackOpStaysLiveGap(GraphExecutionMode mode, SegmentOp op) {
        String backend = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        assumeTrue(backend.contains("cuda") || backend.contains("jcublas"),
                "DSP graph capture requires CUDA backend");

        long seed = 4242L;
        INDArray[] expected = referenceOutputs(seed, op);

        SameDiff g = buildGraph(seed, op);
        sd = g;
        g.setGraphExecutionMode(mode);
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);

        for (int s = 0; s < STEPS; s++) {
            INDArray actual = g.output(stepInputs(s, op), "out").get("out");
            assertTrue(expected[s].equalsWithEps(actual, 1e-4),
                    mode + " " + op.opName + " diverged from SLOT_BY_SLOT at step " + s
                            + " (host-readback op replayed from a capture?)\nexpected="
                            + expected[s] + "\nactual=" + actual);
        }

        DspDebugger.PlanReport report = DspDebugger.attach(g).analyzePlan();
        boolean hasSegmentOp = report.slots.stream().anyMatch(slot -> op.opName.equals(slot.opName));
        assertTrue(hasSegmentOp, "plan must contain a " + op.opName + " slot: " + report.slots);

        // A capture that recorded the host-readback op would throw inside the
        // CUDA helper and mark the segment captureFailed.
        DspPlanAssertions.assertNoCaptureFailures(g, mode + " " + op.opName + " host-readback gap");
        DspPlanAssertions.assertNoPhaseContractViolations(g);

        if (mode == GraphExecutionMode.CUDA_GRAPHS) {
            boolean hasLiveSegment = false;
            for (DspDebugger.SegmentReport seg : report.segments) {
                if (!seg.capturable) {
                    hasLiveSegment = true;
                    break;
                }
            }
            log.info("hostReadbackLiveGap mode={} op={} segments={} captured={}",
                    mode, op.opName, report.segments, DspPlanAssertions.getCapturedGraphSegmentCount(g));
            assertTrue(hasLiveSegment,
                    "CUDA_GRAPHS must place " + op.opName + " in a non-capturable (live) segment: "
                            + report.segments);
            assertTrue(DspPlanAssertions.getCapturedGraphSegmentCount(g) >= 1,
                    "the matmul segments around the live gap must still be captured: " + report.segments);
        }
    }
}
