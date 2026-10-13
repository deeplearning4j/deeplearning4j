/*
 *  SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.nd4j.linalg.ops.NmsReference;
import org.eclipse.deeplearning4j.nd4j.linalg.ops.NmsReference.Variant;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.TritonCacheManager;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppression;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionV3;
import org.nd4j.linalg.api.ops.impl.image.NonMaxSuppressionWithOverlaps;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Runtime-sized outputs (OP_TRAIT_DYNAMIC_OUTPUT_SIZE) inside one DSP plan.
 *
 * The three non_max_suppression ops allocate their output at the capacity
 * {@code min(maxOut, N)} and narrow it to the selected count after the kernel runs. The
 * placeholders keep fixed shapes, so every step must run on the same plan while the count
 * moves between empty, partial and full capacity. Each step checks:
 * <ul>
 *   <li>the selected indices against {@link NmsReference};</li>
 *   <li>shape-dependent consumers (size, gather, sum, abs) of the narrowed output;</li>
 *   <li>a fixed-shape consumer of that chain (post * pickedSum);</li>
 *   <li>an independent matmul chain that capture modes may record.</li>
 * </ul>
 * Over the run the plan handle must not change, and the NMS slot must re-widen its
 * capacity buffer (DYNAMIC_OUTPUT_REWIDEN) instead of being reallocated
 * (step3-shape-reassign). Under CUDA_GRAPHS the NMS slot executes live while the matmul
 * chain is captured, with no capture failures.
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("Runtime-sized outputs under DSP")
public class DspDynamicOutputSizeTest {

    private static final int N = 12;
    private static final int ROWS = 4;
    private static final int DIM = 16;
    private static final double IOU_THRESHOLD = 0.5;
    private static final double SCORE_THRESHOLD = 0.25;
    /**
     * Scores above the threshold at each step. Covers repeated counts, empty after partial,
     * empty twice in a row, empty to non-empty, and full capacity after empty.
     */
    private static final int[] PASSING = {5, 5, 0, 12, 1, 12, 3, 0, 0, 7, 12, 2, 9, 4};
    private static final String[] OUTPUTS = {"sel", "selAbs", "count", "pickedSum", "post", "mixed"};
    private static final Pattern NMS_REASSIGN =
            Pattern.compile("step3-shape-reassign: slot [0-9]+ \\(non_max_suppression");

    enum Route { OUTPUT, OUTPUT_DIRECT }

    static Stream<Arguments> cases() {
        List<Arguments> args = new ArrayList<>();
        GraphExecutionMode[] modes = {GraphExecutionMode.SLOT_BY_SLOT, GraphExecutionMode.AUTO,
                GraphExecutionMode.CUDA_GRAPHS, GraphExecutionMode.TRITON};
        for (GraphExecutionMode mode : modes)
            for (Variant variant : Variant.values())
                for (Route route : Route.values())
                    args.add(Arguments.of(mode, variant, route));
        return args.stream();
    }

    @ParameterizedTest(name = "{0} {1} {2}")
    @MethodSource("cases")
    void runtimeCountFollowsEveryStepOnOnePlan(GraphExecutionMode mode, Variant variant, Route route) {
        assumeMode(mode);
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int diagMask = nativeOps.dspDiagGetEnabledMask(), diagLevel = nativeOps.dspDiagGetLevel();
        String config = mode + " " + variant + " " + route;

        Nd4j.getRandom().setSeed(42);
        INDArray w1 = Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f);
        INDArray w2 = Nd4j.randn(DataType.FLOAT, DIM, DIM).muli(0.1f);
        SameDiff g = buildGraph(variant, w1.dup(), w2.dup());
        try {
            // SHAPE carries the step-3 reuse decisions for every slot.
            DspDiagnostics.setCategories(diagMask | DspDiagnostics.SHAPE);
            DspDiagnostics.clear();
            g.setGraphExecutionMode(mode);
            g.setDspAutoCompileEnabled(true);
            g.setDspNativeAutoCompileEnabled(true);

            long planAddress = 0;
            for (int s = 0; s < PASSING.length; s++) {
                Step step = step(variant, s);
                String label = config + " step " + s + " (passing=" + PASSING[s] + ")";
                Map<String, INDArray> out = route == Route.OUTPUT
                        ? g.output(step.placeholders(), OUTPUTS)
                        : g.outputDirect(step.placeholders(), OUTPUTS);
                checkStep(variant, step, w1, w2, out, label);

                Pointer handle = g.dsp().getNativePlanHandle();
                assertNotNull(handle, label + ": DSP must have compiled a native plan");
                assertFalse(handle.isNull(), label + ": DSP must have compiled a native plan");
                // The first step may still be warming up; from then on the plan is fixed.
                if (s == 1) {
                    planAddress = handle.address();
                } else if (s > 1) {
                    assertEquals(planAddress, handle.address(),
                            label + ": a runtime-sized output must not compile a new plan");
                }
            }

            String json = DspDiagnostics.getJsonReport();
            assertTrue(json.contains("DYNAMIC_OUTPUT_REWIDEN"),
                    config + ": the NMS slot must re-widen its narrowed output to the capacity buffer");
            Matcher reassign = NMS_REASSIGN.matcher(json);
            if (reassign.find()) {
                int from = Math.max(0, reassign.start() - 200);
                int to = Math.min(json.length(), reassign.end() + 400);
                throw new AssertionError(config + ": the NMS capacity buffer was reallocated instead of re-widened: "
                        + json.substring(from, to));
            }

            DspDebugger.PlanReport report = DspDebugger.attach(g).analyzePlan();
            assertTrue(report.slots.stream().anyMatch(slot -> variant.opName.equals(slot.opName)),
                    config + ": plan must contain a " + variant.opName + " slot: " + report.slots);
            DspPlanAssertions.assertNoCaptureFailures(g, config);
            DspPlanAssertions.assertNoPhaseContractViolations(g, config);
            if (mode == GraphExecutionMode.CUDA_GRAPHS) {
                log.info("{} segments={} captured={}", config, report.segments,
                        DspPlanAssertions.getCapturedGraphSegmentCount(g));
                assertTrue(report.segments.stream().anyMatch(segment -> !segment.capturable),
                        config + ": the runtime-sized NMS slot must execute in a live segment: " + report.segments);
                assertTrue(DspPlanAssertions.getCapturedGraphSegmentCount(g) >= 1,
                        config + ": the independent matmul chain must still be captured: " + report.segments);
            }
        } finally {
            g.close();
            DspDiagnostics.setCategories(diagMask);
            DspDiagnostics.setLevel(diagLevel);
        }
    }

    /**
     * data -> nms(data, abs(logits)) -> sel -> {size, gather -> sum, abs}, plus an independent
     * x -> mm1 -> tanh -> mm2 -> tanh chain whose result is also scaled by the gathered sum.
     */
    private static SameDiff buildGraph(Variant variant, INDArray w1, INDArray w2) {
        SameDiff g = SameDiff.create();
        SDVariable data = variant == Variant.OVERLAPS
                ? g.placeHolder("data", DataType.FLOAT, N, N)
                : g.placeHolder("data", DataType.FLOAT, N, 4);
        SDVariable logits = g.placeHolder("logits", DataType.FLOAT, N);
        SDVariable x = g.placeHolder("x", DataType.FLOAT, ROWS, DIM);
        SDVariable vw1 = g.var("w1", w1);
        SDVariable vw2 = g.var("w2", w2);

        // Device-produced scores: the op reads them on the device, never from a host copy.
        SDVariable scores = g.math().abs("scores", logits);
        SDVariable maxOut = g.constant("maxOut", Nd4j.scalar(DataType.INT, N));
        SDVariable iouThreshold = g.constant("iouThreshold", Nd4j.scalar(DataType.FLOAT, (float) IOU_THRESHOLD));
        SDVariable scoreThreshold = g.constant("scoreThreshold", Nd4j.scalar(DataType.FLOAT, (float) SCORE_THRESHOLD));
        DynamicCustomOp nms;
        switch (variant) {
            case V2:
                nms = new NonMaxSuppression(g, data, scores, maxOut, iouThreshold, scoreThreshold);
                break;
            case V3:
                nms = new NonMaxSuppressionV3(g, data, scores, maxOut, iouThreshold, scoreThreshold);
                break;
            default:
                nms = new NonMaxSuppressionWithOverlaps(g, data, scores, maxOut, iouThreshold, scoreThreshold);
                break;
        }
        SDVariable sel = nms.outputVariable().rename("sel");

        g.size("count", sel);
        g.math().abs("selAbs", sel);
        SDVariable pickedSum = g.sum("pickedSum", g.gather("picked", data, sel, 0));
        SDVariable post = g.math().tanh("post", g.mmul("mm2", g.math().tanh("pre", g.mmul("mm1", x, vw1)), vw2));
        post.mul("mixed", pickedSum);
        return g;
    }

    private static void checkStep(Variant variant, Step step, INDArray w1, INDArray w2,
                                  Map<String, INDArray> out, String label) {
        int[] expected = NmsReference.select(variant, step.data, step.scores, N, IOU_THRESHOLD, SCORE_THRESHOLD);
        NmsReference.assertSelection(expected, out.get("sel"), label + ": sel");
        NmsReference.assertSelection(expected, out.get("selAbs"), label + ": abs(sel)");
        assertEquals(expected.length, out.get("count").getLong(0), label + ": size(sel)");

        double expectedSum = 0;
        for (int index : expected)
            for (double v : step.data[index])
                expectedSum += v;
        assertEquals(expectedSum, out.get("pickedSum").getDouble(0), 1e-4,
                label + ": sum(gather(data, sel))");

        INDArray expectedPost = Transforms.tanh(Transforms.tanh(step.x.mmul(w1)).mmul(w2));
        INDArray post = out.get("post");
        assertTrue(expectedPost.equalsWithEps(post, 2e-3),
                label + ": independent matmul chain\nexpected=" + expectedPost + "\nactual=" + post);
        INDArray expectedMixed = expectedPost.mul(expectedSum);
        INDArray mixed = out.get("mixed");
        assertTrue(expectedMixed.equalsWithEps(mixed, 2e-3 * Math.max(1.0, Math.abs(expectedSum))),
                label + ": fixed-shape consumer of the runtime-sized chain\nexpected=" + expectedMixed
                        + "\nactual=" + mixed);
    }

    private static final class Step {
        final double[][] data;
        final double[] scores;
        final double[] logits;
        final INDArray x;

        Step(double[][] data, double[] scores, double[] logits, INDArray x) {
            this.data = data;
            this.scores = scores;
            this.logits = logits;
            this.x = x;
        }

        Map<String, INDArray> placeholders() {
            Map<String, INDArray> ph = new HashMap<>();
            ph.put("data", NmsReference.matrix(data, data[0].length, DataType.FLOAT));
            ph.put("logits", NmsReference.vector(logits, DataType.FLOAT));
            ph.put("x", x);
            return ph;
        }
    }

    /**
     * Inputs for step {@code s}. Every third step, and every full-capacity step, uses
     * non-overlapping boxes (identity overlaps) so the count equals the number of passing
     * scores; the other steps use random boxes or overlaps so suppression also varies.
     */
    private static Step step(Variant variant, int s) {
        Random rng = new Random(7919L * (s + 1) + variant.ordinal());
        int passing = PASSING[s];
        boolean separated = passing == N || s % 3 == 0;
        double[][] boxes = separated
                ? NmsReference.separatedBoxes(N)
                : NmsReference.randomBoxes(rng, N, 4, IOU_THRESHOLD, 0.02);
        double[][] data;
        if (variant != Variant.OVERLAPS)
            data = boxes;
        else
            data = separated ? NmsReference.iouMatrix(boxes) : NmsReference.randomOverlaps(rng, N, IOU_THRESHOLD);

        // Passing scores (31 - k)/32 at shuffled positions, the rest 1/8; all exact in FLOAT.
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < N; i++)
            order.add(i);
        Collections.shuffle(order, rng);
        double[] scores = new double[N];
        double[] logits = new double[N];
        for (int i = 0; i < N; i++)
            scores[i] = 0.125;
        for (int k = 0; k < passing; k++)
            scores[order.get(k)] = (31 - k) / 32.0;
        // Half of the logits are negative so the device-side abs produces the scores.
        for (int i = 0; i < N; i++)
            logits[i] = (i % 2 == 0) ? scores[i] : -scores[i];

        Nd4j.getRandom().setSeed(500L + s);
        INDArray x = Nd4j.randn(DataType.FLOAT, ROWS, DIM);
        return new Step(data, scores, logits, x);
    }

    private static void assumeMode(GraphExecutionMode mode) {
        if (mode == GraphExecutionMode.CUDA_GRAPHS) {
            String backend = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
            assumeTrue(backend.contains("cuda") || backend.contains("jcublas"),
                    "CUDA graph capture requires the CUDA backend");
        } else if (mode == GraphExecutionMode.TRITON) {
            assumeTrue(TritonCacheManager.isTritonAvailable(), "Triton is not available in this build");
        }
    }
}
