package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.*;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests that view ops (reshape_no_copy, expand_dims, strided_slice) produce
 * correct results during DSP graph capture+replay with
 * tritonMergedCaptureThroughViews=true.
 *
 * View ops share their DataBuffer with the input. During merged capture, their
 * buffer addresses are baked into the CUDA graph. If the parent's DataBuffer
 * address changes between steps (reallocation), the captured view op reads
 * from stale addresses → wrong output.
 */
@Slf4j
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
public class TestDspViewCaptureCorrectness {

    private static final float TOL = 2.0f;
    private static final int STEPS = 20;
    private static final long SEED = 42;

    @AfterEach
    void cleanup() {
        Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
    }

    private static INDArray detWeight(java.util.Random rng, int... shape) {
        int size = shape[0];
        for (int i = 1; i < shape.length; i++) size *= shape[i];
        float[] data = new float[size];
        for (int i = 0; i < size; i++) data[i] = (float)rng.nextGaussian() * 0.1f;
        return Nd4j.createFromArray(data).reshape(shape);
    }

    private SameDiff buildGraph(java.util.Random rng, int dim, boolean hasReshape, boolean hasExpand) {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, -1, dim);
        SDVariable w1 = g.var("w1", detWeight(rng, dim, dim));
        SDVariable h = g.mmul("mm", x, w1);
        if (hasReshape) {
            h = g.reshape("rs", h, 1, dim);
        }
        if (hasExpand) {
            h = g.expandDims("exp", h, 0);
        }
        SDVariable w2 = g.var("w2", detWeight(rng, dim, 8));
        g.mmul("out", h, w2);
        g.setOutputs("out");
        return g;
    }

    // ── Test: view ops with mergedCaptureThroughViews ─────────────────
    // Uses tritonCompileAll=false to isolate view address issue from
    // Triton FP differences.

    @Test
    @DisplayName("no-view graph: self-consistency for capture variants")
    void testNoViewSelfConsistency() {
        runViewSuite("NO_VIEW", false, false);
    }

    @Test
    @DisplayName("reshape view: self-consistency for capture variants")
    void testReshapeViewSelfConsistency() {
        runViewSuite("RESHAPE_VIEW", true, false);
    }

    @Test
    @DisplayName("expand_dims view: self-consistency for capture variants")
    void testExpandViewSelfConsistency() {
        runViewSuite("EXPAND_VIEW", false, true);
    }

    @Test
    @DisplayName("reshape+expand_dims: self-consistency for capture variants")
    void testReshapeExpandViewSelfConsistency() {
        runViewSuite("BOTH_VIEWS", true, true);
    }

    private void runViewSuite(String tag, boolean hasReshape, boolean hasExpand) {
        int dim = (hasReshape || hasExpand) ? 64 : 64;

        // Test 1: capture=true, no triton compilation, no merged views
        runViewSubtest(tag + "_nativeCap", dim, hasReshape, hasExpand,
                false, true, false, 0);

        // Test 2: capture=true + compileAll=true + mergedViews=false
        runViewSubtest(tag + "_tritonCap_noMerge", dim, hasReshape, hasExpand,
                true, true, false, 0);

        // Test 3: capture=true + compileAll=true + mergedViews=true (OPTIMAL)
        runViewSubtest(tag + "_tritonCap_mergedViews", dim, hasReshape, hasExpand,
                true, true, true, 0);
    }

    private void runViewSubtest(String label, int dim, boolean hasReshape, boolean hasExpand,
                                 boolean compileAll, boolean graphCapture,
                                 boolean mergedViews, int expectedMismatch) {
        try {
            Nd4j.getEnvironment().setTritonCompileAll(compileAll);
            Nd4j.getEnvironment().setTritonGraphCapture(graphCapture);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(mergedViews);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);
            Nd4j.getEnvironment().setCublasCaptureWorkspace(true);

            // Run TWO identical graphs — same seed, same weights
            java.util.Random rng1 = new java.util.Random(SEED);
            SameDiff g1 = buildGraph(rng1, dim, hasReshape, hasExpand);
            g1.setDspAutoCompileEnabled(true);
            g1.setDspNativeAutoCompileEnabled(true);
            g1.setGraphExecutionMode(GraphExecutionMode.AUTO);

            java.util.Random rng2 = new java.util.Random(SEED);
            SameDiff g2 = buildGraph(rng2, dim, hasReshape, hasExpand);
            g2.setDspAutoCompileEnabled(true);
            g2.setDspNativeAutoCompileEnabled(true);
            g2.setGraphExecutionMode(GraphExecutionMode.AUTO);

            int mismatchCount = 0;
            double worstDiff = 0;
            int worstStep = -1;

            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.randn(DataType.FLOAT, 1, dim);
                Map<String, INDArray> ph = Collections.singletonMap("x", input);

                INDArray out1 = g1.output(ph, "out").get("out");
                INDArray out2 = g2.output(ph, "out").get("out");

                double maxDiff = Transforms.abs(out1.sub(out2)).maxNumber().doubleValue();
                if (maxDiff > 1e-3) {
                    mismatchCount++;
                    if (maxDiff > worstDiff) { worstDiff = maxDiff; worstStep = step; }
                    log.warn("[{}] step {}: maxDiff={}", label, step, maxDiff);
                }
            }

            g1.close();
            g2.close();

            String status = (mismatchCount <= expectedMismatch) ? "PASS" : "FAIL";
            log.info("[{}] {} — {}/{} diverge, worst={} at step {} (expected ≤{})",
                    label, status, mismatchCount, STEPS, worstDiff, worstStep, expectedMismatch);

            assertTrue(mismatchCount <= expectedMismatch,
                    String.format("[%s] %d/%d diverge (worst=%.6f). Expected ≤%d.",
                            label, mismatchCount, STEPS, worstDiff, expectedMismatch));

        } catch (Exception e) {
            log.error("[{}] Exception: {}", label, e.getMessage());
            if (expectedMismatch == 0) fail(label + " Unexpected exception: " + e.getMessage());
        } finally {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
        }
    }

    private static SameDiff buildStaticSiblingSliceGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 1, 2, 12);
        g.stridedSlice("q", x,
                new long[]{0, 0, 0}, new long[]{1, 2, 4}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);
        g.stridedSlice("k", x,
                new long[]{0, 0, 4}, new long[]{1, 2, 8}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);
        g.stridedSlice("v", x,
                new long[]{0, 0, 8}, new long[]{1, 2, 12}, new long[]{1, 1, 1},
                0, 0, 0, 0, 0);
        g.setOutputs("q", "k", "v");
        return g;
    }

    @Test
    @DisplayName("three static strided slices remain exact after Triton capture and replay")
    void testStaticSiblingStridedSlicesFrozenReplay() {
        SameDiff compiled = null;
        SameDiff reference = null;
        String prevIncludeTypes = Nd4j.getEnvironment().tritonIncludeTypes();
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonIncludeTypes("DATA_MOVEMENT");
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);

            compiled = buildStaticSiblingSliceGraph();
            compiled.setDspAutoCompileEnabled(true);
            compiled.setDspNativeAutoCompileEnabled(true);
            compiled.setGraphExecutionMode(GraphExecutionMode.AUTO);

            reference = buildStaticSiblingSliceGraph();
            reference.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);

            String[] outputs = {"q", "k", "v"};
            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.arange(24).castTo(DataType.FLOAT)
                        .reshape(1, 2, 12).addi(step * 100.0);
                Map<String, INDArray> actual = compiled.output(
                        Collections.singletonMap("x", input.dup()), outputs);
                Map<String, INDArray> expected = reference.output(
                        Collections.singletonMap("x", input.dup()), outputs);

                for (String output : outputs) {
                    double maxDiff = Transforms.abs(
                            actual.get(output).sub(expected.get(output))).maxNumber().doubleValue();
                    assertTrue(maxDiff <= 1e-6,
                            String.format("step=%d output=%s maxDiff=%g", step, output, maxDiff));
                }
            }

            DspPlanAssertions.assertPhaseReached(compiled, PlanPhase.SHAPES_FROZEN,
                    "static sibling slices should reach frozen replay");
            int replayMode = DspPlanAssertions.getSegmentReplayMode(compiled, 0);
            assertTrue(DspPlanAssertions.isReplayMode(replayMode),
                    "static sibling slices must exercise a replay handle, replayMode=" + replayMode);
            DspPlanAssertions.assertNoCaptureFailures(compiled,
                    "static sibling slices after " + STEPS + " executions");
            DspPlanAssertions.assertNoPhaseContractViolations(compiled,
                    "static sibling slices after " + STEPS + " executions");
        } finally {
            Nd4j.getEnvironment().setTritonIncludeTypes(prevIncludeTypes);
            if (compiled != null) compiled.close();
            if (reference != null) reference.close();
        }
    }

    private static SameDiff buildMaskedStaticSliceGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 2, 3, 8);
        g.stridedSlice("even", x,
                new long[]{99, 99, 0}, new long[]{-99, -99, 8}, new long[]{1, 1, 2},
                0b011, 0b011, 0, 0, 0);
        g.stridedSlice("odd", x,
                new long[]{99, 99, 1}, new long[]{-99, -99, 8}, new long[]{1, 1, 2},
                0b011, 0b011, 0, 0, 0);
        g.stridedSlice("tail", x,
                new long[]{99, 99, 0}, new long[]{-99, -99, 7}, new long[]{1, 1, 2},
                0b011, 0b011, 0, 0, 0);
        g.setOutputs("even", "odd", "tail");
        return g;
    }

    @Test
    @DisplayName("masked static strided slice uses post-mask coordinates during frozen DSP execution")
    void testMaskedStaticStridedSliceFrozenExecution() {
        SameDiff compiled = null;
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);

            compiled = buildMaskedStaticSliceGraph();
            compiled.setDspAutoCompileEnabled(true);
            compiled.setDspNativeAutoCompileEnabled(true);
            compiled.setGraphExecutionMode(GraphExecutionMode.AUTO);

            String[] outputs = {"even", "odd", "tail"};
            int[] starts = {0, 1, 0};
            int[] ends = {8, 8, 7};
            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.arange(48).castTo(DataType.FLOAT)
                        .reshape(2, 3, 8).addi(step * 100.0);
                Map<String, INDArray> actual = compiled.output(
                        Collections.singletonMap("x", input), outputs);

                for (int outputIndex = 0; outputIndex < outputs.length; outputIndex++) {
                    int columns = 4;
                    float[] expectedValues = new float[2 * 3 * columns];
                    int position = 0;
                    for (int batch = 0; batch < 2; batch++) {
                        for (int row = 0; row < 3; row++) {
                            for (int column = starts[outputIndex]; column < ends[outputIndex]; column += 2) {
                                expectedValues[position++] =
                                        step * 100.0f + batch * 24.0f + row * 8.0f + column;
                            }
                        }
                    }
                    INDArray expected = Nd4j.createFromArray(expectedValues).reshape(2, 3, columns);
                    INDArray output = actual.get(outputs[outputIndex]);

                    assertArrayEquals(new long[]{2, 3, columns}, output.shape(),
                            "step=" + step + " output=" + outputs[outputIndex] + " shape");
                    double maxDiff = Transforms.abs(output.sub(expected)).maxNumber().doubleValue();
                    assertTrue(maxDiff <= 1e-6,
                            String.format("step=%d output=%s masked static slice maxDiff=%g",
                                    step, outputs[outputIndex], maxDiff));
                }
            }

            DspPlanAssertions.assertPhaseReached(compiled, PlanPhase.SHAPES_FROZEN,
                    "masked static slice should reach frozen slot-by-slot execution");
            DspPlanAssertions.assertNoCaptureFailures(compiled,
                    "masked static slice after " + STEPS + " executions");
        } finally {
            if (compiled != null) compiled.close();
        }
    }

    // ------------------------------------------------------------------
    // shrink_axis_mask / new_axis_mask / ellipsis_mask coverage.
    //
    // Vulkan's eager executor resolves strided_slice through the same
    // _preprocess_strided_slice() dense-spec algorithm used by the shared
    // CUSTOM_OP_IMPL (see stridedSliceHelpers.h / VulkanSegmentRecorder's
    // resolveStridedSliceSlot). Each test below hand-derives the expected
    // values by the same canonical semantics (independent of any backend)
    // so the assertions double as a backend-agnostic ("CPU") ground truth
    // check, not merely a Vulkan-vs-Vulkan comparison.
    // ------------------------------------------------------------------

    private static final int DIM0 = 0x1, DIM1 = 0x2, DIM2 = 0x4, DIM3 = 0x8;

    private static SameDiff buildShrinkAxisSliceGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 2, 3, 8);
        // x[:, 1, :] -- shrink_axis_mask removes dim 1 (row index 1) from the output.
        g.stridedSlice("row1", x,
                new long[]{0, 1, 0}, new long[]{2, 2, 8}, new long[]{1, 1, 1},
                DIM0 | DIM2, DIM0 | DIM2, 0, 0, DIM1);
        g.setOutputs("row1");
        return g;
    }

    @Test
    @DisplayName("shrink_axis_mask strided slice (x[:,1,:]) matches ground truth during frozen DSP execution")
    void testShrinkAxisStridedSliceFrozenExecution() {
        SameDiff compiled = null;
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);

            compiled = buildShrinkAxisSliceGraph();
            compiled.setDspAutoCompileEnabled(true);
            compiled.setDspNativeAutoCompileEnabled(true);
            compiled.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.arange(48).castTo(DataType.FLOAT)
                        .reshape(2, 3, 8).addi(step * 100.0);
                Map<String, INDArray> actual = compiled.output(
                        Collections.singletonMap("x", input), Collections.singletonList("row1"));

                float[] expectedValues = new float[2 * 8];
                int position = 0;
                for (int batch = 0; batch < 2; batch++) {
                    for (int column = 0; column < 8; column++) {
                        expectedValues[position++] = step * 100.0f + batch * 24.0f + 1 * 8.0f + column;
                    }
                }
                INDArray expected = Nd4j.createFromArray(expectedValues).reshape(2, 8);
                INDArray output = actual.get("row1");

                assertArrayEquals(new long[]{2, 8}, output.shape(),
                        "step=" + step + " shrink_axis output shape");
                double maxDiff = Transforms.abs(output.sub(expected)).maxNumber().doubleValue();
                assertTrue(maxDiff <= 1e-6,
                        String.format("step=%d shrink_axis maxDiff=%g", step, maxDiff));
            }

            DspPlanAssertions.assertPhaseReached(compiled, PlanPhase.SHAPES_FROZEN,
                    "shrink_axis slice should reach frozen slot-by-slot execution");
            DspPlanAssertions.assertNoCaptureFailures(compiled,
                    "shrink_axis slice after " + STEPS + " executions");
        } finally {
            if (compiled != null) compiled.close();
        }
    }

    private static SameDiff buildNewAxisSliceGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 2, 3, 8);
        // x[newaxis, :, :, :] -- new_axis_mask inserts a leading size-1 dim.
        g.stridedSlice("expanded", x,
                new long[]{0, 99, 99, 99}, new long[]{0, -99, -99, -99}, new long[]{1, 1, 1, 1},
                DIM1 | DIM2 | DIM3, DIM1 | DIM2 | DIM3, 0, DIM0, 0);
        g.setOutputs("expanded");
        return g;
    }

    @Test
    @DisplayName("new_axis_mask strided slice (x[newaxis]) matches ground truth during frozen DSP execution")
    void testNewAxisStridedSliceFrozenExecution() {
        SameDiff compiled = null;
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);

            compiled = buildNewAxisSliceGraph();
            compiled.setDspAutoCompileEnabled(true);
            compiled.setDspNativeAutoCompileEnabled(true);
            compiled.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.arange(48).castTo(DataType.FLOAT)
                        .reshape(2, 3, 8).addi(step * 100.0);
                Map<String, INDArray> actual = compiled.output(
                        Collections.singletonMap("x", input), Collections.singletonList("expanded"));

                INDArray expected = input.dup().reshape(1, 2, 3, 8);
                INDArray output = actual.get("expanded");

                assertArrayEquals(new long[]{1, 2, 3, 8}, output.shape(),
                        "step=" + step + " new_axis output shape");
                double maxDiff = Transforms.abs(output.sub(expected)).maxNumber().doubleValue();
                assertTrue(maxDiff <= 1e-6,
                        String.format("step=%d new_axis maxDiff=%g", step, maxDiff));
            }

            DspPlanAssertions.assertPhaseReached(compiled, PlanPhase.SHAPES_FROZEN,
                    "new_axis slice should reach frozen slot-by-slot execution");
            DspPlanAssertions.assertNoCaptureFailures(compiled,
                    "new_axis slice after " + STEPS + " executions");
        } finally {
            if (compiled != null) compiled.close();
        }
    }

    private static SameDiff buildEllipsisSliceGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 2, 3, 8);
        // x[0, ..., 2:6] -- shrink dim 0, ellipsis covers dim 1 in full, explicit slice on dim 2.
        g.stridedSlice("ellipsisSlice", x,
                new long[]{0, 0, 2}, new long[]{1, 0, 6}, new long[]{1, 1, 1},
                0, 0, DIM1, 0, DIM0);
        g.setOutputs("ellipsisSlice");
        return g;
    }

    @Test
    @DisplayName("ellipsis_mask strided slice (x[0,...,2:6]) matches ground truth during frozen DSP execution")
    void testEllipsisStridedSliceFrozenExecution() {
        SameDiff compiled = null;
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);

            compiled = buildEllipsisSliceGraph();
            compiled.setDspAutoCompileEnabled(true);
            compiled.setDspNativeAutoCompileEnabled(true);
            compiled.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.arange(48).castTo(DataType.FLOAT)
                        .reshape(2, 3, 8).addi(step * 100.0);
                Map<String, INDArray> actual = compiled.output(
                        Collections.singletonMap("x", input), Collections.singletonList("ellipsisSlice"));

                float[] expectedValues = new float[3 * 4];
                int position = 0;
                for (int row = 0; row < 3; row++) {
                    for (int column = 2; column < 6; column++) {
                        expectedValues[position++] = step * 100.0f + 0 * 24.0f + row * 8.0f + column;
                    }
                }
                INDArray expected = Nd4j.createFromArray(expectedValues).reshape(3, 4);
                INDArray output = actual.get("ellipsisSlice");

                assertArrayEquals(new long[]{3, 4}, output.shape(),
                        "step=" + step + " ellipsis output shape");
                double maxDiff = Transforms.abs(output.sub(expected)).maxNumber().doubleValue();
                assertTrue(maxDiff <= 1e-6,
                        String.format("step=%d ellipsis maxDiff=%g", step, maxDiff));
            }

            DspPlanAssertions.assertPhaseReached(compiled, PlanPhase.SHAPES_FROZEN,
                    "ellipsis slice should reach frozen slot-by-slot execution");
            DspPlanAssertions.assertNoCaptureFailures(compiled,
                    "ellipsis slice after " + STEPS + " executions");
        } finally {
            if (compiled != null) compiled.close();
        }
    }

    private static SameDiff buildCombinedMaskSliceGraph() {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", DataType.FLOAT, 2, 3, 8);
        // x[1, newaxis, ..., 1::2] -- shrink dim 0 (batch 1), insert a new axis,
        // ellipsis covers dim 1 in full, explicit strided slice on dim 2.
        g.stridedSlice("combinedMask", x,
                new long[]{1, 0, 0, 1}, new long[]{2, 0, 0, 8}, new long[]{1, 1, 1, 2},
                0, 0, DIM2, DIM1, DIM0);
        g.setOutputs("combinedMask");
        return g;
    }

    @Test
    @DisplayName("shrink+new_axis+ellipsis combined strided slice matches ground truth during frozen DSP execution")
    void testCombinedMaskStridedSliceFrozenExecution() {
        SameDiff compiled = null;
        try {
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonGraphCapture(true);
            Nd4j.getEnvironment().setTritonMergedCaptureThroughViews(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(true);

            compiled = buildCombinedMaskSliceGraph();
            compiled.setDspAutoCompileEnabled(true);
            compiled.setDspNativeAutoCompileEnabled(true);
            compiled.setGraphExecutionMode(GraphExecutionMode.AUTO);

            for (int step = 0; step < STEPS; step++) {
                INDArray input = Nd4j.arange(48).castTo(DataType.FLOAT)
                        .reshape(2, 3, 8).addi(step * 100.0);
                Map<String, INDArray> actual = compiled.output(
                        Collections.singletonMap("x", input), Collections.singletonList("combinedMask"));

                float[] expectedValues = new float[3 * 4];
                int position = 0;
                for (int row = 0; row < 3; row++) {
                    for (int j = 0; j < 4; j++) {
                        int column = 1 + 2 * j;
                        expectedValues[position++] = step * 100.0f + 1 * 24.0f + row * 8.0f + column;
                    }
                }
                INDArray expected = Nd4j.createFromArray(expectedValues).reshape(1, 3, 4);
                INDArray output = actual.get("combinedMask");

                assertArrayEquals(new long[]{1, 3, 4}, output.shape(),
                        "step=" + step + " combined-mask output shape");
                double maxDiff = Transforms.abs(output.sub(expected)).maxNumber().doubleValue();
                assertTrue(maxDiff <= 1e-6,
                        String.format("step=%d combined-mask maxDiff=%g", step, maxDiff));
            }

            DspPlanAssertions.assertPhaseReached(compiled, PlanPhase.SHAPES_FROZEN,
                    "combined-mask slice should reach frozen slot-by-slot execution");
            DspPlanAssertions.assertNoCaptureFailures(compiled,
                    "combined-mask slice after " + STEPS + " executions");
        } finally {
            if (compiled != null) compiled.close();
        }
    }
}
