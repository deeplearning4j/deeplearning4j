/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A Triton range holding a seven-input onnx_multi_head_attention must reach CUDA graph
 * replay and keep the attention's in-place KV write.
 *
 * <p>The SmolDocling decoder's attention layers carry cache_position as input 6 and write
 * the step's K/V into the plan-owned past caches. compileSegment keyed the compiled range
 * with a contract tag for that form, but executeSegment and the capture module lease rebuilt
 * the key without it. Execution recovered through the live-segment lookup. The lease, which
 * also requires dtype identity, did not, and the first capture of the decoder threw
 * "Triton capture residency artifact is missing". The tag now lives in the segment dtype
 * hash that every lookup shares.</p>
 */
class DspOnnxMhaCachePositionCaptureTest {
    private static final int HEADS = 9;
    private static final int KV_HEADS = 3;
    private static final int HEAD_DIM = 64;
    private static final int HIDDEN = HEADS * HEAD_DIM;
    private static final int KV_HIDDEN = KV_HEADS * HEAD_DIM;
    private static final int CACHE = 32;
    /** Covers compile, slot-by-slot, capture and several replays. */
    private static final int STEPS = 6;
    private static final double TOLERANCE = 1e-4;
    /** TritonGraphBackend_compile.cu's per-segment summary, for a segment with compiled kernels and native ranges. */
    private static final Pattern TRITON_SEGMENT_WITH_NATIVE_RANGE = Pattern.compile(
            "TritonGraphBackend: segment \\[\\d+-\\d+\\] produced [1-9]\\d* stage kernel\\(s\\), \\d+ scratch "
                    + "buffer\\(s\\) and [1-9]\\d* native ordered range\\(s\\)");

    @Test
    void cachePositionAttentionReplaysAndWritesTheCaches() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires CUDA with Triton");
        assumeTrue(NativeOpsHolder.getInstance().getDeviceNativeOps().isTritonAvailable(), "Requires Triton");
        long[] cacheShape = {1, KV_HEADS, CACHE, HEAD_DIM};
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        int categories = Nd4j.getNativeOps().dspDiagGetEnabledMask();
        int level = Nd4j.getNativeOps().dspDiagGetLevel();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            // The serving profile: section fusion, Triton ranges, graph capture.
            Nd4j.getEnvironment().applyOptimalLLMConfig();
            // SEGMENT logs why each segment boundary falls where it does.
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.SEGMENT);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            DspDiagnostics.clear();
            Nd4j.getRandom().setSeed(20261012L);
            // The graph is declared last so it closes before the arrays it was fed.
            try (INDArray weight = Nd4j.rand(DataType.FLOAT, 1, 1, HIDDEN).addi(0.5);
                 INDArray q = Nd4j.create(DataType.FLOAT, 1, 1, HIDDEN);
                 INDArray k = Nd4j.create(DataType.FLOAT, 1, 1, KV_HIDDEN);
                 INDArray v = Nd4j.create(DataType.FLOAT, 1, 1, KV_HIDDEN);
                 INDArray mask = Nd4j.create(DataType.FLOAT, 1, 1, 1, CACHE);
                 INDArray position = Nd4j.scalar(DataType.INT64, 0L);
                 INDArray keyCache = Nd4j.create(DataType.FLOAT, cacheShape);
                 INDArray valueCache = Nd4j.create(DataType.FLOAT, cacheShape);
                 INDArray referenceKeys = Nd4j.create(DataType.FLOAT, cacheShape);
                 INDArray referenceValues = Nd4j.create(DataType.FLOAT, cacheShape);
                 SameDiff sd = SameDiff.create()) {
                // q * weight is the Triton section ahead of the attention; the scale after
                // it keeps the attention inside the compiled range.
                SDVariable weighted = sd.placeHolder("q", DataType.FLOAT, 1, 1, HIDDEN)
                        .mul(sd.constant("q_weight", weight));
                SDVariable attention = new OnnxMultiHeadAttention(sd, weighted,
                        sd.placeHolder("k", DataType.FLOAT, 1, 1, KV_HIDDEN),
                        sd.placeHolder("v", DataType.FLOAT, 1, 1, KV_HIDDEN),
                        sd.placeHolder("mask", DataType.FLOAT, 1, 1, 1, CACHE),
                        sd.placeHolder("past_key", DataType.FLOAT, cacheShape),
                        sd.placeHolder("past_value", DataType.FLOAT, cacheShape),
                        sd.placeHolder("cache_position", DataType.INT64),
                        HEADS, 0.0, false, 1).outputVariables()[0];
                attention.mul("out", 2.0);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("q", q);
                feeds.put("k", k);
                feeds.put("v", v);
                feeds.put("mask", mask);
                feeds.put("past_key", keyCache);
                feeds.put("past_value", valueCache);
                feeds.put("cache_position", position);

                for (int step = 0; step < STEPS; step++) {
                    // New values every step, so a stale replay cannot pass on an earlier output.
                    try (INDArray qValues = Nd4j.randn(DataType.FLOAT, 1, 1, HIDDEN);
                         INDArray kValues = Nd4j.randn(DataType.FLOAT, 1, 1, KV_HIDDEN);
                         INDArray vValues = Nd4j.randn(DataType.FLOAT, 1, 1, KV_HIDDEN)) {
                        q.assign(qValues);
                        k.assign(kValues);
                        v.assign(vValues);
                    }
                    position.assign(step);
                    float[] maskValues = new float[CACHE];
                    Arrays.fill(maskValues, step + 1, CACHE, -1.0e9f);
                    try (INDArray maskRow = Nd4j.createFromArray(maskValues).reshape(1, 1, 1, CACHE)) {
                        mask.assign(maskRow);
                    }

                    // Reference: the native op outside DSP, writing its own copy of the caches.
                    float[] expected;
                    try (INDArray weightedQ = q.mul(weight)) {
                        INDArray[] reference = Nd4j.exec(new OnnxMultiHeadAttention(weightedQ, k, v, mask,
                                referenceKeys, referenceValues, position, HEADS, 0.0, false));
                        try (INDArray scaled = reference[0].mul(2.0)) {
                            expected = scaled.dup('c').data().asFloat();
                        } finally {
                            for (INDArray output : reference) output.close();
                        }
                    }

                    INDArray out = sd.outputSingle(feeds, "out");
                    try (INDArray actual = out.dup('c')) {
                        assertArrayEquals(expected, actual.data().asFloat(), (float) TOLERANCE,
                                "attention output at step " + step);
                    }
                    assertArrayEquals(referenceKeys.data().asFloat(), keyCache.data().asFloat(), 0f,
                            "in-place key write at step " + step);
                    assertArrayEquals(referenceValues.data().asFloat(), valueCache.data().asFloat(), 0f,
                            "in-place value write at step " + step);
                }

                String report = DspDiagnostics.getJsonReport();
                DspPlanAssertions.assertNoCaptureFailures(sd, "cache_position attention capture");
                DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1,
                        "the capture module lease is where the SmolDocling decoder failed");
                // Automatic placement decides whether the two ops share a device, and tests
                // do not pin it. Only a shared device puts the attention inside the Triton range.
                DynamicShapePlan plan = sd.getOrCreateSession().getDynamicShapePlanExecutor().getCurrentPlan();
                int qDevice = deviceOf(plan, weighted.name());
                int attentionDevice = deviceOf(plan, attention.name());
                assumeTrue(qDevice == attentionDevice, "placement split the q section from the attention, "
                        + "so the attention was not inside a Triton range; " + plan.getDeviceAssignmentSummary());
                // Triton declines this attention form, so inside a Triton segment it runs as a
                // native ordered range between the compiled kernels of q * weight and the scale.
                assertTrue(TRITON_SEGMENT_WITH_NATIVE_RANGE.matcher(report).find(),
                        "Triton must compile the range that holds the cache_position attention, running "
                                + "the attention natively inside it");
            }
        } finally {
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(categories);
            DspDiagnostics.setLevel(level);
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    /** The device automatic placement gave the op that produces {@code output}. */
    private static int deviceOf(DynamicShapePlan plan, String output) {
        for (var slot : plan.getSlots()) {
            if (Arrays.asList(slot.getOutputVarNames()).contains(output)) return slot.getTargetDeviceId();
        }
        throw new AssertionError("no DSP slot produces " + output + ": " + plan.getDeviceAssignmentSummary());
    }
}
