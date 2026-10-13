/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The Triton attention emitters write output 0 only, so an attention op whose other outputs
 * (ONNX present K/V, dot_product_attention_v2 weights and logits) are read must run natively
 * and leave those outputs as the native op writes them.
 *
 * <p>TritonIRBuilder::describeAttentionContract rejects an attention op whose other outputs
 * are requested or consumed. TritonGraphBackend used to patch present K/V after a Triton
 * segment instead (composePresentKv). Behind the contract that pass only reached outputs
 * nobody read, and it scattered the wrong rows: the first token of a rank-3 K landed in the
 * last present row, and dot_product_attention_v2's values went into its weights. It was
 * deleted on 2026-10-04, so the contract alone keeps these outputs right.</p>
 *
 * <p>Each case checks {@link #STEPS} steps of fresh inputs against the same graph run with
 * the DSP off. With the other outputs unread the attention must compile in Triton. That case
 * is the control: the read cases differ from a Triton-compiled attention only in which
 * outputs are read.</p>
 */
class TritonAttentionAuxOutputContractTest {
    private static final int HEAD_DIM = 64;
    private static final int SEQ = 32;
    /** Past K/V rows, so ONNX present K/V concatenate two sources. */
    private static final int PAST = 16;
    private static final int Q_HEADS = 4;
    private static final int KV_HEADS = 2;
    private static final double SCALE = 0.125;
    /** Covers compile, slot-by-slot, capture and several replays. */
    private static final int STEPS = 6;
    /** Triton attention (TF32) against the native op. */
    private static final double OUTPUT_TOLERANCE = 1e-2;
    /** The native op against itself: present K/V are copies, weights and logits one kernel's. */
    private static final double AUX_TOLERANCE = 1e-5;

    /** How the graph reads the attention's outputs other than output 0. */
    enum Read {
        /** Only output 0 is requested, so the attention compiles in Triton. */
        UNREAD,
        /** The other outputs are requested graph outputs. */
        REQUESTED,
        /** Each other output feeds an op whose output is requested. */
        CONSUMED
    }

    /** GQA over past K/V: outputs are [attention, present K, present V], both [1, kvH, PAST + SEQ, D]. */
    @ParameterizedTest(name = "{0}")
    @EnumSource(Read.class)
    void onnxPresentKeyValueMatchNative(Read read) {
        long[] pastShape = {1, KV_HEADS, PAST, HEAD_DIM};
        Map<String, long[]> placeholders = Map.of(
                "q", new long[] {1, SEQ, Q_HEADS * HEAD_DIM},
                "k", new long[] {1, SEQ, KV_HEADS * HEAD_DIM},
                "v", new long[] {1, SEQ, KV_HEADS * HEAD_DIM},
                "past_k", pastShape,
                "past_v", pastShape);
        check("onnx_multi_head_attention", read, placeholders,
                (sd, p) -> new OnnxMultiHeadAttention(sd, p.get("q"), p.get("k"), p.get("v"), null,
                        p.get("past_k"), p.get("past_v"), Q_HEADS, SCALE, true).outputVariables(),
                (feed, outputs) -> {
                    // The baseline itself: present = concat(past, current K/V as BHSD) on the
                    // sequence axis, so an op that wrote both wrong cannot pass.
                    double factor = read == Read.CONSUMED ? 2.0 : 1.0;
                    for (int o = 1; o < outputs.length; o++) {
                        INDArray current = feed.get(o == 1 ? "k" : "v")
                                .reshape(1, SEQ, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3);
                        try (INDArray present = Nd4j.concat(2, feed.get(o == 1 ? "past_k" : "past_v"), current)
                                .muli(factor)) {
                            assertArrayEquals(present.shape(), outputs[o].shape(), "native present shape");
                            assertArrayEquals(present.data().asFloat(), outputs[o].data().asFloat(),
                                    "native present " + (o == 1 ? "K" : "V") + " is not concat(past, current)");
                        }
                    }
                });
    }

    /** BSHD causal attention: outputs are [attention, weights, logits], the last two [1, H, SEQ, SEQ]. */
    @ParameterizedTest(name = "{0}")
    @EnumSource(Read.class)
    void dotProductAttentionWeightsAndLogitsMatchNative(Read read) {
        long[] shape = {1, SEQ, Q_HEADS, HEAD_DIM};
        check("dot_product_attention_v2", read, Map.of("q", shape, "k", shape, "v", shape),
                (sd, p) -> new DotProductAttentionV2(sd, p.get("q"), p.get("v"), p.get("k"), null, null,
                        null, null, null, null, SCALE, 0.0, true, false).outputVariables(),
                (feed, outputs) -> { });
    }

    /** Declares the attention over the named placeholders and returns all of its outputs. */
    @FunctionalInterface
    private interface AttentionDeclaration {
        SDVariable[] declare(SameDiff sd, Map<String, SDVariable> placeholders);
    }

    /** Checks one step's DSP-off outputs, in request order, against the step's feed. */
    @FunctionalInterface
    private interface BaselineCheck {
        void verify(Map<String, INDArray> feed, INDArray[] outputs);
    }

    /**
     * Runs {@link #STEPS} steps of fresh FLOAT feeds with the DSP off, then with it on in the
     * serving profile, and compares every requested output step by step.
     */
    private static void check(String op, Read read, Map<String, long[]> placeholders,
                              AttentionDeclaration declaration, BaselineCheck baselineCheck) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires CUDA with Triton");
        assumeTrue(NativeOpsHolder.getInstance().getDeviceNativeOps().isTritonAvailable(), "Requires Triton");
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        int mask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
        int level = Nd4j.getNativeOps().dspDiagGetLevel();
        Nd4j.getRandom().setSeed(20261004L);
        List<Map<String, INDArray>> feeds = new ArrayList<>();
        for (int step = 0; step < STEPS; step++) {
            Map<String, INDArray> feed = new HashMap<>();
            // Map.of iterates in a per-JVM order; sorted names keep the seeded feeds reproducible.
            new TreeMap<>(placeholders).forEach((name, shape) -> feed.put(name, Nd4j.randn(DataType.FLOAT, shape)));
            feeds.add(feed);
        }
        List<INDArray[]> expected = new ArrayList<>();
        List<INDArray[]> actual = new ArrayList<>();
        try {
            // The serving profile: section fusion, attention in Triton, graph capture.
            Nd4j.getEnvironment().applyOptimalLLMConfig();
            // The plan runs native GEMMs in FP32 whatever this flag says (setCublasWorkspaceForWarmup and
            // setCublasWorkspaceForCapture set DEFAULT or PEDANTIC math). With TF32 on, the DSP-off run would
            // compute the weights' Q.K^T in TF32, about 1e-4 away from the same op under the plan.
            Nd4j.getEnvironment().setCublasTf32Enabled(false);
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            execute(false, op, read, placeholders, declaration, feeds, expected);
            for (int step = 0; step < STEPS; step++) {
                baselineCheck.verify(feeds.get(step), expected.get(step));
            }
            DspDiagnostics.clear();
            execute(true, op, read, placeholders, declaration, feeds, actual);
            for (int step = 0; step < STEPS; step++) {
                for (int o = 0; o < expected.get(step).length; o++) {
                    assertMatches(op + " " + read + " step " + step + " output " + o,
                            o == 0 ? OUTPUT_TOLERANCE : AUX_TOLERANCE, expected.get(step)[o], actual.get(step)[o]);
                }
            }
        } finally {
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(mask);
            DspDiagnostics.setLevel(level);
            InferenceSession.setDynamicShapePlanEnabled(enabled);
            feeds.forEach(feed -> feed.values().forEach(INDArray::close));
            for (List<INDArray[]> results : List.of(expected, actual)) {
                results.forEach(arrays -> Arrays.stream(arrays).forEach(INDArray::close));
            }
        }
    }

    /**
     * Runs every feed through a fresh graph and adds a copy of the requested outputs, in
     * request order (output 0, then the other outputs or their consumers), to {@code results}.
     * With the DSP on, checks that the plan ran the graph, and with the other outputs unread,
     * that the attention compiled in Triton and replayed.
     */
    private static void execute(boolean dsp, String op, Read read, Map<String, long[]> placeholders,
                                AttentionDeclaration declaration, List<Map<String, INDArray>> feeds,
                                List<INDArray[]> results) {
        InferenceSession.setDynamicShapePlanEnabled(dsp);
        try (SameDiff sd = SameDiff.create()) {
            Map<String, SDVariable> variables = new HashMap<>();
            placeholders.forEach((name, shape) -> variables.put(name, sd.placeHolder(name, DataType.FLOAT, shape)));
            SDVariable[] outputs = declaration.declare(sd, variables);
            List<String> requested = new ArrayList<>();
            requested.add(outputs[0].name());
            for (int o = 1; o < outputs.length; o++) {
                if (read == Read.REQUESTED) requested.add(outputs[o].name());
                if (read == Read.CONSUMED) requested.add(outputs[o].mul(2.0).name());
            }
            for (Map<String, INDArray> feed : feeds) {
                Map<String, INDArray> step = sd.output(feed, requested.toArray(new String[0]));
                INDArray[] copies = new INDArray[requested.size()];
                for (int i = 0; i < copies.length; i++) copies[i] = step.get(requested.get(i)).dup('c');
                results.add(copies);
            }
            if (!dsp) return;
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN,
                    op + " " + read + ": the DSP plan must run the graph, not the session fallback");
            if (read != Read.UNREAD) return;
            String report = DspDiagnostics.getJsonReport();
            assertTrue(report.contains("type=FUSED_ATTENTION"),
                    op + " with its other outputs unread must build as a Triton attention section");
            assertFalse(report.contains("outside the emitter contract"),
                    op + " with its other outputs unread is inside the emitter contract");
            assertFalse(report.contains("runs natively"),
                    op + " with its other outputs unread must compile in Triton, not run natively");
            DspPlanAssertions.assertNoCaptureFailures(sd, op + " Triton attention capture");
            DspPlanAssertions.assertTotalGraphReplaysAtLeast(sd, 1, op + " Triton attention replay");
        }
    }

    /** Names the first diverging element; equal infinities (masked logits) match. */
    private static void assertMatches(String what, double tolerance, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), what + " shape");
        float[] e = expected.data().asFloat();
        float[] a = actual.data().asFloat();
        assertEquals(e.length, a.length, what + " length");
        for (int i = 0; i < e.length; i++) {
            if (Float.compare(e[i], a[i]) != 0 && !(Math.abs(e[i] - a[i]) <= tolerance)) {
                fail(what + ": first mismatch at element " + i + " of " + Arrays.toString(expected.shape())
                        + ": expected " + e[i] + ", actual " + a[i]);
            }
        }
    }
}
