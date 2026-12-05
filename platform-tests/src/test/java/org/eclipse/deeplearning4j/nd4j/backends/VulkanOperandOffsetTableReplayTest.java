/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.backends;

import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Regression test for the Vulkan lowering lane's second addressing bug: {@code
 * VulkanSegmentRecorder::mlirMemrefBody} used to bake an operand's {@code offset()} as a literal
 * into its MemRef type, so a decode-like loop advancing a KV-cache slice's offset by one position
 * every step forced a brand-new SPIR-V pipeline build every step, even though neither the slice's
 * shape nor its strides ever changed.
 *
 * <p>The fix keeps every tensor argument's MemRef type flat and offset-free
 * ({@code mlirMemrefBody} now always describes the WHOLE backing allocation, never the view's own
 * shape/strides/offset) and instead threads each operand's current element offset through a
 * recorder-owned {@code OperandOffsetTable} staged buffer, refreshed from each argument's own
 * {@code OperandOffsetSource} before every replay
 * ({@code VulkanSegmentRecorder::prepareReplayInputs}) and added into address computation inside
 * the compiled kernel ({@code VulkanOpLowerings}' {@code flatElementAddress}). Strides stay
 * compile-time specialized exactly as before; only the offset becomes a runtime value.
 *
 * <p>This test feeds the SAME placeholder ("x") three non-overlapping {@code [1, 4]} slices of
 * ONE backing {@code DataBuffer} across three {@code sd.output()} calls on the SAME compiled
 * plan -- the decode-loop shape: identical shape and strides, a different offset every call. It
 * checks both per-step correctness and that {@code VulkanPipelineCache}'s cache-MISS count does
 * not grow after the first call: the offset advance alone must never force a recompile.
 */
@Tag(TagNames.VULKAN)
class VulkanOperandOffsetTableReplayTest {

    @BeforeEach
    void requireVulkan() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN,
                "requires a run with -Dbackend.artifactId=nd4j-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN");
        assumeTrue(Nd4j.getNativeOps().getAvailableDevices() >= 1, "Needs a Vulkan device");
    }

    private static int countOccurrences(String text, String needle) {
        int count = 0;
        int from = 0;
        while (true) {
            int idx = text.indexOf(needle, from);
            if (idx < 0) {
                break;
            }
            count++;
            from = idx + needle.length();
        }
        return count;
    }

    @Test
    void offsetAdvanceAcrossReplaysReusesOnePipeline() {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4);
            SDVariable out = x.add(1.0).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            // One backing allocation wide enough for three non-overlapping [1, 4] slices: the
            // Vulkan analogue of a KV-cache tensor whose write position advances every decode
            // step. Every slice shares the exact same DataBuffer, shape and strides; only its
            // offset (0, 4, 8 elements) differs -- exactly VulkanSegmentRecorder::
            // mlirMemrefBody's old baked-offset churn case.
            INDArray backing = Nd4j.create(DataType.FLOAT, 1, 12);
            int missesAfterFirstStep = -1;
            for (int t = 0; t < 3; t++) {
                INDArray slice = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, (long) t * 4, 'c');
                for (int c = 0; c < 4; c++) {
                    slice.putScalar(new long[]{0, c}, t * 10.0 + c);
                }
                INDArray actual = sd.output(Map.of("x", slice), "out").get("out");
                for (int c = 0; c < 4; c++) {
                    assertEquals(t * 10.0 + c + 1.0, actual.getDouble(0, c), 1e-5,
                            "decode step " + t + " col " + c);
                }
                String diagnostics = DspDiagnostics.getJsonReport();
                int misses = countOccurrences(diagnostics, "VulkanPipelineCache: cache MISS for op");
                if (t == 0) {
                    assertTrue(misses >= 1,
                            "the first decode step must compile at least one pipeline:\n" + diagnostics);
                    missesAfterFirstStep = misses;
                } else {
                    assertEquals(missesAfterFirstStep, misses,
                            "decode step " + t + " recompiled a pipeline that the offset advance alone "
                                    + "should have reused (VulkanSegmentRecorder::mlirMemrefBody must never "
                                    + "bake the view's offset into the compiled pipeline):\n" + diagnostics);
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Two arguments of ONE op that view the SAME DataBuffer at DIFFERENT offsets (the Q/K/V-slices
     * of one fused projection shape). The recorder interns one OperandBinding per DataBuffer, so the
     * offset must be tracked per argument: a shared offset would make {@code a - b} read one slice
     * twice and produce zeros. The two slices also swap places between replays, so each argument's
     * offset has to be re-resolved independently on every call.
     */
    @Test
    void twoViewsOfOneBufferKeepTheirOwnOffsets() {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, 1, 4);
            SDVariable b = sd.placeHolder("b", DataType.FLOAT, 1, 4);
            a.sub(b).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray backing = Nd4j.create(DataType.FLOAT, 1, 8);
            for (int c = 0; c < 8; c++) {
                backing.putScalar(new long[]{0, c}, c * c);
            }
            for (int t = 0; t < 4; t++) {
                long offsetA = (t % 2 == 0) ? 0 : 4;
                long offsetB = 4 - offsetA;
                INDArray viewA = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, offsetA, 'c');
                INDArray viewB = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, offsetB, 'c');
                INDArray actual = sd.output(Map.of("a", viewA, "b", viewB), "out").get("out");
                for (int c = 0; c < 4; c++) {
                    double expected = Math.pow(offsetA + c, 2) - Math.pow(offsetB + c, 2);
                    assertEquals(expected, actual.getDouble(0, c), 1e-4,
                            "replay " + t + " col " + c + " (a@" + offsetA + ", b@" + offsetB + ")");
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** The cause chain of {@code failure}, one {@code class: message} line per link. */
    private static String causeChain(Throwable failure) {
        StringBuilder chain = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause() == t ? null : t.getCause()) {
            chain.append(t.getClass().getName()).append(": ").append(t.getMessage()).append('\n');
        }
        return chain.toString();
    }

    /** The view-span refusal of a {@code [1, 4]} float view at element offset 6 of an 8-float buffer. */
    private static final String OFFSET_6_SPAN_REFUSAL =
            "element offset 6 + reach [0, 3] x 4 B ends at byte 40, past the 32 bytes the buffer holds";

    /** Asserts that {@code failure} is the native view-span refusal of the offset-6 view. */
    private static void assertViewSpanRefusal(RuntimeException failure) {
        String text = causeChain(failure);
        assertTrue(text.contains("layout does not fit its buffer") && text.contains(OFFSET_6_SPAN_REFUSAL),
                "the native array built over the view must refuse its span at construction:\n" + text);
    }

    /**
     * A PLACEHOLDER view whose element offset pushes its reach past the end of its DataBuffer fails
     * closed before any plan sees it. {@code Nd4j.create} builds no native array (the opaque array
     * is created lazily), so the malformed {@code [1, 4]} view at offset 6 of an 8-float buffer
     * exists on the Java side; the first native wrap of it, when {@code sd.output} binds the
     * placeholder, is refused by the NDArray constructors' view-span contract
     * (ShapeUtils::viewSpanRejection). That refusal runs before input staging, so the staging
     * restage of the replica (vulkan NativeDynamicShapePlan restageExternalLogically) never sees the
     * view.
     */
    @Test
    void liveOffsetPastTheAllocationOnAPlaceholderFailsClosedInStaging() {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 1, 4);
            x.add(1.0).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            INDArray backing = Nd4j.create(DataType.FLOAT, 1, 8);
            for (int c = 0; c < 8; c++) {
                backing.putScalar(new long[]{0, c}, c);
            }
            // Well-formed views at offsets 0 and 4 record the segment and carry the plan to replay.
            for (int t = 0; t < 6; t++) {
                long offset = (t % 2 == 0) ? 0 : 4;
                INDArray view = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, offset, 'c');
                INDArray actual = sd.output(Map.of("x", view), "out").get("out");
                for (int c = 0; c < 4; c++) {
                    assertEquals(offset + c + 1.0, actual.getDouble(0, c), 1e-5,
                            "call " + t + " col " + c + " (x@" + offset + ")");
                }
            }

            INDArray malformed = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, 6L, 'c');
            RuntimeException failure = assertThrows(RuntimeException.class,
                    () -> sd.output(Map.of("x", malformed), "out"),
                    "a view reaching past its DataBuffer must fail closed, not dispatch");
            assertViewSpanRefusal(failure);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * A SameDiff variable never holds a view: {@code SDVariable.setArray} stores a copy
     * (ThreadSafeArrayHolder.setArray dups every view), so a malformed view handed to a variable is
     * refused at that boundary, before any plan sees it. The {@code [1, 4]} view at element offset 6
     * of an 8-float buffer would address elements 6..9 of 8; the copy's first native wrap of the
     * view is refused by the NDArray constructors' view-span contract, ahead of the Vulkan legacy
     * executor's own stride-span check.
     */
    @Test
    void variableRefusesAViewPastItsAllocation() {
        try (SameDiff sd = SameDiff.create()) {
            INDArray backing = Nd4j.create(DataType.FLOAT, 1, 8);
            for (int c = 0; c < 8; c++) {
                backing.putScalar(new long[]{0, c}, c);
            }
            SDVariable w = sd.var("w", Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, 0L, 'c'));
            INDArray malformed = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, 6L, 'c');
            RuntimeException failure = assertThrows(RuntimeException.class, () -> w.setArray(malformed),
                    "a variable must refuse a view reaching past its DataBuffer");
            assertViewSpanRefusal(failure);
        }
    }

    /**
     * The gradient function's variables are the one route that keeps a caller's view: it uses
     * SingleThreadArrayHolder, whose setArray stores {@code detach()}, and detach returns the same
     * array when it is not attached to a workspace. The malformed offset-6 view therefore reaches the
     * holder as a live view, and its first native use, when the gradient function runs the backward
     * ops that read {@code w}, must be refused by the view-span contract rather than read past the
     * buffer.
     */
    @Test
    void gradFunctionVariableKeepsTheViewAndItsFirstNativeUseRefusesIt() {
        try (SameDiff sd = SameDiff.create()) {
            INDArray backing = Nd4j.create(DataType.FLOAT, 1, 8);
            for (int c = 0; c < 8; c++) {
                backing.putScalar(new long[]{0, c}, c);
            }
            SDVariable w = sd.var("w", Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, 0L, 'c'));
            w.mul(w).sum().rename("loss");
            sd.setLossVariables("loss");
            sd.createGradFunction();
            SameDiff gradFn = sd.getFunction("grad");
            String wGrad = w.gradient().name();

            INDArray malformed = Nd4j.create(backing.data(), new long[]{1, 4}, new long[]{4, 1}, 6L, 'c');
            gradFn.getVariable("w").setArray(malformed);
            RuntimeException failure = assertThrows(RuntimeException.class,
                    () -> gradFn.output(Map.of(), wGrad),
                    "the gradient function must refuse a held view reaching past its DataBuffer");
            assertViewSpanRefusal(failure);
        }
    }
}
