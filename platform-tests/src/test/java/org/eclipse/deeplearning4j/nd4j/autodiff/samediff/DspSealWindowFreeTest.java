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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Collections;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * D4: a to-be-pinned address released between endCapture and the seal fails the seal closed (no recapture, no slot-by-slot fallback), the
 * failure is counted by the always-on fault counter, and the segment stays FAILED for the next dispatch (R2).
 *
 * <p>Run the first test with {@code -Dnd4j.dsp.stagingFault=seal_window_free} on CUDA, the second without a fault.
 */
@Tag("dsp")
class DspSealWindowFreeTest {

    private static final Pattern MESSAGE = Pattern.compile("\"message\": \"((?:[^\"\\\\]|\\\\.)*)\"");
    /** Numbering of memory::DspFaultKind (libnd4j/include/memory/DspFaultCounters.h); NativeOps.getDspFaultCount takes it. */
    private static final int DSP_FAULT_SEAL_WINDOW = 1;

    @BeforeEach
    void enableDynamicShapePlan() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    void restoreEnvironment() {
        Nd4j.getEnvironment().setTritonGraphCapture(true);
        Nd4j.getExecutioner().commit();
    }

    @Test
    @DisplayName("sealFailsClosed: a watched address released before the seal fails the capture, never returns an output")
    void sealFailsClosedWhenWatchedAddressReleased() {
        Assumptions.assumeTrue("seal_window_free".equals(System.getenv("ND4J_DSP_STAGING_FAULT")),
                "Run with -Dnd4j.dsp.stagingFault=seal_window_free on CUDA");
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "seal window is CUDA-only");

        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        long faultsBefore = ops.getDspFaultCount(DSP_FAULT_SEAL_WINDOW);

        // Monolithic flavor: the fault fires in the first segment of the process to seal.
        Nd4j.getEnvironment().setTritonGraphCapture(false);
        SameDiff sameDiff = plan();
        try {
            INDArray input = Nd4j.create(DataType.FLOAT, 2, 2);
            Throwable firstFailure = null;
            for (int step = 0; step < 10 && firstFailure == null; step++) {
                input.assign(step + 1.0);
                try {
                    INDArray out = sameDiff.outputSingle(Collections.singletonMap("input", input), "out");
                    assertNotNull(out, "step " + step + " returned no output on a successful call");
                } catch (Throwable t) {
                    firstFailure = t;   // the exception IS the proof that no output was returned for this step
                }
            }
            assertNotNull(firstFailure, "the seal pinned and sealed a segment although a watched address was released "
                    + "after endCapture: the window hook, the check or the injection is missing");
            String chain = messageChain(firstFailure);
            assertTrue(chain.contains("seal window") && chain.contains("released between endCapture and the seal"),
                    "the failure must be the seal-window violation, not an unrelated error: " + chain);

            // R1: the always-on counter saw it, with diagnostics off.
            assertEquals(faultsBefore + 1, ops.getDspFaultCount(DSP_FAULT_SEAL_WINDOW),
                    "the seal-window violation must be counted exactly once");
            assertEquals("seal_baked_address_released", ops.getDspLastFaultReason(DSP_FAULT_SEAL_WINDOW));

            // R2: the segment stays FAILED. The next step on the SAME plan must fail again (no recapture, no slot-by-slot).
            Throwable next = null;
            try {
                input.assign(99.0);
                sameDiff.outputSingle(Collections.singletonMap("input", input), "out");
            } catch (Throwable t) {
                next = t;
            }
            assertNotNull(next, "a FAILED segment must not run again: the next step returned an output");
            assertTrue(messageChain(next).contains("is FAILED"),
                    "the next dispatch of a FAILED segment must be rejected as FAILED: " + messageChain(next));
        } finally {
            sameDiff.close();
        }

        // The injection is one-shot per process: a fresh plan must capture, seal and replay cleanly, which also shows the
        // failed seal left no pin or window behind that poisons later captures.
        SameDiff fresh = plan();
        try {
            INDArray input = Nd4j.create(DataType.FLOAT, 2, 2);
            for (int step = 0; step < 8; step++) {
                input.assign(step + 1.0);
                INDArray out = fresh.outputSingle(Collections.singletonMap("input", input), "out");
                assertNotNull(out, "fresh plan step " + step);
                assertEquals(2.0 * (step + 1.0) + 1.0, out.getDouble(0), 1e-5, "fresh plan output after the failed seal");
            }
        } finally {
            fresh.close();
        }
    }

    @Test
    @DisplayName("positive control: the watch set equals the pin set and no violation is raised on a normal capture")
    void sealWindowWatchesExactlyThePinSet() {
        Assumptions.assumeTrue(System.getenv("ND4J_DSP_STAGING_FAULT") == null
                        || System.getenv("ND4J_DSP_STAGING_FAULT").isEmpty()
                        || System.getenv("ND4J_DSP_STAGING_FAULT").startsWith("$"),
                "positive control runs without a staging fault");
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "seal window is CUDA-only");

        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        long faultsBefore = ops.getDspFaultCount(DSP_FAULT_SEAL_WINDOW);

        Nd4j.getEnvironment().setTritonGraphCapture(false);
        SameDiff sameDiff = plan();
        String report;
        try (DspDiagnostics.Scope ignored = DspDiagnostics.scope(DspDiagnostics.MEMORY)) {
            DspDiagnostics.clear();
            INDArray input = Nd4j.create(DataType.FLOAT, 2, 2);
            for (int step = 0; step < 8; step++) {
                input.assign(step + 1.0);
                sameDiff.outputSingle(Collections.singletonMap("input", input), "out");
            }
            report = DspDiagnostics.getJsonReport();
        } finally {
            sameDiff.close();
        }
        assertNotNull(report, "the diagnostic report is missing");
        int watched = 0;
        int pins = 0;
        Matcher m = MESSAGE.matcher(report);
        Pattern open = Pattern.compile("SEAL_WINDOW_OPEN: seg\\[\\d+-\\d+\\] candidates=(\\d+)");
        while (m.find()) {
            String text = m.group(1);
            Matcher opened = open.matcher(text);
            if (opened.find()) watched += Integer.parseInt(opened.group(1));
            if (text.contains("SEAL_PIN: ")) pins++;
            assertFalse(text.contains("SEAL_WINDOW_VIOLATION"), "a normal capture raised a seal-window violation: " + text);
        }
        assertTrue(watched > 0, "no SEAL_WINDOW_OPEN event: the window never opened");
        // Pin dedup is per segment and per address; the window dedups per address. They coincide for a single segment plan.
        assertEquals(watched, pins, "the watch set must be the pin set: candidates=" + watched + " SEAL_PIN events=" + pins);
        assertEquals(faultsBefore, ops.getDspFaultCount(DSP_FAULT_SEAL_WINDOW),
                "a normal capture must not move the seal-window fault counter");
    }

    private static SameDiff plan() {
        SameDiff sameDiff = SameDiff.create();
        SDVariable input = sameDiff.placeHolder("input", DataType.FLOAT, 2, 2);
        input.mul("scaled", 2.0).add("out", 1.0);
        sameDiff.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);
        sameDiff.setDspAutoCompileEnabled(true);
        sameDiff.setDspNativeAutoCompileEnabled(true);
        return sameDiff;
    }

    private static String messageChain(Throwable failure) {
        StringBuilder text = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause()) {
            text.append(t.getClass().getSimpleName()).append(": ").append(t.getMessage()).append(" | ");
        }
        return text.toString();
    }
}
