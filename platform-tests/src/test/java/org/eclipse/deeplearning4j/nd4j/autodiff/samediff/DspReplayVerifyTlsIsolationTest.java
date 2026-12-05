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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * INC-79a345ba443c: the reference plan {@code performReplayVerify} clones for a monolithic CUDA-graph replay is
 * destroyed while the OUTER plan is still replaying on the same thread. Its destructor must leave the outer
 * plan's thread-local DSP state (streams, replay/graph flags, cuBLAS workspace, island range) exactly as it found it.
 *
 * <p>The evidence is the DSP_DIAG ring (no CUDA call, no sync): fix.patch PART I emits
 * {@code REPLAY_VERIFY_TLS phase=before|pre_dtor|after ...} at CG:4529, immediately before the nested plan's
 * destructor, and at CG:4531. The two state tests split the failure so each names its own cause:
 * {@code before == pre_dtor} (the nested clone + execution) and {@code pre_dtor == after} (the nested destructor).
 *
 * <p>Third test: the sticky-error surface. Needs the {@code teardown_fault} injection of fix.patch PART F; run with
 * {@code -Dnd4j.dsp.stagingFault=teardown_fault}.
 */
@Tag("dsp")
class DspReplayVerifyTlsIsolationTest {

    private static final Pattern MESSAGE = Pattern.compile("\"message\": \"((?:[^\"\\\\]|\\\\.)*)\"");
    private static final Pattern TLS_EVENT = Pattern.compile("REPLAY_VERIFY_TLS phase=(\\w+) (.*)");

    /** One REPLAY_VERIFY_TLS ring event: the phase and the whole thread-state tuple as printed. */
    private static final class TlsSample {
        final String phase;
        final String state;

        TlsSample(String phase, String state) {
            this.phase = phase;
            this.state = state;
        }

        @Override
        public String toString() {
            return phase + " " + state;
        }
    }

    @BeforeEach
    void enableDynamicShapePlan() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    void restoreEnvironment() {
        Nd4j.getEnvironment().setTritonVerifyKernels(false);
        Nd4j.getEnvironment().setTritonGraphCapture(true);
        Nd4j.getExecutioner().commit();
    }

    @Test
    @DisplayName("the reference plan's clone and execution leave the outer plan's thread state untouched")
    void referencePlanCloneAndExecutionLeaveThreadStateIntact() {
        List<TlsSample[]> triples = triples(recordVerifiedReplay());
        for (TlsSample[] triple : triples) {
            assertEquals(triple[0].state, triple[1].state,
                    "the nested reference plan's clone/execution changed the outer plan's thread state "
                            + "between CG:4529 (before) and its destructor (pre_dtor)");
        }
    }

    @Test
    @DisplayName("the reference plan's destructor leaves the outer plan's thread state untouched")
    void referencePlanTeardownLeavesThreadStateIntact() {
        List<TlsSample[]> triples = triples(recordVerifiedReplay());
        for (TlsSample[] triple : triples) {
            assertEquals(triple[1].state, triple[2].state,
                    "the nested reference plan's destructor changed the outer plan's thread state "
                            + "(pre_dtor -> after): platformFreePlanResources must not write thread-local DSP state");
        }
    }

    @Test
    @DisplayName("an injected teardown fault fails the execute closed with its text, then the plan recovers")
    void injectedTeardownFaultFailsExecuteClosedAndRecovers() {
        Assumptions.assumeTrue("teardown_fault".equals(System.getenv("ND4J_DSP_STAGING_FAULT")),
                "Run with -Dnd4j.dsp.stagingFault=teardown_fault on CUDA");
        Assumptions.assumeTrue(Nd4j.backends().isCudaAvailable(), "teardown fault injection is CUDA-only");

        SameDiff sameDiff = buildPlan(GraphExecutionMode.CUDA_GRAPHS);
        try {
            INDArray input = Nd4j.create(DataType.FLOAT, 2, 2);
            Throwable firstFailure = null;
            int failedSteps = 0;
            for (int step = 0; step < 10; step++) {
                input.assign(step + 1.0);
                try {
                    INDArray out = sameDiff.outputSingle(Collections.singletonMap("input", input), "out");
                    assertNotNull(out, "step " + step + " returned no output on a successful call");
                } catch (Throwable t) {
                    failedSteps++;
                    if (firstFailure == null) firstFailure = t;
                }
            }
            assertNotNull(firstFailure,
                    "the injected teardown fault did not fail any execute: either the injection hook is absent "
                            + "or platformEndExecution/executePlanContext do not convert the pending fault");
            assertTrue(messageChain(firstFailure).contains("injected"),
                    "the failure must carry the teardown fault text; got: " + messageChain(firstFailure));
            assertEquals(1, failedSteps,
                    "the injection is one-shot and the record is consumed at the JNI boundary; later calls must succeed");

            input.assign(42.0);
            INDArray recovered = sameDiff.outputSingle(Collections.singletonMap("input", input), "out");
            assertNotNull(recovered, "the plan did not recover after the injected teardown fault");
        } finally {
            sameDiff.close();
        }
    }

    // -- fixtures -----------------------------------------------------------------------------------

    private static SameDiff buildPlan(GraphExecutionMode mode) {
        SameDiff sameDiff = SameDiff.create();
        SDVariable input = sameDiff.placeHolder("input", DataType.FLOAT, 2, 2);
        input.mul("scaled", 2.0).add("out", 1.0);
        sameDiff.setGraphExecutionMode(mode);
        sameDiff.setDspAutoCompileEnabled(true);
        sameDiff.setDspNativeAutoCompileEnabled(true);
        return sameDiff;
    }

    /**
     * Runs the same CUDA_GRAPHS monolithic replay as DspReplayVerificationTest with verification on, and returns the
     * REPLAY_VERIFY_TLS events in ring order (oldest first).
     */
    private static List<TlsSample> recordVerifiedReplay() {
        String backendName = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        assumeTrue(backendName.contains("cuda") || backendName.contains("jcublas"),
                "isolated CUDA-graph verification requires the CUDA backend");

        SameDiff sameDiff = buildPlan(GraphExecutionMode.CUDA_GRAPHS);
        String report;
        try (DspDiagnostics.Scope ignored = DspDiagnostics.scope(DspDiagnostics.VERIFY)) {
            // CUDA_GRAPHS is recorder-only; disabling Triton capture guarantees replayMonolithicGraph owns the segment.
            Nd4j.getEnvironment().setTritonGraphCapture(false);
            Nd4j.getEnvironment().setTritonVerifyKernels(true);
            Nd4j.getEnvironment().setDspFreezeMergeSegments(false);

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

        List<TlsSample> samples = new ArrayList<>();
        Matcher message = MESSAGE.matcher(report);
        while (message.find()) {
            Matcher tls = TLS_EVENT.matcher(unescape(message.group(1)));
            if (tls.matches()) samples.add(new TlsSample(tls.group(1), tls.group(2)));
        }
        return samples;
    }

    /**
     * Groups the ring into (before, pre_dtor, after) triples. A before/after pair with no pre_dtor between them is a
     * verification that reported UNAVAILABLE (no reference plan was cloned) and carries no teardown evidence.
     */
    private static List<TlsSample[]> triples(List<TlsSample> samples) {
        List<TlsSample[]> triples = new ArrayList<>();
        TlsSample before = null;
        TlsSample preDtor = null;
        for (TlsSample sample : samples) {
            if ("before".equals(sample.phase)) {
                before = sample;
                preDtor = null;
            } else if ("pre_dtor".equals(sample.phase)) {
                preDtor = sample;
            } else if ("after".equals(sample.phase)) {
                if (before != null && preDtor != null) triples.add(new TlsSample[] {before, preDtor, sample});
                before = null;
                preDtor = null;
            }
        }
        assertFalse(triples.isEmpty(),
                "no REPLAY_VERIFY_TLS before/pre_dtor/after triple was recorded. Either fix.patch PART I (the "
                        + "instrumentation) is not applied, or performReplayVerify never cloned a reference plan "
                        + "(look for REPLAY_VERIFY UNAVAILABLE in the VERIFY ring). samples=" + samples);
        return triples;
    }

    private static String messageChain(Throwable failure) {
        StringBuilder text = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause()) {
            text.append(t.getClass().getSimpleName()).append(": ").append(t.getMessage()).append(" | ");
        }
        return text.toString();
    }

    private static String unescape(String json) {
        StringBuilder text = new StringBuilder(json.length());
        for (int i = 0; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c == '\\' && i + 1 < json.length()) {
                char next = json.charAt(++i);
                text.append(next == 'n' ? '\n' : next);
            } else {
                text.append(c);
            }
        }
        return text.toString();
    }
}
