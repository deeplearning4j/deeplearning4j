/*
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.llm.generation;

import org.nd4j.linalg.api.ndarray.INDArray;

/**
 * The settled-window timing the native {@code autoregressive_decode} op reports, accumulated over
 * one or more op calls of the same decode.
 *
 * <p>A decode step is <em>settled</em> when every plan forward it ran kept the plan phase, compiled
 * nothing, and ran no segment as warmup, capture or failure: it executed only on cached artifacts.
 * The settled window is the run of steps after the last step that was not settled. Throughput is
 * measured over that window only, so compile and capture time never enters it. When the decode
 * never settled the window is empty and {@link #settledTokensPerSecond()} is 0: no other rate
 * stands in for it.</p>
 *
 * <p>Timing layout (FLOAT32, written by {@code decode::publishSettledWindow}):
 * [5] settled tok/s, [6] settled average ms per step (-1 when native repetition termination fired),
 * [10] first settled step (-1 none), [11] settled steps, [12] unsettled steps,
 * [13] unsettled total ms, [14] max unsettled step ms, [15] settled total ms.</p>
 */
final class NativeDecodeTiming {

    static final int SETTLED_TOK_PER_SEC = 5;
    static final int FIRST_SETTLED_STEP = 10;
    static final int SETTLED_STEPS = 11;
    static final int UNSETTLED_STEPS = 12;
    static final int UNSETTLED_TOTAL_MS = 13;
    static final int MAX_UNSETTLED_STEP_MS = 14;
    static final int SETTLED_TOTAL_MS = 15;
    static final int LENGTH = 16;

    private int stepsSeen;
    private int windowStartStep = -1;
    private int windowSteps;
    private double windowMs;
    private double windowTokens;
    private int unsettledSteps;
    private double unsettledMs;
    private double maxUnsettledStepMs;

    /** Timing of a single op call. */
    static NativeDecodeTiming of(INDArray timingInfo) {
        NativeDecodeTiming timing = new NativeDecodeTiming();
        timing.accept(timingInfo);
        return timing;
    }

    /**
     * Adds one op call's timing. A call that had an unsettled step restarts the window at its own
     * first settled step, because the window is the run after the decode's last unsettled step.
     */
    void accept(INDArray timingInfo) {
        if (timingInfo == null || timingInfo.length() < LENGTH) {
            throw new IllegalStateException("autoregressive_decode timing info has "
                    + (timingInfo == null ? "no" : String.valueOf(timingInfo.length())) + " entries; the "
                    + "settled-window layout needs " + LENGTH + " (stale native library?)");
        }
        int firstSettled = timingInfo.getInt(FIRST_SETTLED_STEP);
        int settled = timingInfo.getInt(SETTLED_STEPS);
        int unsettled = timingInfo.getInt(UNSETTLED_STEPS);
        // [6] (the average) is overwritten with -1 on native repetition termination; the window's
        // total time has its own entry.
        double settledMs = timingInfo.getDouble(SETTLED_TOTAL_MS);
        double settledTokens = timingInfo.getDouble(SETTLED_TOK_PER_SEC) * settledMs / 1000.0;

        if (unsettled > 0) {
            windowStartStep = settled > 0 ? stepsSeen + firstSettled : -1;
            windowSteps = settled;
            windowMs = settledMs;
            windowTokens = settledTokens;
        } else if (settled > 0) {
            if (windowStartStep < 0) windowStartStep = stepsSeen + firstSettled;
            windowSteps += settled;
            windowMs += settledMs;
            windowTokens += settledTokens;
        }
        unsettledSteps += unsettled;
        unsettledMs += timingInfo.getDouble(UNSETTLED_TOTAL_MS);
        maxUnsettledStepMs = Math.max(maxUnsettledStepMs, timingInfo.getDouble(MAX_UNSETTLED_STEP_MS));
        stepsSeen += settled + unsettled;
    }

    /** Throughput over the settled window; 0 when the decode never settled. */
    double settledTokensPerSecond() {
        return windowSteps > 0 && windowMs > 0 ? windowTokens * 1000.0 / windowMs : 0.0;
    }

    int settledWindowStartStep() {
        return windowSteps > 0 ? windowStartStep : -1;
    }

    int settledStepCount() {
        return windowSteps;
    }

    int unsettledStepCount() {
        return unsettledSteps;
    }

    long unsettledTotalMs() {
        return Math.round(unsettledMs);
    }

    long maxUnsettledStepMs() {
        return Math.round(maxUnsettledStepMs);
    }

    /** Copies the settled-window fields onto a result being built. */
    GenerationResult.GenerationResultBuilder applyTo(GenerationResult.GenerationResultBuilder builder) {
        return builder
                .lateSteadyStateTokensPerSecond(settledTokensPerSecond())
                .settledWindowStartStep(settledWindowStartStep())
                .settledStepCount(settledStepCount())
                .warmupStepCount(unsettledStepCount())
                .totalWarmupMs(unsettledTotalMs())
                .maxWarmupStepMs(maxUnsettledStepMs());
    }

    @Override
    public String toString() {
        return String.format("settled window: %d steps from step %d (%.2f tok/s); unsettled: %d steps, %d ms "
                        + "total, max %d ms", windowSteps, settledWindowStartStep(), settledTokensPerSecond(),
                unsettledSteps, unsettledTotalMs(), maxUnsettledStepMs());
    }
}
