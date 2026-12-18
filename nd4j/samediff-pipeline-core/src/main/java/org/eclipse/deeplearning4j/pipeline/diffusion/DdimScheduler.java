/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */

package org.eclipse.deeplearning4j.pipeline.diffusion;

import org.eclipse.deeplearning4j.pipeline.SchedulerConfig;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Objects;

/**
 * Denoising Diffusion Implicit Models (DDIM) deterministic scheduler.
 * Supports {@code epsilon}, {@code v_prediction}, and {@code sample} prediction types,
 * {@code linear}, {@code scaled_linear}, and {@code squaredcos_cap_v2} beta schedules,
 * and {@code leading}, {@code trailing}, and {@code linspace} timestep spacing.
 */
public final class DdimScheduler implements NoiseScheduler {

    private final SchedulerConfig config;
    private final int numTrainTimesteps;
    private final double[] alphasCumprod;
    private final double finalAlphaCumprod;
    private final String predictionType;
    private final boolean clipSample;
    private final double clipSampleRange;
    private final String timestepSpacing;
    private final int stepsOffset;

    private int[] timesteps = new int[0];

    public DdimScheduler(SchedulerConfig config) {
        this.config = config != null ? config : SchedulerConfig.builder()
                .schedulerClass("DDIMScheduler")
                .numTrainTimesteps(1000)
                .betaStart(0.00085)
                .betaEnd(0.012)
                .betaSchedule("scaled_linear")
                .predictionType("epsilon")
                .timestepSpacing("leading")
                .stepsOffset(1)
                .clipSample(false)
                .setSampleToAlphasSigmasProd(false)
                .build();
        this.numTrainTimesteps = this.config.getNumTrainTimesteps() != null
                ? this.config.getNumTrainTimesteps() : 1000;
        double betaStart = this.config.getBetaStart() != null ? this.config.getBetaStart() : 0.00085;
        double betaEnd = this.config.getBetaEnd() != null ? this.config.getBetaEnd() : 0.012;
        String betaSchedule = this.config.getBetaSchedule() != null ? this.config.getBetaSchedule() : "scaled_linear";
        this.predictionType = this.config.getPredictionType() != null ? this.config.getPredictionType() : "epsilon";
        this.clipSample = Boolean.TRUE.equals(this.config.getClipSample());
        this.clipSampleRange = this.config.getClipSampleRange() != null ? this.config.getClipSampleRange() : 1.0;
        this.timestepSpacing = this.config.getTimestepSpacing() != null ? this.config.getTimestepSpacing() : "leading";
        this.stepsOffset = this.config.getStepsOffset() != null ? this.config.getStepsOffset() : 0;

        double[] betas = computeBetas(numTrainTimesteps, betaStart, betaEnd, betaSchedule);
        this.alphasCumprod = new double[numTrainTimesteps];
        double prod = 1.0;
        for (int i = 0; i < numTrainTimesteps; i++) {
            prod *= (1.0 - betas[i]);
            this.alphasCumprod[i] = prod;
        }
        boolean setAlphaToOne = this.config.getSetSampleToAlphasSigmasProd() == null
                || this.config.getSetSampleToAlphasSigmasProd();
        this.finalAlphaCumprod = setAlphaToOne ? 1.0 : this.alphasCumprod[0];
    }

    @Override
    public float[] setTimesteps(int numInferenceSteps) {
        if (numInferenceSteps <= 0 || numInferenceSteps > numTrainTimesteps) {
            throw new IllegalArgumentException(
                    "numInferenceSteps must be in [1, " + numTrainTimesteps + "], got " + numInferenceSteps);
        }
        this.timesteps = computeDiscreteTimesteps(numTrainTimesteps, numInferenceSteps, timestepSpacing, stepsOffset);
        float[] result = new float[timesteps.length];
        for (int i = 0; i < timesteps.length; i++) {
            result[i] = (float) timesteps[i];
        }
        return result;
    }

    @Override
    public INDArray step(INDArray modelOutput, int stepIndex, INDArray sample) {
        Objects.requireNonNull(modelOutput, "modelOutput");
        Objects.requireNonNull(sample, "sample");
        if (stepIndex < 0 || stepIndex >= timesteps.length) {
            throw new IllegalArgumentException(
                    "stepIndex " + stepIndex + " out of range [0, " + timesteps.length + ")");
        }
        int t = timesteps[stepIndex];
        int prevT = stepIndex + 1 < timesteps.length ? timesteps[stepIndex + 1] : -1;

        double alphaProdT = alphasCumprod[t];
        double alphaProdTPrev = prevT >= 0 ? alphasCumprod[prevT] : finalAlphaCumprod;
        double betaProdT = 1.0 - alphaProdT;

        double sqrtAlphaT = Math.sqrt(alphaProdT);
        double sqrtBetaT = Math.sqrt(betaProdT);

        INDArray predOriginalSample;
        INDArray predEpsilon;
        switch (predictionType) {
            case "epsilon":
                predOriginalSample = sample.sub(modelOutput.mul(sqrtBetaT)).div(sqrtAlphaT);
                predEpsilon = modelOutput.dup();
                break;
            case "sample":
                predOriginalSample = modelOutput.dup();
                predEpsilon = sample.sub(predOriginalSample.mul(sqrtAlphaT)).div(sqrtBetaT);
                break;
            case "v_prediction":
                predOriginalSample = sample.mul(sqrtAlphaT).sub(modelOutput.mul(sqrtBetaT));
                predEpsilon = modelOutput.mul(sqrtAlphaT).add(sample.mul(sqrtBetaT));
                break;
            default:
                throw new IllegalArgumentException("Unsupported predictionType: " + predictionType);
        }

        try {
            if (clipSample) {
                INDArray clipped = Transforms.min(Transforms.max(predOriginalSample, -clipSampleRange, true),
                        clipSampleRange, true);
                predOriginalSample.close();
                predOriginalSample = clipped;
            }
            double sqrtAlphaPrev = Math.sqrt(alphaProdTPrev);
            double sqrtBetaPrev = Math.sqrt(Math.max(0.0, 1.0 - alphaProdTPrev));
            INDArray term1 = predOriginalSample.mul(sqrtAlphaPrev);
            INDArray term2 = predEpsilon.mul(sqrtBetaPrev);
            try {
                return term1.add(term2);
            } finally {
                term1.close();
                term2.close();
            }
        } finally {
            predOriginalSample.close();
            predEpsilon.close();
        }
    }

    @Override
    public SchedulerConfig config() {
        return config;
    }

    static double[] computeBetas(int numTrainTimesteps, double betaStart, double betaEnd, String schedule) {
        double[] betas = new double[numTrainTimesteps];
        if (numTrainTimesteps == 1) {
            betas[0] = betaStart;
            return betas;
        }
        switch (schedule) {
            case "linear":
                for (int i = 0; i < numTrainTimesteps; i++) {
                    double frac = (double) i / (numTrainTimesteps - 1);
                    betas[i] = betaStart + frac * (betaEnd - betaStart);
                }
                break;
            case "scaled_linear":
                double sStart = Math.sqrt(betaStart);
                double sEnd = Math.sqrt(betaEnd);
                for (int i = 0; i < numTrainTimesteps; i++) {
                    double frac = (double) i / (numTrainTimesteps - 1);
                    double val = sStart + frac * (sEnd - sStart);
                    betas[i] = val * val;
                }
                break;
            case "squaredcos_cap_v2":
                for (int i = 0; i < numTrainTimesteps; i++) {
                    double t1 = (double) i / numTrainTimesteps;
                    double t2 = (double) (i + 1) / numTrainTimesteps;
                    double alphaBar1 = Math.pow(Math.cos((t1 + 0.008) / 1.008 * Math.PI / 2.0), 2.0);
                    double alphaBar2 = Math.pow(Math.cos((t2 + 0.008) / 1.008 * Math.PI / 2.0), 2.0);
                    betas[i] = Math.min(1.0 - alphaBar2 / alphaBar1, 0.999);
                }
                break;
            default:
                throw new IllegalArgumentException("Unsupported betaSchedule: " + schedule);
        }
        return betas;
    }

    static int[] computeDiscreteTimesteps(int numTrainTimesteps,
                                          int numInferenceSteps,
                                          String spacing,
                                          int stepsOffset) {
        int[] steps = new int[numInferenceSteps];
        if ("trailing".equalsIgnoreCase(spacing)) {
            double ratio = (double) numTrainTimesteps / numInferenceSteps;
            for (int i = 0; i < numInferenceSteps; i++) {
                int step = (int) Math.round(numTrainTimesteps - i * ratio) - 1;
                steps[i] = Math.max(0, Math.min(numTrainTimesteps - 1, step));
            }
        } else if ("linspace".equalsIgnoreCase(spacing)) {
            for (int i = 0; i < numInferenceSteps; i++) {
                double val = numInferenceSteps == 1
                        ? (numTrainTimesteps - 1)
                        : (numTrainTimesteps - 1) * (1.0 - (double) i / (numInferenceSteps - 1));
                steps[i] = Math.max(0, Math.min(numTrainTimesteps - 1, (int) Math.round(val)));
            }
        } else {
            // "leading" (default Diffusers DDIM/Euler spacing)
            int ratio = numTrainTimesteps / numInferenceSteps;
            for (int i = 0; i < numInferenceSteps; i++) {
                int step = (numInferenceSteps - 1 - i) * ratio + stepsOffset;
                steps[i] = Math.max(0, Math.min(numTrainTimesteps - 1, step));
            }
        }
        return steps;
    }
}
