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

import java.util.Objects;

/**
 * Flow-Matching / Rectified-Flow Euler discrete scheduler used by modern DiT
 * image and video generators (Flux, SD3/SD3.5, Wan, LTX-Video, CogVideoX-style flow models).
 *
 * <p>Evolves latents from noise ({@code sigma = 1}) toward clean data ({@code sigma = 0})
 * via {@code x_{next} = x + (sigma_{next} - sigma) * v_theta(x, t)} with optional
 * time-schedule shift {@code sigma' = (shift * sigma) / (1 + (shift - 1) * sigma)}.</p>
 */
public final class FlowMatchEulerScheduler implements NoiseScheduler {

    private final SchedulerConfig config;
    private final int numTrainTimesteps;
    private final double shift;

    private float[] timesteps = new float[0];
    private double[] sigmas = new double[0];

    public FlowMatchEulerScheduler(SchedulerConfig config) {
        this(config, extractShift(config));
    }

    public FlowMatchEulerScheduler(SchedulerConfig config, double shift) {
        this.config = config != null ? config : SchedulerConfig.builder()
                .schedulerClass("FlowMatchEulerDiscreteScheduler")
                .numTrainTimesteps(1000)
                .build();
        this.numTrainTimesteps = this.config.getNumTrainTimesteps() != null
                ? this.config.getNumTrainTimesteps() : 1000;
        if (!Double.isFinite(shift) || shift <= 0.0d) {
            throw new IllegalArgumentException("shift must be finite and positive");
        }
        this.shift = shift;
    }

    @Override
    public float[] setTimesteps(int numInferenceSteps) {
        if (numInferenceSteps <= 0) {
            throw new IllegalArgumentException("numInferenceSteps must be positive");
        }
        this.timesteps = new float[numInferenceSteps];
        this.sigmas = new double[numInferenceSteps + 1];

        for (int i = 0; i < numInferenceSteps; i++) {
            double rawSigma = numInferenceSteps == 1
                    ? 1.0
                    : 1.0 - ((double) i / numInferenceSteps);
            double shifted = (shift * rawSigma) / (1.0 + (shift - 1.0) * rawSigma);
            this.sigmas[i] = shifted;
            this.timesteps[i] = (float) (shifted * numTrainTimesteps);
        }
        this.sigmas[numInferenceSteps] = 0.0;
        return timesteps.clone();
    }

    @Override
    public float initialNoiseSigma() {
        return 1.0f;
    }

    @Override
    public INDArray step(INDArray modelOutput, int stepIndex, INDArray sample) {
        Objects.requireNonNull(modelOutput, "modelOutput");
        Objects.requireNonNull(sample, "sample");
        if (stepIndex < 0 || stepIndex >= timesteps.length) {
            throw new IllegalArgumentException("stepIndex out of range: " + stepIndex);
        }
        double dt = sigmas[stepIndex + 1] - sigmas[stepIndex];
        INDArray delta = modelOutput.mul(dt);
        try {
            return sample.add(delta);
        } finally {
            delta.close();
        }
    }

    @Override
    public SchedulerConfig config() {
        return config;
    }

    public double getShift() {
        return shift;
    }

    private static double extractShift(SchedulerConfig config) {
        if (config != null && config.getRawConfig() != null && config.getRawConfig().has("shift")) {
            return config.getRawConfig().get("shift").getAsDouble();
        }
        return 1.0;
    }
}
