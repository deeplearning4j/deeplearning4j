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
 * Euler discrete (k-diffusion) noise scheduler used by Stable Diffusion 1.5/2.1/SDXL
 * and compatible latent diffusion models.
 */
public final class EulerDiscreteScheduler implements NoiseScheduler {

    private final SchedulerConfig config;
    private final int numTrainTimesteps;
    private final double[] trainSigmas;
    private final String predictionType;
    private final String timestepSpacing;
    private final int stepsOffset;
    private final boolean useKarrasSigmas;

    private float[] timesteps = new float[0];
    private double[] sigmas = new double[0];

    public EulerDiscreteScheduler(SchedulerConfig config) {
        this.config = config != null ? config : SchedulerConfig.builder()
                .schedulerClass("EulerDiscreteScheduler")
                .numTrainTimesteps(1000)
                .betaStart(0.00085)
                .betaEnd(0.012)
                .betaSchedule("scaled_linear")
                .predictionType("epsilon")
                .timestepSpacing("leading")
                .stepsOffset(1)
                .useKarrasSigmas(false)
                .build();
        this.numTrainTimesteps = this.config.getNumTrainTimesteps() != null
                ? this.config.getNumTrainTimesteps() : 1000;
        double betaStart = this.config.getBetaStart() != null ? this.config.getBetaStart() : 0.00085;
        double betaEnd = this.config.getBetaEnd() != null ? this.config.getBetaEnd() : 0.012;
        String betaSchedule = this.config.getBetaSchedule() != null ? this.config.getBetaSchedule() : "scaled_linear";
        this.predictionType = this.config.getPredictionType() != null ? this.config.getPredictionType() : "epsilon";
        this.timestepSpacing = this.config.getTimestepSpacing() != null ? this.config.getTimestepSpacing() : "leading";
        this.stepsOffset = this.config.getStepsOffset() != null ? this.config.getStepsOffset() : 0;
        this.useKarrasSigmas = Boolean.TRUE.equals(this.config.getUseKarrasSigmas());

        double[] betas = DdimScheduler.computeBetas(numTrainTimesteps, betaStart, betaEnd, betaSchedule);
        this.trainSigmas = new double[numTrainTimesteps];
        double alphaCumprod = 1.0;
        for (int i = 0; i < numTrainTimesteps; i++) {
            alphaCumprod *= (1.0 - betas[i]);
            this.trainSigmas[i] = Math.sqrt((1.0 - alphaCumprod) / alphaCumprod);
        }
    }

    @Override
    public float[] setTimesteps(int numInferenceSteps) {
        if (numInferenceSteps <= 0 || numInferenceSteps > numTrainTimesteps) {
            throw new IllegalArgumentException(
                    "numInferenceSteps must be in [1, " + numTrainTimesteps + "], got " + numInferenceSteps);
        }
        int[] discrete = DdimScheduler.computeDiscreteTimesteps(
                numTrainTimesteps, numInferenceSteps, timestepSpacing, stepsOffset);
        this.timesteps = new float[numInferenceSteps];
        this.sigmas = new double[numInferenceSteps + 1];

        if (useKarrasSigmas && numInferenceSteps > 1) {
            double sigmaMin = trainSigmas[0];
            double sigmaMax = trainSigmas[numTrainTimesteps - 1];
            double rho = 7.0;
            double invRho = 1.0 / rho;
            double minInv = Math.pow(sigmaMin, invRho);
            double maxInv = Math.pow(sigmaMax, invRho);
            for (int i = 0; i < numInferenceSteps; i++) {
                double ramp = (double) i / (numInferenceSteps - 1);
                double sigma = Math.pow(maxInv + ramp * (minInv - maxInv), rho);
                this.sigmas[i] = sigma;
                this.timesteps[i] = sigmaToTimestep(sigma);
            }
        } else {
            for (int i = 0; i < numInferenceSteps; i++) {
                this.timesteps[i] = (float) discrete[i];
                this.sigmas[i] = trainSigmas[discrete[i]];
            }
        }
        this.sigmas[numInferenceSteps] = 0.0;
        return timesteps.clone();
    }

    @Override
    public float initialNoiseSigma() {
        if (sigmas.length == 0) {
            return (float) trainSigmas[numTrainTimesteps - 1];
        }
        double maxSigma = sigmas[0];
        if ("linspace".equalsIgnoreCase(timestepSpacing) || "trailing".equalsIgnoreCase(timestepSpacing)) {
            return (float) maxSigma;
        }
        return (float) Math.sqrt(maxSigma * maxSigma + 1.0);
    }

    @Override
    public INDArray scaleModelInput(INDArray sample, int stepIndex) {
        Objects.requireNonNull(sample, "sample");
        if (stepIndex < 0 || stepIndex >= timesteps.length) {
            throw new IllegalArgumentException("stepIndex out of range: " + stepIndex);
        }
        double sigma = sigmas[stepIndex];
        double scale = Math.sqrt(sigma * sigma + 1.0);
        return sample.div(scale);
    }

    @Override
    public INDArray step(INDArray modelOutput, int stepIndex, INDArray sample) {
        Objects.requireNonNull(modelOutput, "modelOutput");
        Objects.requireNonNull(sample, "sample");
        if (stepIndex < 0 || stepIndex >= timesteps.length) {
            throw new IllegalArgumentException("stepIndex out of range: " + stepIndex);
        }
        double sigma = sigmas[stepIndex];
        double sigmaNext = sigmas[stepIndex + 1];

        INDArray predOriginalSample;
        switch (predictionType) {
            case "epsilon":
                predOriginalSample = sample.sub(modelOutput.mul(sigma));
                break;
            case "sample":
                predOriginalSample = modelOutput.dup();
                break;
            case "v_prediction":
                double denom = sigma * sigma + 1.0;
                INDArray term1 = modelOutput.mul(-sigma / Math.sqrt(denom));
                INDArray term2 = sample.div(denom);
                predOriginalSample = term1.add(term2);
                term1.close();
                term2.close();
                break;
            default:
                throw new IllegalArgumentException("Unsupported predictionType: " + predictionType);
        }

        try {
            INDArray derivative = sample.sub(predOriginalSample).div(sigma);
            try {
                double dt = sigmaNext - sigma;
                return sample.add(derivative.mul(dt));
            } finally {
                derivative.close();
            }
        } finally {
            predOriginalSample.close();
        }
    }

    @Override
    public SchedulerConfig config() {
        return config;
    }

    private float sigmaToTimestep(double sigma) {
        int bestIdx = 0;
        double bestDiff = Double.POSITIVE_INFINITY;
        for (int i = 0; i < trainSigmas.length; i++) {
            double diff = Math.abs(trainSigmas[i] - sigma);
            if (diff < bestDiff) {
                bestDiff = diff;
                bestIdx = i;
            }
        }
        return (float) bestIdx;
    }
}
