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

/**
 * Iterative denoising / rectified-flow noise scheduler for diffusion and flow-matching
 * image, audio, and video generation models.
 */
public interface NoiseScheduler {

    /**
     * Configure the discrete inference schedule and return the ordered timesteps
     * (from initial noise timestep down to the final denoising step).
     */
    float[] setTimesteps(int numInferenceSteps);

    /**
     * Initial standard deviation used to scale unit Gaussian noise latents.
     */
    default float initialNoiseSigma() {
        return 1.0f;
    }

    /**
     * Scale the latent sample before passing it into the denoiser model at step {@code stepIndex}.
     * Callers own the returned INDArray when it is distinct from {@code sample}.
     */
    default INDArray scaleModelInput(INDArray sample, int stepIndex) {
        return sample.dup();
    }

    /**
     * Advance the latent {@code sample} by one scheduler step using the denoiser's
     * {@code modelOutput} at {@code stepIndex}. Returns a newly allocated INDArray.
     */
    INDArray step(INDArray modelOutput, int stepIndex, INDArray sample);

    /**
     * Underlying configuration used to build this scheduler.
     */
    SchedulerConfig config();
}
