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

import java.util.Locale;

/**
 * Factory for instantiating {@link NoiseScheduler} instances from a HuggingFace
 * Diffusers {@link SchedulerConfig} or explicit scheduler type name.
 */
public final class NoiseSchedulerFactory {

    private NoiseSchedulerFactory() {
    }

    public static NoiseScheduler create(SchedulerConfig config) {
        if (config == null) {
            return new DdimScheduler(null);
        }
        return create(config.getSchedulerClass(), config);
    }

    public static NoiseScheduler create(String schedulerType, SchedulerConfig config) {
        String normalized = schedulerType == null ? "" : schedulerType.trim().toLowerCase(Locale.ROOT);
        if (normalized.contains("flow") || normalized.contains("rectified")) {
            return new FlowMatchEulerScheduler(config);
        }
        if (normalized.contains("euler")) {
            return new EulerDiscreteScheduler(config);
        }
        if (normalized.isEmpty() || normalized.contains("ddim") || normalized.contains("ddpm")
                || normalized.contains("pndm") || normalized.contains("lms")) {
            return new DdimScheduler(config);
        }
        throw new IllegalArgumentException("Unsupported noise scheduler type: " + schedulerType);
    }
}
