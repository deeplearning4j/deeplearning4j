/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.autodiff.samediff.lastkv;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.io.Serializable;
import java.util.Collection;

/**
 * Smoothly anneals consumer layers from Full-KV ({@code alpha = 0}) to LastKV
 * ({@code alpha -> endAlpha / learned}) during progressive post-training distillation.
 *
 * <ul>
 *   <li>For {@code step < warmupSteps}: ramps override alpha from {@code startAlpha} to
 *       {@code endAlpha} using linear or cosine interpolation.</li>
 *   <li>Once {@code step >= warmupSteps} and {@code releaseAfterWarmup} is true: returns
 *       {@code null} so learned {@link ChunkBlendGate} parameters govern blending directly.</li>
 * </ul>
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class ProgressiveGateScheduler implements Serializable {
    private static final long serialVersionUID = 1L;

    public enum Schedule {
        LINEAR,
        COSINE
    }

    @Builder.Default
    private int warmupSteps = 500;

    @Builder.Default
    private double startAlpha = 0.0;

    @Builder.Default
    private double endAlpha = 1.0;

    @Builder.Default
    private boolean releaseAfterWarmup = true;

    @Builder.Default
    private Schedule schedule = Schedule.COSINE;

    public double progress(int step) {
        if (warmupSteps <= 0) {
            return 1.0;
        }
        double p = Math.max(0.0, Math.min(1.0, step / (double) warmupSteps));
        if (schedule == Schedule.COSINE) {
            return 0.5 * (1.0 - Math.cos(Math.PI * p));
        }
        return p;
    }

    /**
     * Current override alpha, or {@code null} once released after warmup.
     */
    public Double currentAlpha(int step) {
        if (step >= warmupSteps && releaseAfterWarmup) {
            return null;
        }
        double p = progress(step);
        return startAlpha + p * (endAlpha - startAlpha);
    }

    /**
     * Optionally update {@code temperature} on all {@link ChunkBlendGate}s and return the
     * current override alpha for {@code step}.
     */
    public Double applyToGates(Collection<ChunkBlendGate> gates, int step, Double temperature) {
        if (temperature != null && gates != null) {
            for (ChunkBlendGate gate : gates) {
                if (gate != null) {
                    gate.setTemperature(temperature);
                }
            }
        }
        return currentAlpha(step);
    }
}
