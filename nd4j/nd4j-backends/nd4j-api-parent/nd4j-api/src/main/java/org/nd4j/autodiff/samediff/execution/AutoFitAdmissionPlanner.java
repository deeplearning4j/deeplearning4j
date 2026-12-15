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

package org.nd4j.autodiff.samediff.execution;

import lombok.Getter;

import java.util.Objects;

/**
 * Fail-closed pre-allocation auto-fit admission planner.
 *
 * <p>Prices the complete memory path (model weights, per-stream KV cache,
 * recurrent state, execution scratch, prompt cache budget, and runtime safety
 * reserve) against probed free/working-set device memory <em>before</em>
 * allocating any device buffers or model contexts.
 *
 * <p>Invariants:
 * <ul>
 *   <li>Explicit caller overrides ({@code fixedContext}, {@code fixedStreams},
 *       {@code fixedPromptCacheBytes}) are preserved verbatim, never silently
 *       shrunk.</li>
 *   <li>Unpriced components (negative/unknown byte costs) or unknown device
 *       capacity fail closed by name rather than substituting total memory or
 *       guessing an offload.</li>
 *   <li>Never changes checkpoint quantization or KV precision to fit.</li>
 * </ul>
 */
public final class AutoFitAdmissionPlanner {

    private AutoFitAdmissionPlanner() {
    }

    @Getter
    public static final class CostProfile {
        private final String modelName;
        private final long weightBytes;
        private final long kvBytesPerTokenPerStream;
        private final long recurrentStateBytesPerStream;
        private final long executionScratchBytes;
        private final long runtimeReserveBytes;
        private final String unpricedComponent;

        public CostProfile(String modelName,
                           long weightBytes,
                           long kvBytesPerTokenPerStream,
                           long recurrentStateBytesPerStream,
                           long executionScratchBytes,
                           long runtimeReserveBytes,
                           String unpricedComponent) {
            this.modelName = Objects.requireNonNull(modelName, "modelName");
            this.weightBytes = weightBytes;
            this.kvBytesPerTokenPerStream = kvBytesPerTokenPerStream;
            this.recurrentStateBytesPerStream = recurrentStateBytesPerStream;
            this.executionScratchBytes = executionScratchBytes;
            this.runtimeReserveBytes = runtimeReserveBytes;
            this.unpricedComponent = unpricedComponent;
        }
    }

    @Getter
    public static final class FitRequest {
        private final long availableDeviceBytes;
        private final Integer fixedContextTokens;
        private final Integer fixedParallelStreams;
        private final Long fixedPromptCacheBytes;
        private final int[] candidateContexts;
        private final int[] candidateStreams;
        private final long defaultPromptCacheBytes;

        public FitRequest(long availableDeviceBytes,
                          Integer fixedContextTokens,
                          Integer fixedParallelStreams,
                          Long fixedPromptCacheBytes,
                          int[] candidateContexts,
                          int[] candidateStreams,
                          long defaultPromptCacheBytes) {
            this.availableDeviceBytes = availableDeviceBytes;
            this.fixedContextTokens = fixedContextTokens;
            this.fixedParallelStreams = fixedParallelStreams;
            this.fixedPromptCacheBytes = fixedPromptCacheBytes;
            this.candidateContexts = candidateContexts != null ? candidateContexts.clone()
                    : new int[]{32768, 16384, 8192, 4096, 2048};
            this.candidateStreams = candidateStreams != null ? candidateStreams.clone()
                    : new int[]{4, 2, 1};
            this.defaultPromptCacheBytes = defaultPromptCacheBytes;
        }
    }

    @Getter
    public static final class AdmissionReceipt {
        private final boolean admitted;
        private final String refusalReason;
        private final int contextTokens;
        private final int parallelStreams;
        private final long promptCacheBytes;
        private final long totalRequiredBytes;
        private final long availableDeviceBytes;
        private final long headroomBytes;

        private AdmissionReceipt(boolean admitted,
                                 String refusalReason,
                                 int contextTokens,
                                 int parallelStreams,
                                 long promptCacheBytes,
                                 long totalRequiredBytes,
                                 long availableDeviceBytes) {
            this.admitted = admitted;
            this.refusalReason = refusalReason;
            this.contextTokens = contextTokens;
            this.parallelStreams = parallelStreams;
            this.promptCacheBytes = promptCacheBytes;
            this.totalRequiredBytes = totalRequiredBytes;
            this.availableDeviceBytes = availableDeviceBytes;
            this.headroomBytes = availableDeviceBytes - totalRequiredBytes;
        }

        static AdmissionReceipt admitted(int contextTokens,
                                         int parallelStreams,
                                         long promptCacheBytes,
                                         long totalRequiredBytes,
                                         long availableDeviceBytes) {
            return new AdmissionReceipt(true, null, contextTokens, parallelStreams,
                    promptCacheBytes, totalRequiredBytes, availableDeviceBytes);
        }

        static AdmissionReceipt refused(String reason, long requiredBytes, long availableBytes) {
            return new AdmissionReceipt(false, reason, 0, 0, 0L, requiredBytes, availableBytes);
        }
    }

    /**
     * Evaluate {@code profile} against {@code request} and return a single
     * startup {@link AdmissionReceipt}. Never allocates device memory.
     */
    public static AdmissionReceipt plan(CostProfile profile, FitRequest request) {
        Objects.requireNonNull(profile, "profile");
        Objects.requireNonNull(request, "request");

        if (profile.getUnpricedComponent() != null && !profile.getUnpricedComponent().isEmpty()) {
            return AdmissionReceipt.refused(
                    "unpriced_component:" + profile.getUnpricedComponent(), 0L, request.getAvailableDeviceBytes());
        }
        if (request.getAvailableDeviceBytes() <= 0L) {
            return AdmissionReceipt.refused("unknown_device_capacity", 0L, request.getAvailableDeviceBytes());
        }
        if (profile.getWeightBytes() < 0L || profile.getKvBytesPerTokenPerStream() < 0L
                || profile.getRecurrentStateBytesPerStream() < 0L
                || profile.getExecutionScratchBytes() < 0L
                || profile.getRuntimeReserveBytes() < 0L) {
            return AdmissionReceipt.refused("negative_cost_component", 0L, request.getAvailableDeviceBytes());
        }

        int[] contexts = request.getFixedContextTokens() != null
                ? new int[]{request.getFixedContextTokens()}
                : request.getCandidateContexts();
        int[] streams = request.getFixedParallelStreams() != null
                ? new int[]{request.getFixedParallelStreams()}
                : request.getCandidateStreams();

        long smallestRequired = Long.MAX_VALUE;
        for (int ctx : contexts) {
            if (ctx < 0) {
                return AdmissionReceipt.refused("invalid_context:" + ctx, 0L, request.getAvailableDeviceBytes());
            }
            for (int par : streams) {
                if (par <= 0) {
                    return AdmissionReceipt.refused("invalid_streams:" + par, 0L, request.getAvailableDeviceBytes());
                }
                long baseCost = safeAdd(
                        safeAdd(profile.getWeightBytes(), profile.getExecutionScratchBytes()),
                        profile.getRuntimeReserveBytes());
                long perStreamKv = safeMul(profile.getKvBytesPerTokenPerStream(), ctx);
                long perStreamTotal = safeAdd(perStreamKv, profile.getRecurrentStateBytesPerStream());
                long allStreamsCost = safeMul(perStreamTotal, par);
                long withoutPromptCache = safeAdd(baseCost, allStreamsCost);

                long promptCache = request.getFixedPromptCacheBytes() != null
                        ? request.getFixedPromptCacheBytes()
                        : Math.max(0L, Math.min(request.getDefaultPromptCacheBytes(),
                                request.getAvailableDeviceBytes() - withoutPromptCache));

                long total = safeAdd(withoutPromptCache, promptCache);
                if (total < smallestRequired) {
                    smallestRequired = total;
                }
                if (total <= request.getAvailableDeviceBytes()) {
                    return AdmissionReceipt.admitted(ctx, par, promptCache, total, request.getAvailableDeviceBytes());
                }
            }
        }

        return AdmissionReceipt.refused(
                "insufficient_device_memory_for_" + profile.getModelName(),
                smallestRequired == Long.MAX_VALUE ? 0L : smallestRequired,
                request.getAvailableDeviceBytes());
    }

    private static long safeAdd(long a, long b) {
        long r = a + b;
        if (((a ^ r) & (b ^ r)) < 0L) return Long.MAX_VALUE;
        return r;
    }

    private static long safeMul(long a, long b) {
        if (a == 0L || b == 0L) return 0L;
        if (a > Long.MAX_VALUE / b) return Long.MAX_VALUE;
        return a * b;
    }
}
