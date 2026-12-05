/*
 *  ******************************************************************************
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
package org.nd4j.linalg.factory.config;

/**
 * DSP (DynamicShapePlan) configuration: batch-zero, batched GEMM,
 * cast elimination, frozen-constant folding, matmul segmentation, FP16, cuBLAS,
 * symbolic shapes, capture pool, and OOM retry.
 */
public interface DspEnvironmentConfig {

    default boolean dspBatchZero() { return true; }
    default void setDspBatchZero(boolean v) {}
    default boolean dspBatchZeroVerbose() { return false; }
    default void setDspBatchZeroVerbose(boolean v) {}
    default boolean dspBatchZeroGapOnly() { return true; }
    default void setDspBatchZeroGapOnly(boolean v) {}
    default boolean dspBatchZeroKernel() { return false; }
    default void setDspBatchZeroKernel(boolean v) {}
    default boolean dspBatchedGemm() { return true; }
    default void setDspBatchedGemm(boolean v) {}

    default boolean dspCastElimination() { return true; }
    default void setDspCastElimination(boolean enabled) {}
    default boolean dspFrozenConstantFolding() { return true; }
    default void setDspFrozenConstantFolding(boolean enabled) {}
    // Defaults below mirror sd::config::DspConfig (DspConfig.h); backends with a native
    // Environment override every accessor so the native value (incl. ND4J_DSP_* env
    // overrides) is what callers see.
    default boolean dspMatmulSegmentation() { return false; }
    default void setDspMatmulSegmentation(boolean enabled) {}
    default boolean dspFp16Compute() { return false; }
    default void setDspFp16Compute(boolean enabled) {}
    default boolean cublasTf32Enabled() { return false; }
    default void setCublasTf32Enabled(boolean enabled) {}

    /**
     * The user's explicit opt-in to TF32 for the MLX lane's FLOAT32 contractions. MLX reads
     * {@code MLX_ENABLE_TF32} once per process and defaults it ON; the lane writes this option into
     * that variable before MLX's first evaluation, so TF32 stays off unless this is {@code true}
     * ({@code ND4J_MLX_TF32}, {@link org.nd4j.common.config.ND4JSystemProperties#MLX_TF32}).
     * Backends without an MLX lane report {@code false}.
     */
    default boolean mlxTf32Enabled() { return false; }

    /**
     * Sets {@link #mlxTf32Enabled()}. MLX keeps the value it reads at its first evaluation for the
     * rest of the process, so the option has to be set before the first MLX use; the lane rejects a
     * different value afterwards with an error that names the knob. Inert on a backend without an
     * MLX lane.
     */
    default void setMlxTf32Enabled(boolean enabled) {}
    default boolean cublasCaptureWorkspace() { return true; }
    default void setCublasCaptureWorkspace(boolean enabled) {}
    default boolean dspCastSinkMatmul() { return false; }
    default void setDspCastSinkMatmul(boolean enabled) {}

    default boolean dspSymbolicShapes() { return true; }
    default void setDspSymbolicShapes(boolean enabled) {}
    // dspSymbolicShapeWarmup removed — warmup is a compile-time constant (2) in DspConfig.

    default boolean dspCapturePoolEnabled() { return true; }
    default void setDspCapturePoolEnabled(boolean enabled) {}
    default long dspCapturePoolMaxBytes() { return 1073741824L; }
    default void setDspCapturePoolMaxBytes(long bytes) {}

    /**
     * Disk budget of each compiled-kernel artifact tier's cache directory (Triton, NVRTC, Vulkan SPIR-V, ...).
     * A store that leaves a tier above it removes that tier's least recently used entries; 0 = unbounded.
     * Native default 4 GiB; environment variable ND4J_KERNEL_ARTIFACT_CACHE_MAX_BYTES.
     */
    default long dspKernelArtifactCacheMaxBytes() { return 4L * 1024 * 1024 * 1024; }
    default void setDspKernelArtifactCacheMaxBytes(long bytes) {}

    default int dspCaptureOomMaxRetries() { return 3; }
    default void setDspCaptureOomMaxRetries(int retries) {}
    default int dspCaptureOomRetryInterval() { return 4; }
    default void setDspCaptureOomRetryInterval(int interval) {}
    default int dspCublasWorkspaceMb() { return 0; }
    default void setDspCublasWorkspaceMb(int mb) {}
    default int dspGraphMetadataSafetyMb() { return 256; }
    default void setDspGraphMetadataSafetyMb(int mb) {}
    default boolean dspGapCaptureBlockExternalWorkspace() { return true; }
    default void setDspGapCaptureBlockExternalWorkspace(boolean block) {
        throw new UnsupportedOperationException(
                "setDspGapCaptureBlockExternalWorkspace is not supported by " + getClass().getName());
    }
    default boolean dspProactiveEvictBeforeCapture() { return true; }
    default void setDspProactiveEvictBeforeCapture(boolean enabled) {}
    default boolean dspLruEviction() { return true; }
    default void setDspLruEviction(boolean enabled) {}

    default boolean dspFreezeMergeSegments() { return true; }
    default void setDspFreezeMergeSegments(boolean enabled) {}
    default boolean dspFreezeRecompile() { return false; }
    default void setDspFreezeRecompile(boolean enabled) {}

    /**
     * autoregressive_decode speculative multi-row commit (default true: an accepted multi-token
     * prefix is committed in one window re-execution; false = every speculative step commits
     * exactly one token through the scalar plan). Initial value from the
     * {@code SD_MTP_MULTI_ROW_COMMIT} environment variable ({@code 0} is the explicit off switch);
     * applies to the next decode call.
     */
    default boolean mtpMultiRowCommit() { return true; }
    default void setMtpMultiRowCommit(boolean enabled) {}

    default int dspCaptureHostWorkspaceMb() { return 32; }
    default void setDspCaptureHostWorkspaceMb(int mb) {}
    default int dspCaptureWorkspaceMb() { return 512; }
    default void setDspCaptureWorkspaceMb(int mb) {}

    default String dspReplayCacheDir() { return ""; }
    default void setDspReplayCacheDir(String dir) {}
    default boolean dspReplayCacheEnabled() { return true; }
    default void setDspReplayCacheEnabled(boolean enabled) {}
    default int dspTraceSlot() { return -1; }
    default void setDspTraceSlot(int slot) {}
}
