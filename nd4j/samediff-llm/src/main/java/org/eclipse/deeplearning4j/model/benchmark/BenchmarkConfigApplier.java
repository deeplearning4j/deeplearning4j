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

package org.eclipse.deeplearning4j.model.benchmark;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspCompilationMode;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Applies benchmark configurations to the ND4J environment and SameDiff models.
 *
 * Extracts the config application, model reset, and compilation logic that was
 * previously embedded in test classes. This allows any model benchmark to reuse
 * the same configuration machinery.
 */
@Slf4j
public class BenchmarkConfigApplier {

    /**
     * Reset all cached state in a model between benchmark configurations.
     * Invalidates GPU-resident Triton modules (disk cache persists across runs).
     * Clears DSP plan cache which must be recompiled for each config.
     */
    public static void resetModelState(SameDiff model) {
        model.resetSession();
        model.clearPlaceholderOverrides();
        model.clearPlaceholders(true);
        model.clearOpInputs();
        model.clearDynamicShapePlanCache();

        // Reset execution mode to AUTO so the next benchmark config starts clean.
        // graphExecutionMode is a persistent field on the shared cached SameDiff model.
        // Without this reset, a prior config's SLOT_BY_SLOT mode leaks into the next
        // config's auto-compile path (resolveRequestedGraphExecutionMode reads sd.graphExecutionMode
        // when requestedMode is null).
        model.setGraphExecutionMode(GraphExecutionMode.AUTO);
        model.setDspAutoCompileEnabled(true);
        model.setDspNativeAutoCompileEnabled(true);

        // Invalidate the Triton GPU module cache between configs. Each config
        // creates a new native plan with different segment boundaries, which means
        // different CUmodule/CUfunction handles. If stale CUmodule entries from
        // a prior config remain in the singleton TritonGraphBackend cache, CUDA
        // graph capture can reference invalidated CUfunction pointers, causing
        // SIGSEGV on cudaGraphLaunch. The Triton disk cache
        // (~/.kompile/cache/triton/ by default) is NOT affected — reloading modules
        // from disk (cuModuleLoadDataEx) is fast.
        NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        if (nativeOps.isTritonAvailable()) {
            nativeOps.invalidateTritonCache();
            nativeOps.resetTritonCounters();
        }

        // Trim GPU memory pools after resetting session to reclaim freed plan arrays.
        // resetSession() closes the DSP executor which frees ~256 MB of plan-owned arrays
        // via cudaFreeAsync. Without trimming, these deferred frees accumulate across
        // benchmark configs and cause OOM before the full 250-token decode completes.
        int numDevices = Nd4j.getAffinityManager().getNumberOfDevices();
        for (int d = 0; d < numDevices; d++) {
            nativeOps.trimMemoryPool(d);
        }
    }

    /**
     * Apply all environment flags from a benchmark config (no executor, no per-step timing).
     */
    public static void apply(BenchmarkConfig config) {
        apply(config, null);
    }

    /**
     * Apply all environment flags from a benchmark config.
     * @param config benchmark configuration
     * @param executor optional DSP executor — if provided and config enables
     *                 dspExecutionTiming, per-step native timing is enabled on the plan.
     */
    public static void apply(BenchmarkConfig config,
                             DynamicShapePlanExecutor executor) {
        Environment env = Nd4j.getEnvironment();

        // Reset to a neutral baseline, then apply the explicit benchmark config.
        // The process defaults are intentionally optimal; benchmark configs must
        // still be isolated from whatever a prior test/config changed.
        env.setDspBatchZero(false);
        env.setDspBatchZeroKernel(false);
        env.setDspBatchedGemm(false);
        env.setDspCastSinkMatmul(false);
        env.setTritonGraphCapture(false);
        // On CPU AUTO mode (including GPU-style Triton configs that resolveNonTritonExecutionMode
        // maps to AUTO on CPU, e.g. BenchmarkConfig.optimal()), TritonCpuGraphBackend honors
        // tritonSectionFusion() to fuse [matmul, cast], [matmul, add], [cast, elemwise], and
        // multi-op elementwise chains (such as Vision GELU). Keep section fusion enabled for
        // CPU AUTO (matching Environment's default), while resetting to false for explicit
        // non-AUTO modes and GPU configs (which set it explicitly below).
        boolean cpuAutoMode = env.isCPU()
                && (config.getExecutionMode() == GraphExecutionMode.AUTO
                    || (config.getExecutionMode() == null && config.isTriton()));
        env.setTritonSectionFusion(cpuAutoMode);
        env.setTritonConsolidatedArgTable(false);
        env.setTritonArgDirtyTracking(false);
        env.setTritonSkipKernels(false);
        env.setTritonVerifyKernels(false);
        env.setTritonVerifyKeepNative(false);
        env.setTritonVerifyFullSnapshot(false);
        env.setTritonForceRecapture(false);
        env.setTritonIncludeTypes("");
        env.setTritonCaptureMinExec(1);
        env.setTritonCompileAll(false);
        env.setTritonCooperativeLaunch(false);
        env.setTritonVerbose(false);
        env.setTritonDumpSections(false);
        env.setTritonDumpArgs(false);
        env.setTritonDumpGraphDot(false);
        env.setTritonAllowFallbackCapture(false);
        env.setTritonMergedCaptureThroughViews(true);

        // Apply the named profile first, then let explicit config fields override it.
        // This keeps profile defaults useful without silently discarding per-config tuning.
        applyTritonProfile(config.getTritonProfile());

        if (shouldUseTritonPolicy(config)) {
            env.setTritonIncludeTypes(config.getTritonIncludeTypes());
            env.setTritonSectionFusion(config.isTritonSectionFusion());
            env.setTritonGraphCapture(config.isTritonGraphCapture());
            env.setTritonConsolidatedArgTable(config.isTritonConsolidatedArgTable());
            env.setTritonArgDirtyTracking(config.isTritonArgDirtyTracking());
            env.setTritonCaptureMinExec(config.getCaptureMinExec());
            env.setTritonCooperativeLaunch(config.isTritonCooperativeLaunch());
            env.setTritonCompileAll(config.isTritonCompileAll());
            env.setTritonSkipKernels(config.isTritonSkipKernels());
            env.setTritonVerifyKernels(config.isTritonVerifyKernels());
            env.setTritonVerifyFullSnapshot(config.isTritonVerifyFullSnapshot());
            env.setTritonForceRecapture(config.isTritonForceRecapture());
            env.setTritonVerbose(config.isTritonVerbose());
            env.setTritonDumpSections(config.isTritonDumpSections());
            env.setTritonAllowFallbackCapture(config.isTritonAllowFallbackCapture());
            env.setTritonMergedCaptureThroughViews(config.isTritonMergedCaptureThroughViews());
            env.setTritonEnableFpFusion(config.isTritonEnableFpFusion());
            if (config.getTritonCoopTargetBlocks() > 0) env.setTritonCoopTargetBlocks(config.getTritonCoopTargetBlocks());
            if (config.getTritonNumWarps() > 0) env.setTritonNumWarps(config.getTritonNumWarps());
            if (config.getTritonNumStages() > 0) env.setTritonNumStages(config.getTritonNumStages());
            if (config.getTritonNumCTAs() > 0) env.setTritonNumCTAs(config.getTritonNumCTAs());
            if (config.getTritonMaxNreg() > 0) env.setTritonMaxNreg(config.getTritonMaxNreg());
            if (config.getTritonAttentionBlockN() > 0) env.setTritonAttentionBlockN(config.getTritonAttentionBlockN());
            if (config.getTritonMaxSubsegmentOps() > 0) env.setTritonMaxSubsegmentOps(config.getTritonMaxSubsegmentOps());
            if (config.getTritonMaxSubsegmentSections() > 0) env.setTritonMaxSubsegmentSections(config.getTritonMaxSubsegmentSections());
            if (config.getTritonBuildThreads() > 0) env.setTritonBuildThreads(config.getTritonBuildThreads());
            
            // Triton segment fusion optimization flags
            env.setTritonFuseIdentityShapes(config.isTritonFuseIdentityShapes());
            env.setTritonFuseCastChains(config.isTritonFuseCastChains());
            env.setTritonSpecializePermuteSeq1(config.isTritonSpecializePermuteSeq1());
            env.setTritonFuseAttentionNeighborhoods(config.isTritonFuseAttentionNeighborhoods());
            env.setTritonFusedMatmul(config.isTritonFusedMatmul());
            env.setTritonFusionScoring(config.isTritonFusionScoring());
            env.setTritonFusionMinScore(config.getTritonFusionMinScore());
        }

        // cuBLAS TF32: enables tensor cores for FP32 GEMMs on sm_80+ (Ampere+); CUDA-only.
        if ("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend"))) {
            env.setCublasTf32Enabled(config.isCublasTf32());
        }

        // Triton TF32: enables tensor cores for Triton-compiled DotOps on sm_80+
        env.setTritonTf32Enabled(config.isTritonTf32());

        // DSP optimization flags
        env.setDspCastElimination(config.isDspCastElimination());
        env.setDspCastSinkMatmul(config.isDspCastSinkMatmul());
        env.setDspFp16Compute(config.isDspFp16Compute());

        // DSP batch optimizations
        env.setDspBatchZero(config.isDspBatchZero());
        env.setDspBatchZeroKernel(config.isDspBatchZeroKernel());
        env.setDspBatchedGemm(config.isDspBatchedGemm());

        // DSP freeze/merge
        env.setDspFreezeMergeSegments(config.isDspFreezeMergeSegments());
        env.setDspFreezeRecompile(config.isDspFreezeRecompile());

        // DSP execution timing must survive the no-executor apply(config) path used by
        // BenchmarkRunner. GenerationPipeline reads this per-config bridge after the
        // decode plan exists. Do not reuse VLM_BENCHMARK_OP_TIMING here: that property
        // is an independent user-requested native op profile and must not be clobbered
        // when a benchmark config has dspExecutionTiming=false.
        System.setProperty(ND4JSystemProperties.VLM_BENCHMARK_DSP_EXECUTION_TIMING,
                Boolean.toString(config.isDspExecutionTiming()));
        if (config.isDspExecutionTiming() && executor != null) {
            executor.setExecutionTimingEnabled(true);
        }

        // Enable DSP diagnostics for graph capture configs.
        // MEMORY is NOT auto-enabled — it emits ~1661 fprintf+fflush calls per decode
        // step at FULL level (writeOutputSlot/SLOT_WRITE for every slot), which adds
        // ~250ms/step of I/O overhead and drops throughput from 100+ to ~4 tok/s.
        // EXECUTE is NOT auto-enabled — it triggers per-step cudaStreamSynchronize
        // for argmax logging (~5ms penalty per decode step). Enable explicitly via
        // -Dnd4j.dsp.diagnostics=MEMORY,EXECUTE when needed for debugging.
        // NEVER override a user-configured diagnostics setup: this applier runs at
        // EVERY pipeline creation, and setLevel(LEVEL_DETAILED) here silently
        // downgraded an explicit -Dnd4j.dsp.diagnostics.level=full for the second
        // and later pipelines in a JVM (the first pipeline survived only because
        // the lazy Java-side initialize() re-applied the env level after the first
        // applier pass). Convenience defaults apply ONLY when the user set nothing.
        // An empty value is not a setting: surefire forwards every undefined
        // ${nd4j.dsp.diagnostics*} as "", and DspDiagnostics and the native config
        // both read "" as unset.
        boolean userConfiguredDiagnostics =
                isSet(System.getProperty(ND4JSystemProperties.DSP_DIAGNOSTICS))
                || isSet(System.getenv(ND4JEnvironmentVars.DSP_DIAGNOSTICS))
                || isSet(System.getProperty(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL))
                || isSet(System.getenv(ND4JEnvironmentVars.DSP_DIAGNOSTICS_LEVEL));
        if (userConfiguredDiagnostics) {
            // Benchmark configurations are applied before the plan executes, so this is
            // the reliable point to bridge forked JVM properties into native diagnostics.
            // Relying on a later incidental DspDiagnostics call leaves requested categories
            // silently disabled when the benchmark itself does not touch the Java facade.
            DspDiagnostics.initialize();
        } else if (config.isTritonGraphCapture()
                || config.getExecutionMode() == GraphExecutionMode.CUDA_GRAPHS) {
            DspDiagnostics.enableCategories(
                    DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK |
                    DspDiagnostics.BACKEND);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        }

        log.info("  Config applied: mode={} types='{}' fusion={} gc={} argTable={} dirty={} " +
                        "coopLaunch={} compileAll={} skipK={} verifyK={} fpFusion={} " +
                        "warps={} stages={} ctas={} maxNreg={} maxSubOps={} maxSubSections={} " +
                        "profile={} minExec={}",
                config.getExecutionMode(), config.getTritonIncludeTypes(), config.isTritonSectionFusion(),
                config.isTritonGraphCapture(), config.isTritonConsolidatedArgTable(),
                config.isTritonArgDirtyTracking(), config.isTritonCooperativeLaunch(),
                config.isTritonCompileAll(), env.tritonSkipKernels(), config.isTritonVerifyKernels(),
                env.tritonEnableFpFusion(), env.tritonNumWarps(), env.tritonNumStages(),
                env.tritonNumCTAs(), env.tritonMaxNreg(), env.tritonMaxSubsegmentOps(),
                env.tritonMaxSubsegmentSections(), config.getTritonProfile(), config.getCaptureMinExec());

        // Verify critical flags were applied correctly
        if (shouldUseTritonPolicy(config)) {
            verify(config.getTritonIncludeTypes().equals(env.tritonIncludeTypes()),
                    "tritonIncludeTypes not applied");
            verify(config.isTritonSectionFusion() == env.tritonSectionFusion(),
                    "tritonSectionFusion not applied");
            verify(config.isTritonGraphCapture() == env.tritonGraphCapture(),
                    "tritonGraphCapture not applied");
            verify(config.isTritonConsolidatedArgTable() == env.tritonConsolidatedArgTable(),
                    "tritonConsolidatedArgTable not applied");
            verify(config.isTritonArgDirtyTracking() == env.tritonArgDirtyTracking(),
                    "tritonArgDirtyTracking not applied");
            verify(config.getCaptureMinExec() == env.tritonCaptureMinExec(),
                    "tritonCaptureMinExec not applied");
            verify(config.isTritonCompileAll() == env.tritonCompileAll(),
                    "tritonCompileAll not applied");
            verify(config.isTritonSkipKernels() == env.tritonSkipKernels(),
                    "tritonSkipKernels not applied");
            verify(config.isTritonVerifyKernels() == env.tritonVerifyKernels(),
                    "tritonVerifyKernels not applied");
            if (config.getTritonCoopTargetBlocks() > 0) {
                verify(config.getTritonCoopTargetBlocks() == env.tritonCoopTargetBlocks(),
                        "tritonCoopTargetBlocks not applied");
            }
            if (config.getTritonNumWarps() > 0) {
                verify(config.getTritonNumWarps() == env.tritonNumWarps(),
                        "tritonNumWarps not applied");
            }
            if (config.getTritonNumStages() > 0) {
                verify(config.getTritonNumStages() == env.tritonNumStages(),
                        "tritonNumStages not applied");
            }
            if (config.getTritonNumCTAs() > 0) {
                verify(config.getTritonNumCTAs() == env.tritonNumCTAs(),
                        "tritonNumCTAs not applied");
            }
            if (config.getTritonMaxNreg() > 0) {
                verify(config.getTritonMaxNreg() == env.tritonMaxNreg(),
                        "tritonMaxNreg not applied");
            }
            if (config.getTritonMaxSubsegmentOps() > 0) {
                verify(config.getTritonMaxSubsegmentOps() == env.tritonMaxSubsegmentOps(),
                        "tritonMaxSubsegmentOps not applied");
            }
            if (config.getTritonMaxSubsegmentSections() > 0) {
                verify(config.getTritonMaxSubsegmentSections() == env.tritonMaxSubsegmentSections(),
                        "tritonMaxSubsegmentSections not applied");
            }
            if (config.getTritonBuildThreads() > 0) {
                verify(config.getTritonBuildThreads() == env.tritonBuildThreads(),
                        "tritonBuildThreads not applied");
            }
            // Triton segment fusion flags verification
            verify(config.isTritonFuseIdentityShapes() == env.tritonFuseIdentityShapes(),
                    "tritonFuseIdentityShapes not applied");
            verify(config.isTritonFuseCastChains() == env.tritonFuseCastChains(),
                    "tritonFuseCastChains not applied");
            verify(config.isTritonSpecializePermuteSeq1() == env.tritonSpecializePermuteSeq1(),
                    "tritonSpecializePermuteSeq1 not applied");
            verify(config.isTritonFuseAttentionNeighborhoods() == env.tritonFuseAttentionNeighborhoods(),
                    "tritonFuseAttentionNeighborhoods not applied");
            verify(config.isTritonFusedMatmul() == env.tritonFusedMatmul(),
                    "tritonFusedMatmul not applied");
            verify(config.isTritonFusionScoring() == env.tritonFusionScoring(),
                    "tritonFusionScoring not applied");
            verify(config.getTritonFusionMinScore() == env.tritonFusionMinScore(),
                    "tritonFusionMinScore not applied");
        } else {
            verify("".equals(env.tritonIncludeTypes()),
                    "tritonIncludeTypes should be empty for non-Triton config");
            verify(!env.tritonGraphCapture(),
                    "tritonGraphCapture should be false for non-Triton config");
        }
    }

    /**
     * Apply a named Triton compiler profile.
     */
    public static void applyTritonProfile(String profile) {
        Environment env = Nd4j.getEnvironment();
        env.setTritonCacheEnabled(true);
        env.setTritonAlwaysCompile(false);
        env.setTritonDisableLineInfo(true);

        switch (profile) {
            case "DEBUG_FAST":
                env.setTritonBuildThreads(1);
                env.setTritonMaxSubsegmentOps(8);
                env.setTritonMaxSubsegmentSections(2);
                env.setTritonNumWarps(2);
                env.setTritonNumStages(2);
                env.setTritonNumCTAs(1);
                env.setTritonMaxNreg(64);
                env.setTritonEnableFpFusion(false);
                env.setTritonVerbose(true);
                env.setTritonDumpSections(true);
                env.setTritonDumpArgs(false);
                env.setTritonKernelDump(false);
                env.setTritonLogAllPatterns(false);
                env.setTritonCoopTargetBlocks(1);
                break;
            case "BALANCED":
                // The MAX_AUTOTUNE compiler knobs: every kernel keeps the warps and stages
                // its IR builder chose. A config's explicit fields override them in apply().
                // Preserve tritonDisableLineInfo=true set above (matching Environment.applyOptimalLLMConfig())
                // so cuModuleLoadDataEx does not emit DWARF line info or split the Triton disk cache key.
                SameDiff.applyDspCompilationPreset(DspCompilationMode.MAX_AUTOTUNE);
                env.setTritonDisableLineInfo(true);
                env.setTritonNumCTAs(1);
                env.setTritonVerbose(true);
                env.setTritonDumpSections(false);
                env.setTritonDumpArgs(false);
                env.setTritonKernelDump(false);
                env.setTritonLogAllPatterns(false);
                env.setTritonCoopTargetBlocks(0);
                env.setTritonCooperativeLaunch(false);
                break;
            default: // MAX_PERF / MAX_AUTOTUNE
                SameDiff.applyDspCompilationPreset(DspCompilationMode.MAX_AUTOTUNE);
                env.setTritonDisableLineInfo(true);
                env.setTritonNumCTAs(1);
                env.setTritonVerbose(false);
                env.setTritonDumpSections(false);
                env.setTritonDumpArgs(false);
                env.setTritonKernelDump(false);
                env.setTritonLogAllPatterns(false);
                env.setTritonCoopTargetBlocks(0);
                env.setTritonCooperativeLaunch(false);
                break;
        }
    }

    /**
     * Compile a model for the given benchmark config.
     *
     * For Triton configs, compiles in MAX_AUTOTUNE's strict TRITON mode with the Triton
     * knobs {@link #apply} set. For non-Triton configs, compiles with the specified execution mode.
     *
     * @param model   the SameDiff model to compile
     * @param label   human-readable label for logging
     * @param outputs the output variable names
     * @param config  the benchmark config
     * @return the effective execution mode after compilation
     */
    /**
     * Returns true when a Triton-typed BenchmarkConfig should drive the native
     * Triton MAX_AUTOTUNE policy on the active backend. On CPU builds compiled
     * with -Dlibnd4j.triton=ON, Triton-CPU is orders of magnitude slower than
     * AUTO's OpenVINO / OneDNN Graph cascade, so CPU only selects MAX_AUTOTUNE
     * when GraphExecutionMode.TRITON is explicitly requested.
     */
    public static boolean shouldUseTritonPolicy(BenchmarkConfig config) {
        if (!config.isTriton()) {
            return false;
        }
        if (Nd4j.getEnvironment().isCPU()) {
            return config.getExecutionMode() == GraphExecutionMode.TRITON;
        }
        return true;
    }

    private static GraphExecutionMode resolveNonTritonExecutionMode(BenchmarkConfig config) {
        GraphExecutionMode mode = config.getExecutionMode();
        if (mode == null && config.isTriton() && Nd4j.getEnvironment().isCPU()) {
            return GraphExecutionMode.AUTO;
        }
        if (mode == null) {
            throw new IllegalStateException(config.getName() + ": non-Triton config must have executionMode set");
        }
        return mode;
    }

    public static GraphExecutionMode compileModel(SameDiff model, String label,
                                                   List<String> outputs, BenchmarkConfig config) {
        if (shouldUseTritonPolicy(config)) {
            return compileTritonModel(model, label, outputs);
        } else {
            return model.compileNativeDynamicShapePlan(outputs, resolveNonTritonExecutionMode(config), true);
        }
    }

    /**
     * Compile a pair of models (e.g., decoder + embed_tokens) for the given config.
     */
    public static void compileModels(SameDiff model1, String label1,
                                     SameDiff model2, String label2,
                                     BenchmarkConfig config) {
        List<String> outputs1 = model1.outputs() == null
                ? Collections.emptyList() : new ArrayList<>(model1.outputs());
        List<String> outputs2 = model2.outputs() == null
                ? Collections.emptyList() : new ArrayList<>(model2.outputs());

        verify(!outputs1.isEmpty(), config.getName() + ": " + label1 + " has no configured outputs");
        verify(!outputs2.isEmpty(), config.getName() + ": " + label2 + " has no configured outputs");

        long start = System.currentTimeMillis();
        if (shouldUseTritonPolicy(config)) {
            log.info("  Compiling with Triton MAX_AUTOTUNE (types={})", config.getTritonIncludeTypes());
            GraphExecutionMode mode1 = compileTritonModel(model1, label1, outputs1);
            GraphExecutionMode mode2 = compileTritonModel(model2, label2, outputs2);
            verify(mode1 == GraphExecutionMode.TRITON,
                    config.getName() + ": " + label1 + " did not compile to TRITON mode");
            verify(mode2 == GraphExecutionMode.TRITON,
                    config.getName() + ": " + label2 + " did not compile to TRITON mode");
        } else {
            GraphExecutionMode effectiveMode = resolveNonTritonExecutionMode(config);
            log.info("  Compiling with mode {}", effectiveMode);
            GraphExecutionMode mode1 = model1.compileNativeDynamicShapePlan(
                    outputs1, effectiveMode, true);
            GraphExecutionMode mode2 = model2.compileNativeDynamicShapePlan(
                    outputs2, effectiveMode, true);
            verify(mode1 != null, config.getName() + ": " + label1 + " compile returned null mode");
            verify(mode2 != null, config.getName() + ": " + label2 + " compile returned null mode");
            log.info("  Compiled: {}={} {}={}", label1, mode1, label2, mode2);
        }
        log.info("  Compile done [{}ms]", System.currentTimeMillis() - start);
    }

    private static void verify(boolean condition, String message) {
        if (!condition) {
            throw new IllegalStateException(message);
        }
    }

    private static boolean isSet(String value) {
        return value != null && !value.isEmpty();
    }

    private static GraphExecutionMode compileTritonModel(SameDiff model, String label, List<String> outputs) {
        model.setDspAutoCompileEnabled(true);
        model.setDspNativeAutoCompileEnabled(true);
        // apply() set the config's Triton knobs; the MAX_AUTOTUNE preset would overwrite
        // them, so take only its execution mode and strictness.
        model.setDspCompilationPolicy(DspCompilationMode.MAX_AUTOTUNE);

        GraphExecutionMode effectiveMode = model.compileNativeDynamicShapePlan(outputs.toArray(new String[0]));
        if (effectiveMode != GraphExecutionMode.TRITON) {
            throw new IllegalStateException("MAX_AUTOTUNE for " + label +
                    " resolved to " + effectiveMode + " instead of TRITON");
        }
        return effectiveMode;
    }
}
