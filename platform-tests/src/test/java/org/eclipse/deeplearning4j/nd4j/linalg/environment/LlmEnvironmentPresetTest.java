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

package org.eclipse.deeplearning4j.nd4j.linalg.environment;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.config.TritonEnvironmentConfig;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiConsumer;
import java.util.function.Function;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The Environment LLM presets ({@link Environment#applyOptimalLLMConfig()},
 * {@link Environment#applyBasicLLMConfig()}, {@link Environment#applyDebugLLMConfig()}) must apply
 * cleanly on whatever backend is live (CPU, CUDA, ZLUDA, Vulkan, TPU): every knob a preset sets
 * must read back the value the preset intended, and the cuBLAS-only knobs must be applied only
 * when the backend reports a native reader for them (otherwise left exactly as they were).
 *
 * <p>Every knob any preset touches is snapshotted before each test and restored afterwards, so the
 * presets' process-wide native settings do not leak into other tests.</p>
 */
public class LlmEnvironmentPresetTest extends BaseNd4jTestWithBackends {

    /** Backends whose Environment runs the cuBLAS-backed CUDA libnd4j artifact. */
    private static final Set<String> CUBLAS_BACKED_BACKENDS =
            new HashSet<>(Arrays.asList("JCublasBackend", "JZludaBackend"));

    private List<Knob<?>> knobs;

    @Override
    public char ordering() {
        return 'c';
    }

    @BeforeEach
    public void snapshotEnvironment() {
        knobs = allPresetKnobs();
        Environment env = Nd4j.getEnvironment();
        for (Knob<?> knob : knobs) {
            knob.save(env);
        }
    }

    @AfterEach
    public void restoreEnvironment() {
        Environment env = Nd4j.getEnvironment();
        for (Knob<?> knob : knobs) {
            knob.restore(env);
        }
    }

    @Test
    public void cublasCapabilitiesMatchTheLiveBackend() {
        Environment env = Nd4j.getEnvironment();
        String backend = Nd4j.getBackend().getClass().getSimpleName();
        boolean cublasBacked = CUBLAS_BACKED_BACKENDS.contains(backend);
        assertEquals(cublasBacked, env.isCublasTf32Supported(),
                "isCublasTf32Supported() on backend " + backend);
        assertEquals(cublasBacked, env.isCublasCaptureWorkspaceSupported(),
                "isCublasCaptureWorkspaceSupported() on backend " + backend);
    }

    @Test
    public void optimalPresetAppliesAndReadsBackOnLiveBackend() {
        Environment env = Nd4j.getEnvironment();
        assertDoesNotThrow(env::applyOptimalLLMConfig,
                "applyOptimalLLMConfig must apply on backend " + Nd4j.getBackend().getClass().getSimpleName());
        assertPresetApplied(env, optimalExpectations(), "applyOptimalLLMConfig");
    }

    @Test
    public void basicPresetAppliesAndReadsBackOnLiveBackend() {
        Environment env = Nd4j.getEnvironment();
        assertDoesNotThrow(env::applyBasicLLMConfig,
                "applyBasicLLMConfig must apply on backend " + Nd4j.getBackend().getClass().getSimpleName());
        Map<String, Object> expected = new LinkedHashMap<>();
        expected.put("cublasTf32Enabled", true);
        expected.put("dspBatchedGemm", true);
        expected.put("dspCastElimination", true);
        expected.put("dspFrozenConstantFolding", true);
        assertPresetApplied(env, expected, "applyBasicLLMConfig");
    }

    @Test
    public void debugPresetAppliesAndReadsBackOnLiveBackend() {
        Environment env = Nd4j.getEnvironment();
        assertDoesNotThrow(env::applyDebugLLMConfig,
                "applyDebugLLMConfig must apply on backend " + Nd4j.getBackend().getClass().getSimpleName());
        Map<String, Object> expected = optimalExpectations();
        expected.put("tritonVerbose", true);
        expected.put("tritonDumpSections", true);
        expected.put("tritonVerifyKernels", true);
        expected.put("tritonBuildThreads", 1);
        expected.put("tritonNumWarps", 2);
        expected.put("tritonNumStages", 2);
        assertPresetApplied(env, expected, "applyDebugLLMConfig");
    }

    /**
     * For each knob the preset sets: a supported knob must read back the preset's value; an
     * unsupported (cuBLAS-only, no native reader) knob must be untouched, i.e. still read the
     * value snapshotted before the preset ran.
     */
    private void assertPresetApplied(Environment env, Map<String, Object> expected, String preset) {
        Map<String, Knob<?>> byName = new LinkedHashMap<>();
        for (Knob<?> knob : knobs) {
            byName.put(knob.name, knob);
        }
        for (Map.Entry<String, Object> entry : expected.entrySet()) {
            Knob<?> knob = byName.get(entry.getKey());
            assertTrue(knob != null, "test knob table is missing " + entry.getKey());
            if (knob.supported.test(env)) {
                assertEquals(entry.getValue(), knob.getter.apply(env),
                        preset + " did not apply " + knob.name);
            } else {
                assertFalse(knob.supported.test(env));
                assertEquals(knob.saved, knob.getter.apply(env),
                        preset + " touched " + knob.name + " on a backend without a native reader for it");
            }
        }
    }

    private static Map<String, Object> optimalExpectations() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("tritonSkipKernels", false);
        m.put("tritonVerifyKernels", false);
        m.put("tritonVerifyKeepNative", false);
        m.put("tritonVerifyFullSnapshot", false);
        m.put("tritonForceRecapture", false);
        m.put("tritonCaptureMinExec", 1);
        m.put("tritonCooperativeLaunch", false);
        m.put("tritonVerbose", false);
        m.put("tritonDumpSections", false);
        m.put("tritonDumpArgs", false);
        m.put("tritonDumpGraphDot", false);
        m.put("dspBatchZero", false);
        m.put("dspBatchZeroKernel", false);
        m.put("dspCastSinkMatmul", false);
        m.put("dspFp16Compute", false);
        m.put("dspCastElimination", false);
        m.put("dspFrozenConstantFolding", true);
        m.put("tritonCacheEnabled", true);
        m.put("tritonAlwaysCompile", false);
        m.put("tritonDisableLineInfo", true);
        m.put("tritonBuildThreads", 4);
        m.put("tritonModuleResidencyBudgetBytes", 536870912L);
        m.put("tritonNumCTAs", 1);
        m.put("tritonEnableFpFusion", true);
        m.put("tritonFuseIdentityShapes", true);
        m.put("tritonFuseCastChains", true);
        m.put("tritonSpecializePermuteSeq1", true);
        m.put("tritonFuseAttentionNeighborhoods", true);
        m.put("tritonFusedMatmul", false);
        m.put("tritonIncludeTypes", TritonEnvironmentConfig.DEFAULT_LLM_TRITON_INCLUDE_TYPES);
        m.put("tritonSectionFusion", true);
        m.put("tritonCompileAll", true);
        m.put("tritonGraphCapture", true);
        m.put("tritonAllowFallbackCapture", false);
        m.put("tritonConsolidatedArgTable", true);
        m.put("tritonArgDirtyTracking", true);
        m.put("tritonFusionScoring", false);
        m.put("tritonMergedCaptureThroughViews", true);
        m.put("tritonNumWarps", 4);
        m.put("tritonNumStages", 1);
        m.put("cublasTf32Enabled", true);
        m.put("tritonTf32Enabled", true);
        m.put("dspBatchedGemm", true);
        m.put("dspFreezeMergeSegments", true);
        m.put("dspFreezeRecompile", false);
        m.put("cublasCaptureWorkspace", true);
        return m;
    }

    /** Every knob any LLM preset sets, with its getter, setter and native-reader capability. */
    private static List<Knob<?>> allPresetKnobs() {
        List<Knob<?>> k = new ArrayList<>();
        k.add(knob("tritonSkipKernels", Environment::tritonSkipKernels, Environment::setTritonSkipKernels));
        k.add(knob("tritonVerifyKernels", Environment::tritonVerifyKernels, Environment::setTritonVerifyKernels));
        k.add(knob("tritonVerifyKeepNative", Environment::tritonVerifyKeepNative, Environment::setTritonVerifyKeepNative));
        k.add(knob("tritonVerifyFullSnapshot", Environment::tritonVerifyFullSnapshot, Environment::setTritonVerifyFullSnapshot));
        k.add(knob("tritonForceRecapture", Environment::tritonForceRecapture, Environment::setTritonForceRecapture));
        k.add(knob("tritonCaptureMinExec", Environment::tritonCaptureMinExec, Environment::setTritonCaptureMinExec));
        k.add(knob("tritonCooperativeLaunch", Environment::tritonCooperativeLaunch, Environment::setTritonCooperativeLaunch));
        k.add(knob("tritonVerbose", Environment::tritonVerbose, Environment::setTritonVerbose));
        k.add(knob("tritonDumpSections", Environment::tritonDumpSections, Environment::setTritonDumpSections));
        k.add(knob("tritonDumpArgs", Environment::tritonDumpArgs, Environment::setTritonDumpArgs));
        k.add(knob("tritonDumpGraphDot", Environment::tritonDumpGraphDot, Environment::setTritonDumpGraphDot));
        k.add(knob("dspBatchZero", Environment::dspBatchZero, Environment::setDspBatchZero));
        k.add(knob("dspBatchZeroKernel", Environment::dspBatchZeroKernel, Environment::setDspBatchZeroKernel));
        k.add(knob("dspCastSinkMatmul", Environment::dspCastSinkMatmul, Environment::setDspCastSinkMatmul));
        k.add(knob("dspFp16Compute", Environment::dspFp16Compute, Environment::setDspFp16Compute));
        k.add(knob("dspCastElimination", Environment::dspCastElimination, Environment::setDspCastElimination));
        k.add(knob("dspFrozenConstantFolding", Environment::dspFrozenConstantFolding,
                Environment::setDspFrozenConstantFolding));
        k.add(knob("tritonCacheEnabled", Environment::tritonCacheEnabled, Environment::setTritonCacheEnabled));
        k.add(knob("tritonAlwaysCompile", Environment::tritonAlwaysCompile, Environment::setTritonAlwaysCompile));
        k.add(knob("tritonDisableLineInfo", Environment::tritonDisableLineInfo, Environment::setTritonDisableLineInfo));
        k.add(knob("tritonBuildThreads", Environment::tritonBuildThreads, Environment::setTritonBuildThreads));
        k.add(knob("tritonModuleResidencyBudgetBytes", Environment::tritonModuleResidencyBudgetBytes,
                Environment::setTritonModuleResidencyBudgetBytes));
        k.add(knob("tritonNumCTAs", Environment::tritonNumCTAs, Environment::setTritonNumCTAs));
        k.add(knob("tritonEnableFpFusion", Environment::tritonEnableFpFusion, Environment::setTritonEnableFpFusion));
        k.add(knob("tritonFuseIdentityShapes", Environment::tritonFuseIdentityShapes, Environment::setTritonFuseIdentityShapes));
        k.add(knob("tritonFuseCastChains", Environment::tritonFuseCastChains, Environment::setTritonFuseCastChains));
        k.add(knob("tritonSpecializePermuteSeq1", Environment::tritonSpecializePermuteSeq1,
                Environment::setTritonSpecializePermuteSeq1));
        k.add(knob("tritonFuseAttentionNeighborhoods", Environment::tritonFuseAttentionNeighborhoods,
                Environment::setTritonFuseAttentionNeighborhoods));
        k.add(knob("tritonFusedMatmul", Environment::tritonFusedMatmul, Environment::setTritonFusedMatmul));
        k.add(knob("tritonIncludeTypes", Environment::tritonIncludeTypes, Environment::setTritonIncludeTypes));
        k.add(knob("tritonSectionFusion", Environment::tritonSectionFusion, Environment::setTritonSectionFusion));
        k.add(knob("tritonCompileAll", Environment::tritonCompileAll, Environment::setTritonCompileAll));
        k.add(knob("tritonGraphCapture", Environment::tritonGraphCapture, Environment::setTritonGraphCapture));
        k.add(knob("tritonAllowFallbackCapture", Environment::tritonAllowFallbackCapture,
                Environment::setTritonAllowFallbackCapture));
        k.add(knob("tritonConsolidatedArgTable", Environment::tritonConsolidatedArgTable,
                Environment::setTritonConsolidatedArgTable));
        k.add(knob("tritonArgDirtyTracking", Environment::tritonArgDirtyTracking, Environment::setTritonArgDirtyTracking));
        k.add(knob("tritonFusionScoring", Environment::tritonFusionScoring, Environment::setTritonFusionScoring));
        k.add(knob("tritonMergedCaptureThroughViews", Environment::tritonMergedCaptureThroughViews,
                Environment::setTritonMergedCaptureThroughViews));
        k.add(knob("tritonNumWarps", Environment::tritonNumWarps, Environment::setTritonNumWarps));
        k.add(knob("tritonNumStages", Environment::tritonNumStages, Environment::setTritonNumStages));
        k.add(gatedKnob("cublasTf32Enabled", Environment::cublasTf32Enabled, Environment::setCublasTf32Enabled,
                Environment::isCublasTf32Supported));
        k.add(knob("tritonTf32Enabled", Environment::tritonTf32Enabled, Environment::setTritonTf32Enabled));
        k.add(knob("dspBatchedGemm", Environment::dspBatchedGemm, Environment::setDspBatchedGemm));
        k.add(knob("dspFreezeMergeSegments", Environment::dspFreezeMergeSegments, Environment::setDspFreezeMergeSegments));
        k.add(knob("dspFreezeRecompile", Environment::dspFreezeRecompile, Environment::setDspFreezeRecompile));
        k.add(gatedKnob("cublasCaptureWorkspace", Environment::cublasCaptureWorkspace,
                Environment::setCublasCaptureWorkspace, Environment::isCublasCaptureWorkspaceSupported));
        return k;
    }

    private static <T> Knob<T> knob(String name, Function<Environment, T> getter, BiConsumer<Environment, T> setter) {
        return new Knob<>(name, getter, setter, env -> true);
    }

    private static <T> Knob<T> gatedKnob(String name, Function<Environment, T> getter,
                                         BiConsumer<Environment, T> setter, Predicate<Environment> supported) {
        return new Knob<>(name, getter, setter, supported);
    }

    /** One preset-controlled Environment setting plus its pre-test value. */
    private static final class Knob<T> {
        private final String name;
        private final Function<Environment, T> getter;
        private final BiConsumer<Environment, T> setter;
        private final Predicate<Environment> supported;
        private T saved;

        private Knob(String name, Function<Environment, T> getter, BiConsumer<Environment, T> setter,
                     Predicate<Environment> supported) {
            this.name = name;
            this.getter = getter;
            this.setter = setter;
            this.supported = supported;
        }

        private void save(Environment env) {
            saved = getter.apply(env);
        }

        /** Restores the pre-test value; an unsupported knob was never written, so it is left alone. */
        private void restore(Environment env) {
            if (supported.test(env)) {
                setter.accept(env, saved);
            }
        }
    }
}
