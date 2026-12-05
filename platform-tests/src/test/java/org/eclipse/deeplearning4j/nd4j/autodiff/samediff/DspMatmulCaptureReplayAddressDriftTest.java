/*
 *  ******************************************************************************
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  * SPDX-License-Identifier: Apache-2.0
 *  ******************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.bytedeco.javacpp.Pointer;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression: a legacy-arithmetic MATMUL section must remain correct
 * after capture when BOTH operands and the elementwise epilogue input are rebound.
 *
 * <p>ADR-0082 sections 1/2 and ADR-0089's capture-buffer contract stage changing
 * placeholders at stable plan-owned addresses. Same-shape caller input replacement
 * must therefore keep the existing plan REPLAYING, not return a warmup result or
 * run a native matmul. Generation changes are not mandatory when staging itself
 * keeps the effective addresses stable. POINTERS_STABLE is a REPLAYING
 * guarantee, not a separate PlanPhase value.
 *
 * <p>Small, positive integer fixtures make every product, partial sum and bias
 * addition exactly representable even in BFLOAT16 (maximum result is 215).
 * This is an address-coherence test, not a summation-order/tolerance test: native
 * GEMV/GEMM, TF32 and compiled dot products must agree bit for bit on these inputs.
 *
 * <p>TRITON is a CUDA lane. On nd4j-native the same complete numerical/lifecycle
 * matrix explicitly exercises CPU AUTO's native/compiled cascade; it does not
 * pretend to compile a CUDA lane, skip the CPU run, or request a Triton fallback.
 *
 * <p>Use the existing forwarded {@code dsp.matrix.config=TRITON|OPTIMAL} property
 * to run one named configuration. Both CUDA configurations include MATMUL for
 * this targeted admission test; OPTIMAL's production whitelist omits MATMUL.
 */
@Tag(TagNames.FULL_CI)
@DisplayName("DSP MATMUL capture replay address drift")
@TestInstance(TestInstance.Lifecycle.PER_METHOD)
public class DspMatmulCaptureReplayAddressDriftTest {
    private static final int MAX_WARMUP = 32;
    private static final int DRIFT_REPLAYS = 4;
    private static final DataType[] DTYPES = {
            DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE
    };

    private SameDiff sd;
    // Keep every old allocation alive: allocator address reuse must not hide drift.
    private final List<INDArray> callerArrays = new ArrayList<>();
    private final List<Runnable> restores = new ArrayList<>();

    enum ShapeCase {
        GEMV_ROW(1, 9, false), GEMV_COLUMN(5, 1, false),
        GEMM(5, 9, false), BATCHED_GEMM(3, 5, true);
        final int m;
        final int n;
        final boolean batched;
        ShapeCase(int m, int n, boolean batched) {
            this.m = m;
            this.n = n;
            this.batched = batched;
        }
        long[] operand(boolean left, boolean transpose) {
            long rows = left ? m : 7;
            long cols = left ? 7 : n;
            return shape(transpose ? cols : rows, transpose ? rows : cols);
        }
        long[] output() { return shape(m, n); }
        private long[] shape(long rows, long cols) {
            return batched ? new long[]{2, rows, cols} : new long[]{rows, cols};
        }
    }

    static Stream<Arguments> captureCases() {
        String selected = System.getProperty("dsp.matrix.config", "").trim();
        if (!selected.isEmpty() && !List.of("TRITON", "OPTIMAL").contains(selected)) {
            throw new IllegalArgumentException("Unknown dsp.matrix.config=" + selected);
        }
        Stream.Builder<Arguments> cases = Stream.builder();
        for (String config : List.of("TRITON", "OPTIMAL")) {
            if (!selected.isEmpty() && !selected.equals(config)) continue;
            for (ShapeCase shape : ShapeCase.values()) {
                for (DataType dtype : DTYPES) {
                    for (boolean transposeA : new boolean[]{false, true}) {
                        for (boolean transposeB : new boolean[]{false, true}) {
                            for (boolean epilogue : new boolean[]{false, true}) {
                                String name = config + "/" + shape + "/" + dtype
                                        + "/ta=" + transposeA + "/tb=" + transposeB
                                        + (epilogue ? "/matmul+add" : "/matmul");
                                cases.add(Arguments.of(Named.of(name, config), shape, dtype,
                                        transposeA, transposeB, epilogue));
                            }
                        }
                    }
                }
            }
        }
        return cases.build();
    }

    @BeforeEach
    void snapshotEnvironment() {
        Environment env = Nd4j.getEnvironment();
        remember(InferenceSession.isDynamicShapePlanEnabled(), InferenceSession::setDynamicShapePlanEnabled);
        // The config applier and its MAX_AUTOTUNE profile mutate process-wide state.
        // Snapshot all fields they touch here, including diagnostics, so this class
        // can run in the same JVM as DspSlotLifecycleAuditTest and the core batch.
        remember(env.dspBatchZero(), env::setDspBatchZero);
        remember(env.dspBatchZeroKernel(), env::setDspBatchZeroKernel);
        remember(env.dspBatchedGemm(), env::setDspBatchedGemm);
        remember(env.dspCastSinkMatmul(), env::setDspCastSinkMatmul);
        remember(env.dspCastElimination(), env::setDspCastElimination);
        remember(env.dspFp16Compute(), env::setDspFp16Compute);
        remember(env.dspFreezeMergeSegments(), env::setDspFreezeMergeSegments);
        remember(env.dspFreezeRecompile(), env::setDspFreezeRecompile);
        remember(env.tritonGraphCapture(), env::setTritonGraphCapture);
        remember(env.tritonSectionFusion(), env::setTritonSectionFusion);
        remember(env.tritonConsolidatedArgTable(), env::setTritonConsolidatedArgTable);
        remember(env.tritonArgDirtyTracking(), env::setTritonArgDirtyTracking);
        remember(env.tritonSkipKernels(), env::setTritonSkipKernels);
        remember(env.tritonVerifyKernels(), env::setTritonVerifyKernels);
        remember(env.tritonVerifyKeepNative(), env::setTritonVerifyKeepNative);
        remember(env.tritonVerifyFullSnapshot(), env::setTritonVerifyFullSnapshot);
        remember(env.tritonForceRecapture(), env::setTritonForceRecapture);
        remember(env.tritonIncludeTypes(), env::setTritonIncludeTypes);
        remember(env.tritonCaptureMinExec(), env::setTritonCaptureMinExec);
        remember(env.tritonCompileAll(), env::setTritonCompileAll);
        remember(env.tritonCooperativeLaunch(), env::setTritonCooperativeLaunch);
        remember(env.tritonVerbose(), env::setTritonVerbose);
        remember(env.tritonDumpSections(), env::setTritonDumpSections);
        remember(env.tritonDumpArgs(), env::setTritonDumpArgs);
        remember(env.tritonDumpGraphDot(), env::setTritonDumpGraphDot);
        remember(env.tritonAllowFallbackCapture(), env::setTritonAllowFallbackCapture);
        remember(env.tritonMergedCaptureThroughViews(), env::setTritonMergedCaptureThroughViews);
        remember(env.tritonEnableFpFusion(), env::setTritonEnableFpFusion);
        remember(env.tritonCoopTargetBlocks(), env::setTritonCoopTargetBlocks);
        remember(env.tritonNumWarps(), env::setTritonNumWarps);
        remember(env.tritonNumStages(), env::setTritonNumStages);
        remember(env.tritonNumCTAs(), env::setTritonNumCTAs);
        remember(env.tritonMaxNreg(), env::setTritonMaxNreg);
        remember(env.tritonAttentionBlockN(), env::setTritonAttentionBlockN);
        remember(env.tritonMaxSubsegmentOps(), env::setTritonMaxSubsegmentOps);
        remember(env.tritonMaxSubsegmentSections(), env::setTritonMaxSubsegmentSections);
        remember(env.tritonBuildThreads(), env::setTritonBuildThreads);
        remember(env.tritonFuseIdentityShapes(), env::setTritonFuseIdentityShapes);
        remember(env.tritonFuseCastChains(), env::setTritonFuseCastChains);
        remember(env.tritonSpecializePermuteSeq1(), env::setTritonSpecializePermuteSeq1);
        remember(env.tritonFuseAttentionNeighborhoods(), env::setTritonFuseAttentionNeighborhoods);
        remember(env.tritonFusedMatmul(), env::setTritonFusedMatmul);
        remember(env.tritonFusionScoring(), env::setTritonFusionScoring);
        remember(env.tritonFusionMinScore(), env::setTritonFusionMinScore);
        remember(env.tritonCacheEnabled(), env::setTritonCacheEnabled);
        remember(env.tritonAlwaysCompile(), env::setTritonAlwaysCompile);
        remember(env.tritonDisableLineInfo(), env::setTritonDisableLineInfo);
        remember(env.tritonKernelDump(), env::setTritonKernelDump);
        remember(env.tritonLogAllPatterns(), env::setTritonLogAllPatterns);
        if ("CUDA".equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend"))) {
            remember(env.cublasTf32Enabled(), env::setCublasTf32Enabled);
        }
        remember(env.tritonTf32Enabled(), env::setTritonTf32Enabled);
        DspDiagnostics.initialize();
        remember(Nd4j.getNativeOps().dspDiagGetEnabledMask(), DspDiagnostics::setCategories);
        remember(Nd4j.getNativeOps().dspDiagGetLevel(), DspDiagnostics::setLevel);
        String property = ND4JSystemProperties.VLM_BENCHMARK_DSP_EXECUTION_TIMING;
        String previous = System.getProperty(property);
        restores.add(() -> {
            if (previous == null) System.clearProperty(property);
            else System.setProperty(property, previous);
        });
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    private <T> void remember(T value, Consumer<T> setter) {
        restores.add(() -> setter.accept(value));
    }

    @AfterEach
    void cleanupGpuMemory() {
        try {
            // SameDiff.close frees native plan caches, capture workspaces and handles;
            // resetSession alone leaves plan-cache ownership alive (CompositeReplay harness).
            if (sd != null) sd.close();
        } finally {
            sd = null;
            try {
                Nd4j.getExecutioner().commit();
                for (INDArray array : callerArrays) array.close();
                callerArrays.clear();
                Nd4j.getWorkspaceManager().destroyAllWorkspacesForCurrentThread();
                for (int device = 0; device < Nd4j.getAffinityManager().getNumberOfDevices(); device++) {
                    Nd4j.getNativeOps().trimMemoryPool(device);
                }
            } finally {
                for (int i = restores.size() - 1; i >= 0; i--) restores.get(i).run();
                restores.clear();
            }
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("captureCases")
    @DisplayName("Legacy MATMUL captured kernels consume this replay's operand addresses")
    void testFreshOperandsAfterCapture(String configName, ShapeCase shape, DataType dtype,
                                      boolean transposeA, boolean transposeB, boolean epilogue) {
        String backendName = Nd4j.getExecutioner()
                .getEnvironmentInformation().getProperty("backend");
        boolean cuda = "CUDA".equalsIgnoreCase(backendName);
        boolean vulkan = "VULKAN".equalsIgnoreCase(backendName);
        String context = configName + "/" + shape + "/" + dtype + "/ta=" + transposeA
                + "/tb=" + transposeB + "/epilogue=" + epilogue;
        BenchmarkConfig config = configuration(configName, cuda);
        BenchmarkConfigApplier.apply(config);
        sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", dtype, shape.operand(true, transposeA));
        SDVariable b = sd.placeHolder("b", dtype, shape.operand(false, transposeB));
        SDVariable product = sd.mmul(epilogue ? "product" : "out", a, b, transposeA, transposeB, false);
        if (epilogue) product.add("out", sd.placeHolder("bias", dtype, shape.output()));
        Mmul mmul = (Mmul) sd.getOps().values().stream().map(op -> op.getOp())
                .filter(op -> op instanceof Mmul).findFirst().orElseThrow();
        assertEquals(Mmul.Arithmetic.LEGACY, mmul.arithmetic(), context + ": must exercise legacy MATMUL");
        assertEquals(1L, sd.getOps().values().stream().filter(op -> op.getOp() instanceof Mmul).count());
        GraphExecutionMode effective = BenchmarkConfigApplier.compileModel(sd, context, List.of("out"), config);
        GraphExecutionMode expectedMode = cuda ? GraphExecutionMode.TRITON
                : (vulkan ? GraphExecutionMode.VULKAN : GraphExecutionMode.AUTO);
        assertEquals(expectedMode, effective, context);

        Map<String, INDArray> inputs = inputs(shape, dtype, transposeA, transposeB, epilogue, 0);
        for (int step = 0; step < MAX_WARMUP; step++) {
            checkOutput(inputs, shape, dtype, transposeA, transposeB, epilogue, context + " warmup=" + step);
            DspHandle h = sd.dsp();
            if (h.isCompiled() && h.planPhase() == PlanPhase.REPLAYING.getNativeCode()
                    && (!cuda || h.totalGraphReplays() > 0)) break;
        }
        assertReplaying(context + " after warmup");
        DspHandle handle = sd.dsp();
        long plan = DspPlanAssertions.getPlanHandleForQuery(sd).address();
        int matmulSegment = cuda ? assertTritonMatmul(handle, epilogue, context) : -1;
        if (cuda) DspPlanAssertions.assertSegmentReplayCountAtLeast(sd, matmulSegment, 1, context);
        Map<String, Set<Long>> addresses = new LinkedHashMap<>();
        recordNewAddresses(inputs, addresses, cuda, context);
        int initialReplays = handle.totalGraphReplays();

        for (int replay = 1; replay <= DRIFT_REPLAYS; replay++) {
            // Rebind every operand to a freshly created Java wrapper, not assign()/dup() of an already-bound one.
            // Old arrays remain alive until AFTER the plan is closed in @AfterEach.
            inputs = inputs(shape, dtype, transposeA, transposeB, epilogue, replay);
            int before = handle.totalGraphReplays();
            int beforeMatmul = cuda ? handle.segmentReplayCount(matmulSegment) : 0;
            checkOutput(inputs, shape, dtype, transposeA, transposeB, epilogue,
                    context + " fresh replay=" + replay);
            recordNewAddresses(inputs, addresses, cuda, context + " replay=" + replay);
            assertEquals(plan, DspPlanAssertions.getPlanHandleForQuery(sd).address(),
                    context + ": same-shape drift must reuse the existing native plan");
            assertReplaying(context + " replay=" + replay);
            if (cuda) {
                assertEquals(matmulSegment, assertTritonMatmul(handle, epilogue, context));
                assertTrue(handle.totalGraphReplays() > before, context + ": must launch a captured graph");
                assertTrue(handle.segmentReplayCount(matmulSegment) > beforeMatmul,
                        context + ": MATMUL's own Triton segment must replay, not a neighboring add only");
            }
        }
        if (cuda) DspPlanAssertions.assertTotalGraphReplaysAtLeast(
                sd, initialReplays + DRIFT_REPLAYS, context);
    }

    private static BenchmarkConfig configuration(String name, boolean cuda) {
        BenchmarkConfig config = name.equals("OPTIMAL") ? BenchmarkConfig.optimal()
                : BenchmarkConfig.create("TRITON").tritonIncludeTypes("MATMUL")
                        .tritonCompileAll(true).tritonGraphCapture(true)
                        .tritonConsolidatedArgTable(true).tritonArgDirtyTracking(true)
                        .tritonSectionFusion(true).dspFreezeMergeSegments(true);
        if (cuda) {
            if (!Arrays.asList(config.getTritonIncludeTypes().split(",")).contains("MATMUL")) {
                config.tritonIncludeTypes(config.getTritonIncludeTypes() + ",MATMUL");
            }
        } else {
            // Explicit CPU control, NOT compileNativeDynamicShapePlan's Triton-unavailable fallback.
            config.tritonIncludeTypes("").executionMode(GraphExecutionMode.AUTO);
        }
        return config;
    }

    private Map<String, INDArray> inputs(ShapeCase shape, DataType dtype, boolean transposeA,
                                         boolean transposeB, boolean epilogue, int replay) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        inputs.put("a", fresh(shape.operand(true, transposeA), dtype, replay, 0));
        inputs.put("b", fresh(shape.operand(false, transposeB), dtype, replay, 1));
        if (epilogue) inputs.put("bias", fresh(shape.output(), dtype, replay, 2));
        return inputs;
    }

    private INDArray fresh(long[] shape, DataType dtype, int replay, int operand) {
        int length = Math.toIntExact(Arrays.stream(shape).reduce(1L, (a, b) -> a * b));
        double[] data = new double[length];
        for (int i = 0; i < length; i++) {
            data[i] = operand == 0 ? (1 + i % 2) * (replay + 1)
                    : operand == 1 ? 1 + (i + replay) % 3 : replay + 1;
        }
        INDArray array = Nd4j.create(data, shape, dtype);
        callerArrays.add(array);
        return array;
    }

    private void checkOutput(Map<String, INDArray> inputs, ShapeCase shape, DataType dtype,
                             boolean transposeA, boolean transposeB, boolean epilogue, String context) {
        // Eager Mmul's API accepts caller-owned output storage: allocate a NEW output
        // every time, poison it, and require complete writes. SameDiff.output / DspHandle.replay
        // expose no caller-output-map overload: their outputs are plan-owned. Do not fake
        // output rebinding by assigning a returned array or copying into unrelated storage.
        try (INDArray expected = Nd4j.createUninitialized(dtype, shape.output())) {
            expected.assign(-113);
            Nd4j.exec(new Mmul(inputs.get("a"), inputs.get("b"), expected, 1.0, 0.0,
                    MMulTranspose.builder().transposeA(transposeA).transposeB(transposeB).build()));
            if (epilogue) expected.addi(inputs.get("bias"));
            INDArray actual = sd.output(inputs, "out").get("out");
            assertNotNull(actual, context);
            assertEquals(dtype, actual.dataType(), context);
            assertArrayEquals(shape.output(), actual.shape(), context);
            try (INDArray expectedC = expected.dup('c'); INDArray actualC = actual.dup('c')) {
                assertArrayEquals(expectedC.data().asBytes(), actualC.data().asBytes(),
                        context + ": bit-exact eager native mmul parity");
            }
        }
    }

    private void assertReplaying(String context) {
        DspPlanAssertions.assertFullyReplaying(sd, context);
        DspPlanAssertions.assertNoCaptureFailures(sd, context);
        assertTrue(sd.dsp().pointersStable(), context + ": REPLAYING must guarantee POINTERS_STABLE");
    }

    private static int assertTritonMatmul(DspHandle handle, boolean epilogue, String context) {
        LaneUnderTest.TRITON.assertEmittedInLane(handle, "matmul", null, context);
        if (epilogue) LaneUnderTest.TRITON.assertEmittedInLane(handle, "add", null, context);
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            String audit = handle.segmentCompilationAudit(i);
            if (backend != null && backend.contains("Triton") && audit != null
                    && audit.contains("\"opName\":\"matmul\",\"wasCompiled\":true")) {
                if (epilogue) assertTrue(audit.contains("\"opName\":\"add\",\"wasCompiled\":true"),
                        context + ": mixed case must compile MATMUL and its add in the SAME segment: " + audit);
                return i;
            }
        }
        fail(context + ": the matmul slot itself must be emitted in a Triton-tagged segment");
        return -1;
    }

    private static void recordNewAddresses(Map<String, INDArray> inputs, Map<String, Set<Long>> seen,
                                           boolean cuda, String context) {
        inputs.forEach((name, array) -> {
            Pointer pointer = cuda
                    ? Nd4j.getNativeOps().getOpaqueNDArraySpecialBuffer(array.getOrCreateOpaqueNDArray())
                    : Nd4j.getNativeOps().getOpaqueNDArrayBuffer(array.getOrCreateOpaqueNDArray());
            assertNotNull(pointer, context + ": " + name + " buffer");
            assertNotEquals(0L, pointer.address(), context + ": " + name + " allocation");
            assertTrue(seen.computeIfAbsent(name, ignored -> new HashSet<>()).add(pointer.address()),
                    context + ": " + name + " must really use a new " + (cuda ? "device" : "host") + " address");
        });
    }
}
