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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Backend-agnostic counterpart of {@code DspBatchedMatmulBetaGroupingTest} (no
 * {@code assumeTrue} on a CUDA executioner -- backend selection is a Maven/build concern, via
 * {@code -Dbackend.artifactId}, not a test-source concern): two independent, same-shape,
 * same-dtype, non-transposed {@code matmul} branches with disjoint placeholders must collapse into
 * exactly one batched-GEMM group of two members, and every output must match a native
 * helpers-off-or-on eager reference computed by {@code Nd4j.exec(new Mmul(...))} outside the DSP
 * graph entirely (same convention as {@code DspBatchedMatmulBetaGroupingTest}/
 * {@code DspMatmulBetaOutputParityTest}) to within the rounding of the K-term dot product
 * ({@link MatmulRoundingBound}). The plan may run a matmul through a different kernel than the
 * eager call does: the grouped call on CUDA, or a graph backend that lowers the matmul.
 *
 * <p>Detection/reconciliation ({@code NativeDynamicShapePlan_batchgemm_common.cpp}) is shared by
 * every backend that compiles it -- CPU, CUDA, TPU, and Vulkan; execution
 * ({@code executeBatchedGemmGroup}) is backend-specific: CUDA issues one
 * {@code cublasGemmBatchedEx} call ({@code NativeDynamicShapePlan_batchgemm.cu}); CPU/TPU and
 * Vulkan both instead reuse each group member's own per-slot op dispatch in a tight loop --
 * CPU/TPU via {@code slot.ident.op->execute()} ({@code NativeDynamicShapePlan_cuda_stubs.cpp}),
 * Vulkan via {@code platformExecuteSlot()} ({@code graph/vulkan/NativeDynamicShapePlan.cpp}), the
 * same entry point Vulkan's own {@code SelectedBackend::SLOT_BY_SLOT} backend already uses, which
 * additionally loans this plan's {@code GraphCompilationPolicy} to the {@code Context} so a
 * precompiled-only plan still cannot lower an on-demand MLIR kernel outside its artifact policy.
 * CPU/TPU reuse their own per-slot dispatch <em>precisely because</em>
 * the per-slot CPU reference is not one fixed kernel across dtypes: oneDNN's own
 * {@code PLATFORM_CHECK(matmul, ENGINE_ONEDNN)} (platform/mkldnn/matmul.cpp) only takes FLOAT32
 * unconditionally and BFLOAT16/HALF when the running CPU's ISA admits it, so DOUBLE and
 * under-ISA'd BFLOAT16/HALF fall through to the generic {@code MmulHelper::mmulMxM} path -- a
 * runtime, per-dtype, per-machine choice that only reusing {@code slot.ident.op->execute()} can
 * reproduce exactly. The {@code helpersAllowed=true/false} axis below exists to exercise both
 * sides of that fork on whatever machine runs the suite: {@code allowHelpers(true)} lets
 * PLATFORM_CHECK admit the oneDNN path when the dtype/ISA qualify, {@code allowHelpers(false)}
 * forces the generic path unconditionally for every dtype. The flag is set once per case, before
 * both the eager reference and the DSP graph run, so both are guaranteed to land on the same
 * kernel regardless of which one the host CPU happens to pick.
 *
 * <p>{@code setDspNativeAutoCompileEnabled(false)} keeps the plan on the native per-slot/
 * functional-replay dispatch path where the batched-GEMM check lives, instead of letting a
 * whole-segment compiled backend (OneDNN graph/OpenVINO) claim the segment and skip it entirely --
 * this is test isolation of which dispatch path runs, not a forced {@code GraphExecutionMode};
 * {@link GraphExecutionMode#AUTO} is left to manage its own warmup/freeze/replay lifecycle.
 *
 * <p>{@code nd4j-vulkan} runs this test unchanged: {@code platformDetectAndPrepareBatchedGemm}
 * (graph/vulkan/NativeDynamicShapePlan.cpp) reads {@code nd4j.dsp.batchedGemm}
 * ({@code ND4JSystemProperties.DSP_BATCHED_GEMM}) via {@code Environment.dspBatchedGemm()}, the
 * same property every other backend gates on, and {@code detectBatchedGemmGroups} is the same
 * shared, platform-independent implementation CPU/CUDA/TPU compile
 * ({@code NativeDynamicShapePlan_batchgemm_common.cpp}) -- Vulkan no longer carries its own copy.
 */
@DisplayName("Batched-GEMM: 2 independent same-shape matmuls group and replay within GEMM rounding")
class DspCpuBatchedGemmParityTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    private static final int BRANCHES = 2;
    /** Comfortably covers warmup, shape freeze, and several replays on the frozen plan. */
    private static final int EXECUTIONS = 8;

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.initialize();
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /**
     * One (dtype, helpersAllowed) combination. {@link #toString()} drives the
     * {@code @ParameterizedTest} display name, so any single combination can be targeted directly,
     * e.g. {@code -Dtest=DspCpuBatchedGemmParityTest#twoIndependentMatmulsFormOneGroup*} plus the
     * exact display name, per AGENTS.md's parameterized-method wildcard rule.
     */
    static final class Case {
        final DataType dtype;
        final boolean helpersAllowed;

        Case(DataType dtype, boolean helpersAllowed) {
            this.dtype = dtype;
            this.helpersAllowed = helpersAllowed;
        }

        @Override
        public String toString() {
            return "dtype=" + dtype + ",helpersAllowed=" + helpersAllowed;
        }
    }

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF}) {
            for (boolean helpers : new boolean[]{true, false}) {
                Case c = new Case(dtype, helpers);
                out.add(Arguments.of(Named.of(c.toString(), c)));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    @DisplayName("2 independent same-shape matmuls -> 1 batched group, within GEMM rounding of eager")
    void twoIndependentMatmulsFormOneGroup(Case c) {
        // Set once per case, before BOTH the eager reference and the DSP graph run below, so both
        // see the same helper setting -- see the class javadoc.
        Nd4j.getEnvironment().allowHelpers(c.helpersAllowed);

        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        String[] outNames = {"out0", "out1"};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diag = DspDiagnostics.scope(DspDiagnostics.EXECUTE)) {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable[] x = new SDVariable[BRANCHES];
                SDVariable[] y = new SDVariable[BRANCHES];
                for (int b = 0; b < BRANCHES; b++) {
                    x[b] = sd.placeHolder("x" + b, c.dtype, xShape);
                    y[b] = sd.placeHolder("y" + b, c.dtype, yShape);
                    new Mmul(sd, x[b], y[b], 1.0, 0.0, false, false)
                            .outputVariable().rename(outNames[b]);
                }
                sd.setOutputs(outNames);
                sd.setDspAutoCompileEnabled(true);
                // Keep execution on the native per-slot/functional-replay path (where the
                // batched-GEMM check lives) rather than letting a whole-segment compiled backend
                // claim it.
                sd.setDspNativeAutoCompileEnabled(false);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

                Nd4j.getRandom().setSeed(246813579L);
                for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                    Map<String, INDArray> inputs = new LinkedHashMap<>();
                    INDArray[] xVal = new INDArray[BRANCHES];
                    INDArray[] yVal = new INDArray[BRANCHES];
                    for (int b = 0; b < BRANCHES; b++) {
                        xVal[b] = randOf(c.dtype, xShape);
                        yVal[b] = randOf(c.dtype, yShape);
                        inputs.put("x" + b, xVal[b]);
                        inputs.put("y" + b, yVal[b]);
                    }

                    Map<String, INDArray> actual = sd.output(inputs, outNames);

                    for (int b = 0; b < BRANCHES; b++) {
                        INDArray expected = eagerMatmulReference(xVal[b], yVal[b], c.dtype, outShape);
                        INDArray actualB = actual.get(outNames[b]);
                        assertEquals(expected.dataType(), actualB.dataType(),
                                c + " branch " + b + " iteration " + iteration + ": dtype");
                        assertArrayEquals(outShape, actualB.shape(),
                                c + " branch " + b + " iteration " + iteration + ": shape");
                        MatmulRoundingBound.assertWithin(expected, actualB,
                                MatmulRoundingBound.of(xVal[b], yVal[b], 1.0),
                                c + " branch " + b + " iteration " + iteration + " (helpers-"
                                        + (c.helpersAllowed ? "on" : "off") + " eager reference)");
                    }
                }

                DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                        "DspCpuBatchedGemmParityTest.twoIndependentMatmulsFormOneGroup[" + c + "]");

                String report = DspDiagnostics.getJsonReport();
                assertGroupedIntoOne(report, c);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    /**
     * A matmul bound with beta != 0 reads its own output: z = x.y + beta * z. DSP zeroes that
     * output before every execute, so the result is x.y, the same as the beta = 0 reference.
     * Here the two grouped products feed an add, which makes their outputs intermediates the plan
     * keeps from one execute to the next: a group that runs its members without that prezero adds
     * each execute's product to the previous one. The add may be folded into its producer, so the
     * sum is compared within a rounding tolerance; a missed prezero is off by a whole product.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    @DisplayName("2 grouped output-reading matmuls feeding an add start from a zeroed output on every execute")
    void groupedOutputReadingMatmulsStartFromZero(Case c) {
        Nd4j.getEnvironment().allowHelpers(c.helpersAllowed);

        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        double outputReadingBeta = 1.0;
        double tolerance = c.dtype == DataType.HALF ? 2e-2 : 1e-4;

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.clear();
        try (DspDiagnostics.Scope diag = DspDiagnostics.scope(DspDiagnostics.EXECUTE)) {
            try (SameDiff sd = SameDiff.create()) {
                SDVariable[] product = new SDVariable[BRANCHES];
                for (int b = 0; b < BRANCHES; b++) {
                    SDVariable x = sd.placeHolder("x" + b, c.dtype, xShape);
                    SDVariable y = sd.placeHolder("y" + b, c.dtype, yShape);
                    product[b] = new Mmul(sd, x, y, 1.0, outputReadingBeta, false, false)
                            .outputVariable().rename("product" + b);
                }
                product[0].add("sum", product[1]);
                sd.setOutputs("sum");
                sd.setDspAutoCompileEnabled(true);
                // Same dispatch-path isolation as twoIndependentMatmulsFormOneGroup.
                sd.setDspNativeAutoCompileEnabled(false);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

                Nd4j.getRandom().setSeed(135792468L);
                for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                    Map<String, INDArray> inputs = new LinkedHashMap<>();
                    INDArray expected = Nd4j.zeros(c.dtype, outShape);
                    for (int b = 0; b < BRANCHES; b++) {
                        INDArray xVal = randOf(c.dtype, xShape);
                        INDArray yVal = randOf(c.dtype, yShape);
                        inputs.put("x" + b, xVal);
                        inputs.put("y" + b, yVal);
                        expected.addi(eagerMatmulReference(xVal, yVal, c.dtype, outShape));
                    }

                    INDArray actual = sd.output(inputs, "sum").get("sum");

                    assertEquals(expected.dataType(), actual.dataType(), c + " iteration " + iteration + ": dtype");
                    assertArrayEquals(outShape, actual.shape(), c + " iteration " + iteration + ": shape");
                    assertArrayEquals(expected.dup().data().asDouble(), actual.dup().data().asDouble(), tolerance,
                            c + " iteration " + iteration + ": the grouped products did not start from a "
                                    + "zeroed output. expected=" + expected + " actual=" + actual);
                }

                DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                        "DspCpuBatchedGemmParityTest.groupedOutputReadingMatmulsStartFromZero[" + c + "]");

                assertGroupedIntoOne(DspDiagnostics.getJsonReport(), c);
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            }
        }
    }

    /**
     * Asserts {@code detectBatchedGemmGroups} (EXECUTE category;
     * {@code NativeDynamicShapePlan_batchgemm_common.cpp} on every backend that compiles it)
     * reported exactly 1 group with exactly 2 members from this plan -- proving the group was
     * actually detected and dispatched through {@code executeBatchedGemmGroup}, not merely that
     * the two branches happened to produce correct values via some other path (e.g. a
     * whole-segment compiled backend).
     */
    private static void assertGroupedIntoOne(String report, Case c) {
        assertTrue(report != null && !report.isEmpty(),
                c + ": no DSP diagnostics report was captured -- EXECUTE category never fired. Is "
                        + "detectBatchedGemmGroups still reachable from this plan's native dispatch "
                        + "path?");

        Pattern foundPattern = Pattern.compile("detectBatchedGemmGroups: found (\\d+) groups from (\\d+) segments");
        Matcher foundMatcher = foundPattern.matcher(report);
        int lastFoundGroups = -1;
        boolean sawDetection = false;
        while (foundMatcher.find()) {
            sawDetection = true;
            lastFoundGroups = Integer.parseInt(foundMatcher.group(1));
        }
        assertTrue(sawDetection, c + ": never saw a \"detectBatchedGemmGroups: found N groups\" "
                + "diagnostic line. Full report:\n" + report);
        assertEquals(1, lastFoundGroups,
                c + ": detectBatchedGemmGroups must form exactly 1 group from 2 independent "
                        + "same-shape matmuls, found " + lastFoundGroups + ". Full report:\n" + report);

        Pattern groupLinePattern = Pattern.compile("batched GEMM group (\\d+): (\\d+) matmuls, slots");
        Matcher groupLineMatcher = groupLinePattern.matcher(report);
        int lastMemberCount = -1;
        while (groupLineMatcher.find()) {
            lastMemberCount = Integer.parseInt(groupLineMatcher.group(2));
        }
        assertEquals(2, lastMemberCount,
                c + ": expected the single batched-GEMM group to have exactly 2 members, got "
                        + lastMemberCount + ". Full report:\n" + report);
    }

    private static INDArray randOf(DataType dtype, long[] shape) {
        if (dtype == DataType.DOUBLE) {
            return Nd4j.rand(DataType.DOUBLE, shape).subi(0.5);
        }
        // FLOAT and HALF: generate in FLOAT then narrow. FLOAT32 -> FLOAT16 narrowing is exact for
        // well-scaled random values in [-0.5, 0.5], and is the same narrowing the DSP placeholder
        // staging path itself performs when the graph's declared dtype is HALF.
        INDArray f = Nd4j.rand(DataType.FLOAT, shape).subi(0.5);
        return dtype == DataType.HALF ? f.castTo(DataType.HALF) : f;
    }

    /**
     * The native eager reference for one matmul branch: {@code 1.0*(x.y) + 0.0*0}, via the
     * INDArray-based {@link Mmul} overload that takes an explicit, freshly zeroed output array --
     * the same contract {@code DspMatmulBetaOutputParityTest}/{@code DspBatchedMatmulBetaGroupingTest}
     * use, run completely outside the DSP graph (so it cannot share any batched-GEMM state with the
     * plan under test). {@code Nd4j.getEnvironment().allowHelpers(...)} was already set by the
     * caller for this case, so this reference and the DSP graph above are guaranteed to dispatch
     * through the same oneDNN-or-generic path.
     */
    private static INDArray eagerMatmulReference(INDArray x, INDArray y, DataType dtype, long[] outShape) {
        INDArray z = Nd4j.zeros(dtype, outShape);
        MMulTranspose mt = MMulTranspose.builder()
                .transposeA(false)
                .transposeB(false)
                .transposeResult(false)
                .build();
        Mmul op = new Mmul(x, y, z, 1.0, 0.0, mt);
        INDArray[] result = Nd4j.exec(op);
        return result[0].dup();
    }
}
