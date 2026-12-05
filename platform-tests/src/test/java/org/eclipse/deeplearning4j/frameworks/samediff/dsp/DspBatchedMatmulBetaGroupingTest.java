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
import org.junit.jupiter.api.Test;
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
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@code detectBatchedGemmGroups}
 * ({@code NativeDynamicShapePlan_batchgemm.cu}) must not exclude any matmul slot with beta != 0
 * from batched-cuBLAS grouping by hardcoding {@code beta=0.0} (and,
 * independently, {@code alpha=1.0}) for every member. Grouping is by the exact bit pattern of
 * {@code (alpha, beta)} instead of shape/dtype/layout alone ({@code BatchedMatmulSig} carries both
 * fields, compared via {@code sameDoubleBits}, never {@code ==}, so a signed-zero or NaN beta is
 * never incorrectly merged with or split from a numerically-equal-but-differently-signed/typed
 * peer), and the three cuBLAS call sites ({@code cublasDgemmBatched}, {@code cublasSgemmBatched},
 * {@code cublasGemmBatchedEx}) pass the group's own {@code alpha}/{@code beta}, not a
 * hardcoded {@code 1.0}/{@code 0.0}. Correctness rests on the same DSP pre-zero guarantee
 * every matmul-beta slot relies on: DSP clears {@code OP_TRAIT_FULLY_WRITING} for
 * any matmul slot whose beta != 0, so every group member's output buffer is freshly zeroed before
 * the grouped call runs, making cuBLAS's own {@code beta * C} against that buffer reproduce
 * {@code beta * 0.0} exactly, bit for bit, with no extra kernel.
 *
 * <p>This test builds one SameDiff graph with four independent, same-shape, same-dtype,
 * non-transposed {@code matmul} branches (disjoint placeholders, no data dependency between them,
 * so none of them is a candidate for anything but batched-GEMM grouping) split into two distinct
 * {@code (alpha, beta)} pairs, two branches each -- deliberately not four-of-the-same, so a
 * regression that silently merges or splits on alpha/beta incorrectly is observable as the wrong
 * group count or the wrong per-group member count, not just a wrong numeric result that a loose
 * tolerance could hide. {@link GraphExecutionMode#CUDA_GRAPHS} is forced (not {@code AUTO} or
 * {@code TRITON}): {@code detectBatchedGemmGroups} only considers matmul slots that remain
 * natively dispatched, and forcing CUDA graph capture/replay directly exercises the
 * warmup -&gt; freeze (capture) -&gt; replay lifecycle this fix must stay correct and capture-safe
 * across, with no synchronous CUDA API anywhere in that path. The group composition is read from
 * {@code DspDiagnostics}' own EXECUTE-category plan report (the {@code detectBatchedGemmGroups}/
 * {@code batched GEMM group} lines the native code already emits -- never a newly invented
 * mechanism), and every one of the four outputs is checked against a native helpers-off eager
 * reference (fresh zero output buffer, per {@code DspMatmulBetaOutputParityTest}'s own convention)
 * to within the rounding of the K-term dot product ({@link MatmulRoundingBound}) across
 * {@link #EXECUTIONS} replays with fresh input VALUES (never fresh shapes) each time. The check is
 * not bit-for-bit: the first execution runs each matmul on its own and matches eager exactly, and
 * the grouped call that replaces it from the second execution on is a different kernel whose sum
 * differs in the last bits (1 ULP in FLOAT, 8 ULP in DOUBLE on the first grouped execution of this
 * graph). CUDA backend only: batched-cuBLAS grouping has no CPU/native-backend equivalent.
 */
@DisplayName("DSP batched-cuBLAS grouping keys on (alpha, beta), not shape/dtype/layout alone")
class DspBatchedMatmulBetaGroupingTest {

    private static final int BRANCHES = 4;
    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    /** >= 6 per the regression ask; comfortably covers warmup, freeze (capture), and several
     *  replays on the same frozen plan. */
    private static final int EXECUTIONS = 8;

    /** Branches 0,1 share this (alpha, beta); branches 2,3 share the other -- two distinct pairs,
     *  two members each, so the expected grouping is exactly {2, 2}, never {4}, {3,1} or {1,1,1,1}. */
    private static final double[] ALPHAS = {1.5, -0.5};
    private static final double[] BETAS = {0.5, 2.0};

    private boolean previousHelpers;
    private boolean previousDsp;
    private int previousDiagMask;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        DspDiagnostics.initialize();
        previousDiagMask = Nd4j.getNativeOps().dspDiagGetEnabledMask();
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        try {
            DspDiagnostics.setCategories(previousDiagMask);
        } catch (Throwable ignored) {
            // best-effort restore; never fail teardown on a diagnostics plumbing issue
        }
    }

    @Test
    @DisplayName("4 matmuls, 2 distinct (alpha,beta) pairs -> 2 batched-GEMM groups, equal to eager within "
            + "GEMM rounding across warmup -> freeze -> replay")
    void twoAlphaBetaPairsFormTwoGroups() {
        assertTwoGroupsMatchEager(DataType.FLOAT);
    }

    /**
     * The same graph in DOUBLE. CUTLASS takes no DOUBLE GEMM
     * ({@code CutlassGemmHelper::shouldUseCutlass}), so the per-slot matmul is cuBLAS here, while a
     * FLOAT per-slot matmul of this shape runs the CUTLASS kernel.
     */
    @Test
    @DisplayName("4 DOUBLE matmuls, 2 distinct (alpha,beta) pairs -> 2 batched-GEMM groups, equal to eager "
            + "within GEMM rounding across warmup -> freeze -> replay")
    void twoAlphaBetaPairsFormTwoGroupsInDouble() {
        assertTwoGroupsMatchEager(DataType.DOUBLE);
    }

    private void assertTwoGroupsMatchEager(DataType dataType) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA,
                "batched-cuBLAS grouping is CUDA-only");

        long[] xShape = {M, K};
        long[] yShape = {K, N};
        long[] outShape = {M, N};
        double[] alphaOf = {ALPHAS[0], ALPHAS[0], ALPHAS[1], ALPHAS[1]};
        double[] betaOf = {BETAS[0], BETAS[0], BETAS[1], BETAS[1]};
        String[] outNames = {"out0", "out1", "out2", "out3"};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.enableCategories(DspDiagnostics.EXECUTE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        try (SameDiff sd = SameDiff.create()) {
            SDVariable[] x = new SDVariable[BRANCHES];
            SDVariable[] y = new SDVariable[BRANCHES];
            for (int b = 0; b < BRANCHES; b++) {
                x[b] = sd.placeHolder("x" + b, dataType, xShape);
                y[b] = sd.placeHolder("y" + b, dataType, yShape);
                new Mmul(sd, x[b], y[b], alphaOf[b], betaOf[b], false, false)
                        .outputVariable().rename(outNames[b]);
            }
            sd.setOutputs(outNames);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);

            Nd4j.getRandom().setSeed(90210L);
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray[] xVal = new INDArray[BRANCHES];
                INDArray[] yVal = new INDArray[BRANCHES];
                for (int b = 0; b < BRANCHES; b++) {
                    xVal[b] = Nd4j.rand(dataType, xShape).subi(0.5);
                    yVal[b] = Nd4j.rand(dataType, yShape).subi(0.5);
                    inputs.put("x" + b, xVal[b]);
                    inputs.put("y" + b, yVal[b]);
                }

                Map<String, INDArray> actual = sd.output(inputs, outNames);

                for (int b = 0; b < BRANCHES; b++) {
                    INDArray expected = eagerMatmulReference(xVal[b], yVal[b], alphaOf[b], betaOf[b], outShape);
                    INDArray actualB = actual.get(outNames[b]);
                    assertEquals(expected.dataType(), actualB.dataType(),
                            "branch " + b + " iteration " + iteration + ": dtype");
                    assertArrayEquals(outShape, actualB.shape(),
                            "branch " + b + " iteration " + iteration + ": shape");
                    MatmulRoundingBound.assertWithin(expected, actualB,
                            MatmulRoundingBound.of(xVal[b], yVal[b], alphaOf[b]),
                            "branch " + b + " (alpha=" + alphaOf[b] + " beta=" + betaOf[b]
                                    + ") iteration " + iteration);
                }
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                    "DspBatchedMatmulBetaGroupingTest.twoAlphaBetaPairsFormTwoGroups");

            String report = DspDiagnostics.getJsonReport();
            assertGroupedIntoTwoByAlphaBeta(report);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * A K == 1, beta == 0 matmul is an outer product. Plain CUDA matmul routes it to {@code usualGemm}
     * ({@code helpers/cuda/MmulHelper.cu}, {@code K == 1 && beta == 0.0 && alpha != 0.0}), whose sum is
     * seeded with +0, so a (+0)(-0) product stores +0; a vendor K == 1 shortcut stores the raw product,
     * -0. Two independent same-signature [M,1]x[1,N] branches are batched-GEMM grouping candidates, so a
     * grouped call must store exactly the bits plain matmul stores, element for element, on every
     * execution from warmup through replay. Whether the plan grouped them is logged, not asserted: the
     * contract is the value, grouped or not.
     */
    @Test
    @DisplayName("K == 1, beta == 0 matmuls keep plain matmul's +0 bits whether or not they are grouped")
    void outerProductMatmulsKeepPlainSignedZeros() {
        assertOuterProductBitsMatchEager(DataType.FLOAT);
        assertOuterProductBitsMatchEager(DataType.DOUBLE);
    }

    private void assertOuterProductBitsMatchEager(DataType dataType) {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA,
                "batched-cuBLAS grouping is CUDA-only");
        final int branches = 2;
        long[] xShape = {M, 1};
        long[] yShape = {1, N};
        long[] outShape = {M, N};
        String[] outNames = {"outer0", "outer1"};
        // every (+-0) x (+-0) sign pair, plus finite values, so the outer product holds -0, +0 and
        // nonzero entries
        double[] xCycle = {0.0, -0.0, 1.5, -2.0};
        double[] yCycle = {-0.0, 0.0, 3.0, -1.0, -0.0, 0.5};

        InferenceSession.setDynamicShapePlanEnabled(true);
        DspDiagnostics.enableCategories(DspDiagnostics.EXECUTE);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
        DspDiagnostics.clear();

        try (SameDiff sd = SameDiff.create()) {
            for (int b = 0; b < branches; b++) {
                SDVariable x = sd.placeHolder("ox" + b, dataType, xShape);
                SDVariable y = sd.placeHolder("oy" + b, dataType, yShape);
                new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable().rename(outNames[b]);
            }
            sd.setOutputs(outNames);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.CUDA_GRAPHS);

            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                INDArray[] xVal = new INDArray[branches];
                INDArray[] yVal = new INDArray[branches];
                for (int b = 0; b < branches; b++) {
                    double[] xs = new double[M];
                    for (int i = 0; i < M; i++) xs[i] = xCycle[(i + b + iteration) % xCycle.length];
                    double[] ys = new double[N];
                    for (int j = 0; j < N; j++) ys[j] = yCycle[(j + b) % yCycle.length];
                    xVal[b] = Nd4j.create(xs, xShape, dataType);
                    yVal[b] = Nd4j.create(ys, yShape, dataType);
                    inputs.put("ox" + b, xVal[b]);
                    inputs.put("oy" + b, yVal[b]);
                }

                Map<String, INDArray> actual = sd.output(inputs, outNames);

                for (int b = 0; b < branches; b++) {
                    INDArray expected = eagerMatmulReference(xVal[b], yVal[b], 1.0, 0.0, outShape);
                    assertSameBits(expected, actual.get(outNames[b]),
                            dataType + " branch " + b + " iteration " + iteration);
                }
            }

            String report = DspDiagnostics.getJsonReport();
            Matcher found = Pattern.compile("detectBatchedGemmGroups: found (\\d+) groups").matcher(
                    report == null ? "" : report);
            int groups = -1;
            while (found.find()) groups = Integer.parseInt(found.group(1));
            System.out.println("outerProductMatmulsKeepPlainSignedZeros " + dataType
                    + ": detectBatchedGemmGroups last reported " + groups + " group(s)");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** Raw-bit equality: a +0 / -0 difference is a different value here, never within rounding. */
    private static void assertSameBits(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (expected.dataType() == DataType.DOUBLE) {
            double[] e = expected.dup().data().asDouble();
            double[] a = actual.dup().data().asDouble();
            for (int i = 0; i < e.length; i++)
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                        context + ": element " + i + " plain " + e[i] + " vs DSP " + a[i]);
        } else {
            float[] e = expected.dup().data().asFloat();
            float[] a = actual.dup().data().asFloat();
            for (int i = 0; i < e.length; i++)
                assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                        context + ": element " + i + " plain " + e[i] + " vs DSP " + a[i]);
        }
    }

    /**
     * Asserts {@code detectBatchedGemmGroups} (EXECUTE category, {@code NativeDynamicShapePlan_batchgemm.cu})
     * reported exactly 2 groups from this plan, and that the per-group member counts are {2, 2} --
     * not just "2 groups" (which a {3,1} or some other mis-partition would also technically satisfy).
     */
    private static void assertGroupedIntoTwoByAlphaBeta(String report) {
        assertTrue(report != null && !report.isEmpty(),
                "no DSP diagnostics report was captured -- EXECUTE category never fired. Is "
                        + "detectBatchedGemmGroups still reachable from this plan's native dispatch path?");

        Pattern foundPattern = Pattern.compile("detectBatchedGemmGroups: found (\\d+) groups from (\\d+) segments");
        Matcher foundMatcher = foundPattern.matcher(report);
        int lastFoundGroups = -1;
        boolean sawDetection = false;
        while (foundMatcher.find()) {
            sawDetection = true;
            lastFoundGroups = Integer.parseInt(foundMatcher.group(1));
        }
        assertTrue(sawDetection, "never saw a \"detectBatchedGemmGroups: found N groups\" diagnostic line. "
                + "Full report:\n" + report);
        assertEquals(2, lastFoundGroups,
                "detectBatchedGemmGroups must form exactly 2 groups (one per distinct (alpha,beta) pair) "
                        + "from 4 matmuls across 2 pairs, found " + lastFoundGroups + ". Full report:\n" + report);

        Pattern groupLinePattern = Pattern.compile("batched GEMM group (\\d+): (\\d+) matmuls, slots");
        Matcher groupLineMatcher = groupLinePattern.matcher(report);
        List<Integer> memberCounts = new ArrayList<>();
        while (groupLineMatcher.find()) {
            memberCounts.add(Integer.parseInt(groupLineMatcher.group(2)));
        }
        assertEquals(2, memberCounts.size(),
                "expected exactly 2 \"batched GEMM group\" diagnostic lines, found " + memberCounts.size()
                        + ". Full report:\n" + report);
        memberCounts.sort(Integer::compareTo);
        assertEquals(Arrays.asList(2, 2), memberCounts,
                "expected both batched-GEMM groups to have exactly 2 members (one per (alpha,beta) pair), "
                        + "got " + memberCounts + ". Full report:\n" + report);
    }

    /**
     * The native helpers-off eager reference for one matmul branch: {@code alpha*(x.y) + beta*0}, via
     * the INDArray-based {@link Mmul} overload that takes an explicit, freshly zeroed output array --
     * the same contract {@code DspMatmulBetaOutputParityTest} uses for the single-slot (non-grouped)
     * case.
     */
    private static INDArray eagerMatmulReference(INDArray x, INDArray y, double alpha, double beta,
                                                  long[] outShape) {
        INDArray z = Nd4j.zeros(x.dataType(), outShape);
        MMulTranspose mt = MMulTranspose.builder()
                .transposeA(false)
                .transposeB(false)
                .transposeResult(false)
                .build();
        Mmul op = new Mmul(x, y, z, alpha, beta, mt);
        INDArray[] result = Nd4j.exec(op);
        return result[0].dup();
    }
}
