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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.custom.BatchMmul;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * matmul (and batched_gemm) with beta != 0 read their own output buffer's prior contents
 * ({@code z = alpha*(x.y) + beta*z}, {@code generic/blas/matmul.cpp} /
 * {@code generic/blas/batched_gemm.cpp}). Per ADR-0131 ("Framework-allocated op outputs are
 * dense"), eager SameDiff execution always hands such an op a freshly allocated, zeroed output
 * buffer -- on every single call -- so native helpers-off eager execution always computes
 * {@code alpha*(x.y) + beta*0}, never {@code beta*(something stale or previously computed)}.
 *
 * <p>matmul's op descriptor must not declare {@code OP_TRAIT_FULLY_WRITING}
 * unconditionally ({@code matmul.cpp}'s {@code DECLARE_TYPES}): a DSP slot with beta != 0 must be
 * zeroed by {@code needsZeroedOutput()}, not accumulate beta against whatever its
 * output buffer held across warmup/freeze/replay -- stale data from a previous replay, or
 * uninitialized garbage. "Does this slot read its output" resolves per slot, from the
 * op's actual bound arguments (the KernelSpec GEMM row's beta, {@code tArgs[1]}), never from the
 * op name -- see {@code matmulReadsOutputBuffer} in {@code DspAnalysisUtils.h}, consulted at the
 * two sites that populate a slot's trait mask ({@code NativePlanCompiler.cpp},
 * {@code NativeDynamicShapePlan.cpp}). {@code batched_gemm} needs no such check beyond parity:
 * its own op body
 * already self-zeroes every output ({@code for (auto* c : vC) c->nullify();}) before reading
 * beta, inside the same captured/replayed op body, so it is covered here as a parity/regression
 * check rather than because it carries this risk.
 *
 * <p>This test runs each case through DSP's full warmup -&gt; freeze -&gt; replay lifecycle across
 * {@link #EXECUTIONS} executions, changing the input VALUES (not shapes) on every single
 * execution, and compares the DSP output to a native helpers-off eager reference computed fresh
 * (against a zero output buffer) on every single execution -- including for a non-finite beta,
 * which must poison the result with NaN exactly like native does, not be silently treated as a
 * no-op. {@link GraphExecutionMode#AUTO} is used deliberately instead of forcing a specific
 * backend: AUTO may place a lone GEMM on whichever compiled lane admits it (OpenVINO compiles a
 * lone MATMUL on CPU), whose own K-contraction sums in its own order. The comparison is therefore
 * ADR-0141's CONTRACT bound ({@link MatmulContractionBound}), exact on NaN and infinity. It keeps
 * full power against the bug this class guards: a stale {@code beta * z} is the size of an output
 * value, orders of magnitude past the bound. This class is backend-agnostic: it runs under
 * whichever single backend ({@code nd4j-native} or {@code nd4j-cuda-12.9}) is on the classpath,
 * with no device pinning and no backend-name branching.
 */
@DisplayName("DSP matmul/batched_gemm beta reads the output buffer identically to native eager, across replay")
class DspMatmulBetaOutputParityTest {

    private static final int M = 8;
    private static final int K = 16;
    private static final int N = 6;
    private static final int BATCH = 3;
    /** >= 6 per the regression ask; comfortably covers warmup, freeze, and several replays. */
    private static final int EXECUTIONS = 8;

    private static final double[] ALPHAS = {1.0, -0.5};
    /** Includes a non-finite beta: beta*0 must still poison the result with NaN, not be skipped. */
    private static final double[] BETAS = {0.5, -1.0, 2.0, Double.NaN};
    private static final boolean[] BOOLS = {false, true};
    /**
     * A negative beta makes native's beta term over a zeroed output exactly -0 (empty K:
     * {@code z *= beta}), so a reused output alternates -0/+0 across executions; the non-finite
     * betas must poison every execution identically.
     */
    private static final double[] REPLAY_HISTORY_BETAS = {-2.0, 0.5, 2.0, Double.NaN, Double.POSITIVE_INFINITY};

    private boolean previousHelpers;
    private boolean previousDsp;

    @BeforeEach
    void setUp() {
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        // Keep the native-eager reference and DSP's own gap/native execution on the exact same
        // code path on every backend -- consistent with the project's "oracle = native eager with
        // helpers OFF" convention (see OneDnnGraphMatmulArgumentsTest).
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    static Stream<Arguments> matmulCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (double alpha : ALPHAS) {
            for (double beta : BETAS) {
                for (boolean transposeX : BOOLS) {
                    for (boolean transposeY : BOOLS) {
                        cases.add(Arguments.of(alpha, beta, transposeX, transposeY));
                    }
                }
            }
        }
        return cases.build();
    }

    static Stream<Arguments> replayHistoryCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (long k : new long[]{K, 0}) {
            for (double alpha : ALPHAS) {
                for (double beta : REPLAY_HISTORY_BETAS) {
                    for (boolean intermediate : BOOLS) {
                        cases.add(Arguments.of(k, alpha, beta, intermediate));
                    }
                }
            }
        }
        return cases.build();
    }

    static Stream<Arguments> batchedGemmCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (double alpha : ALPHAS) {
            for (double beta : BETAS) {
                for (boolean transposeA : BOOLS) {
                    for (boolean transposeB : BOOLS) {
                        cases.add(Arguments.of(alpha, beta, transposeA, transposeB));
                    }
                }
            }
        }
        return cases.build();
    }

    @ParameterizedTest(name = "matmul alpha={0} beta={1} transposeX={2} transposeY={3}")
    @MethodSource("matmulCases")
    @DisplayName("matmul: DSP output across replay matches native eager (zero output buffer) within the CONTRACT bound")
    void matmulBetaMatchesEagerAcrossReplay(double alpha, double beta, boolean transposeX, boolean transposeY) {
        String ctx = String.format("matmul alpha=%s beta=%s transposeX=%s transposeY=%s",
                alpha, beta, transposeX, transposeY);
        long[] xShape = transposeX ? new long[]{K, M} : new long[]{M, K};
        long[] yShape = transposeY ? new long[]{N, K} : new long[]{K, N};
        long[] outShape = {M, N};

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, xShape);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, yShape);
            new Mmul(sd, x, y, alpha, beta, transposeX, transposeY).outputVariable().rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            Nd4j.getRandom().setSeed(seedFor(ctx));
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                INDArray xVal = Nd4j.rand(DataType.FLOAT, xShape).subi(0.5);
                INDArray yVal = Nd4j.rand(DataType.FLOAT, yShape).subi(0.5);
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", xVal);
                inputs.put("y", yVal);

                INDArray expected = nativeMatmulReference(xVal, yVal, alpha, beta, transposeX, transposeY, outShape);
                INDArray actual = sd.output(inputs, "out").get("out");

                assertEquals(expected.dataType(), actual.dataType(), ctx + " iteration " + iteration + ": dtype");
                assertArrayEquals(outShape, actual.shape(), ctx + " iteration " + iteration + ": shape");
                MatmulContractionBound.assertWithin(ctx + " iteration " + iteration
                                + ": DSP matmul vs the native helpers-off eager reference (zero output buffer)",
                        expected, actual,
                        MatmulContractionBound.bound(xVal, yVal, transposeX, transposeY, false, alpha,
                                MatmulContractionBound.FLOAT_UNIT_ROUNDOFF));
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);
        }
    }

    /**
     * An op result is a function of its inputs alone: a matmul with no caller-supplied output
     * reads beta against a zeroed output on every execution, as eager does, never against the
     * previous execution's result left in a plan-reused buffer. With {@code intermediate} the
     * product feeds a consumer, so its buffer is a plan slot reused across executions rather
     * than the graph output handed back to the caller. K = 0 is the empty contraction, where
     * native computes {@code z *= beta}: a negative beta gives -0 on a zeroed output and +0 on a
     * reused -0, so that case compares raw bits (NaN compares as NaN, whatever its payload).
     * The bug this guards: a slot whose beta-reading was decided before its float arguments were
     * bound stayed fully-writing, was never pre-zeroed, and computed
     * {@code z_n = alpha*(x_n.y_n) + beta*z_(n-1)} on every replay.
     */
    @ParameterizedTest(name = "matmul K={0} alpha={1} beta={2} intermediate={3}")
    @MethodSource("replayHistoryCases")
    @DisplayName("matmul: a plan-reused output never carries beta*z of a previous execution into the next")
    void matmulBetaReadsNoReplayHistory(long k, double alpha, double beta, boolean intermediate) {
        String ctx = String.format("matmul K=%d alpha=%s beta=%s intermediate=%s", k, alpha, beta, intermediate);
        long[] xShape = {M, k};
        long[] yShape = {k, N};
        long[] outShape = {M, N};

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, xShape);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, yShape);
            SDVariable product = new Mmul(sd, x, y, alpha, beta, false, false).outputVariable();
            if (intermediate) {
                SDVariable scale = sd.placeHolder("scale", DataType.FLOAT, outShape);
                product.mul(scale).rename("out");
            } else {
                product.rename("out");
            }
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            Nd4j.getRandom().setSeed(seedFor(ctx));
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                INDArray xVal = k == 0 ? Nd4j.create(DataType.FLOAT, xShape)
                        : Nd4j.rand(DataType.FLOAT, xShape).subi(0.5);
                INDArray yVal = k == 0 ? Nd4j.create(DataType.FLOAT, yShape)
                        : Nd4j.rand(DataType.FLOAT, yShape).subi(0.5);
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("x", xVal);
                inputs.put("y", yVal);
                INDArray expected = nativeMatmulReference(xVal, yVal, alpha, beta, false, false, outShape);
                if (intermediate) {
                    // Multiplying by one is exact and keeps -0 and NaN, so the reference stays native's product.
                    INDArray scaleVal = Nd4j.ones(DataType.FLOAT, outShape);
                    inputs.put("scale", scaleVal);
                    expected = expected.mul(scaleVal);
                }

                INDArray actual = sd.output(inputs, "out").get("out");

                String where = ctx + " iteration " + iteration;
                assertEquals(expected.dataType(), actual.dataType(), where + ": dtype");
                assertArrayEquals(outShape, actual.shape(), where + ": shape");
                if (k == 0) {
                    assertBitwiseEqual(where + ": DSP empty contraction vs native eager (zero output buffer)",
                            expected, actual);
                } else {
                    MatmulContractionBound.assertWithin(where
                                    + ": DSP matmul vs the native helpers-off eager reference (zero output buffer)",
                            expected, actual,
                            MatmulContractionBound.bound(xVal, yVal, false, false, false, alpha,
                                    MatmulContractionBound.FLOAT_UNIT_ROUNDOFF));
                }
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);
        }
    }

    /**
     * A caller-supplied output is an in/out operand: {@code z = alpha*(x.y) + beta*z} reads z's
     * current content, which no lane may fold to the +0 of a framework-allocated output. z is
     * nonzero here; {@link #nativeMatmulReference} passes zeros, which cannot tell a read of z
     * from a fold. The reference is built from independent ops: the beta-free product, scaled,
     * plus beta times z's content before the call.
     */
    @ParameterizedTest(name = "caller z alpha={0} beta={1} transposeX={2} transposeY={3}")
    @MethodSource("matmulCases")
    @DisplayName("matmul: beta reads a caller-supplied output's current content, never a folded zero")
    void matmulBetaReadsCallerSuppliedOutput(double alpha, double beta, boolean transposeX, boolean transposeY) {
        String ctx = String.format("caller z alpha=%s beta=%s transposeX=%s transposeY=%s",
                alpha, beta, transposeX, transposeY);
        long[] xShape = transposeX ? new long[]{K, M} : new long[]{M, K};
        long[] yShape = transposeY ? new long[]{N, K} : new long[]{K, N};
        long[] outShape = {M, N};

        Nd4j.getRandom().setSeed(seedFor(ctx));
        INDArray x = Nd4j.rand(DataType.FLOAT, xShape).subi(0.5);
        INDArray y = Nd4j.rand(DataType.FLOAT, yShape).subi(0.5);
        INDArray z = Nd4j.rand(DataType.FLOAT, outShape).subi(0.5);
        INDArray zBefore = z.dup();

        INDArray product = (transposeX ? x.transpose() : x).mmul(transposeY ? y.transpose() : y);
        INDArray expected = product.mul(Nd4j.scalar(DataType.FLOAT, alpha))
                .addi(zBefore.mul(Nd4j.scalar(DataType.FLOAT, beta)));

        MMulTranspose mt = MMulTranspose.builder()
                .transposeA(transposeX)
                .transposeB(transposeY)
                .transposeResult(false)
                .build();
        INDArray actual = Nd4j.exec(new Mmul(x, y, z, alpha, beta, mt))[0];

        assertEquals(DataType.FLOAT, actual.dataType(), ctx + ": dtype");
        assertArrayEquals(outShape, actual.shape(), ctx + ": shape");
        MatmulContractionBound.assertWithin(ctx + ": eager matmul over a caller-supplied output vs alpha*(x.y) + beta*z",
                expected, actual,
                MatmulContractionBound.bound(x, y, transposeX, transposeY, false, alpha,
                        MatmulContractionBound.FLOAT_UNIT_ROUNDOFF));
    }

    @ParameterizedTest(name = "batched_gemm alpha={0} beta={1} transposeA={2} transposeB={3}")
    @MethodSource("batchedGemmCases")
    @DisplayName("batched_gemm: DSP output across replay matches native eager (zero output buffer) within the CONTRACT bound")
    void batchedGemmBetaMatchesEagerAcrossReplay(double alpha, double beta, boolean transposeA, boolean transposeB) {
        String ctx = String.format("batched_gemm alpha=%s beta=%s transposeA=%s transposeB=%s",
                alpha, beta, transposeA, transposeB);
        long[] aShape = transposeA ? new long[]{K, M} : new long[]{M, K};
        long[] bShape = transposeB ? new long[]{N, K} : new long[]{K, N};
        long[] outShape = {M, N};

        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable alphaVar = sd.constant("alpha", Nd4j.scalar(DataType.FLOAT, alpha));
            SDVariable betaVar = sd.constant("beta", Nd4j.scalar(DataType.FLOAT, beta));
            SDVariable[] as = new SDVariable[BATCH];
            SDVariable[] bs = new SDVariable[BATCH];
            for (int e = 0; e < BATCH; e++) {
                as[e] = sd.placeHolder("a" + e, DataType.FLOAT, aShape);
                bs[e] = sd.placeHolder("b" + e, DataType.FLOAT, bShape);
            }
            SDVariable[] out = sd.batchMmul(alphaVar, betaVar, as, bs, transposeA, transposeB);
            String[] outNames = new String[BATCH];
            for (int e = 0; e < BATCH; e++) {
                outNames[e] = "out" + e;
                out[e].rename(outNames[e]);
            }
            sd.setOutputs(outNames);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

            Nd4j.getRandom().setSeed(seedFor(ctx));
            for (int iteration = 0; iteration < EXECUTIONS; iteration++) {
                INDArray[] aVal = new INDArray[BATCH];
                INDArray[] bVal = new INDArray[BATCH];
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                for (int e = 0; e < BATCH; e++) {
                    aVal[e] = Nd4j.rand(DataType.FLOAT, aShape).subi(0.5);
                    bVal[e] = Nd4j.rand(DataType.FLOAT, bShape).subi(0.5);
                    inputs.put("a" + e, aVal[e]);
                    inputs.put("b" + e, bVal[e]);
                }

                INDArray[] expected = nativeBatchedGemmReference(aVal, bVal, alpha, beta, transposeA, transposeB,
                        outShape);
                Map<String, INDArray> actual = sd.output(inputs, outNames);

                for (int e = 0; e < BATCH; e++) {
                    INDArray actualE = actual.get(outNames[e]);
                    assertEquals(expected[e].dataType(), actualE.dataType(),
                            ctx + " iteration " + iteration + " entry " + e + ": dtype");
                    assertArrayEquals(outShape, actualE.shape(),
                            ctx + " iteration " + iteration + " entry " + e + ": shape");
                    MatmulContractionBound.assertWithin(ctx + " iteration " + iteration + " entry " + e
                                    + ": DSP batched_gemm vs the native helpers-off eager reference (zero output buffer)",
                            expected[e], actualE,
                            MatmulContractionBound.bound(aVal[e], bVal[e], transposeA, transposeB, false, alpha,
                                    MatmulContractionBound.FLOAT_UNIT_ROUNDOFF));
                }
            }

            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING, ctx);
        }
    }

    /**
     * The native helpers-off eager reference for one matmul execution: {@code alpha*(x.y) + beta*0},
     * via the INDArray-based {@link Mmul} overload that takes an explicit, freshly zeroed output
     * array -- the same in-place accumulate contract BLAS beta uses, and the same buffer-zeroing
     * contract ADR-0131 guarantees every eager CUSTOM_OP output gets.
     */
    private static INDArray nativeMatmulReference(INDArray x, INDArray y, double alpha, double beta,
                                                   boolean transposeX, boolean transposeY, long[] outShape) {
        INDArray z = Nd4j.zeros(DataType.FLOAT, outShape);
        MMulTranspose mt = MMulTranspose.builder()
                .transposeA(transposeX)
                .transposeB(transposeY)
                .transposeResult(false)
                .build();
        Mmul op = new Mmul(x, y, z, alpha, beta, mt);
        INDArray[] result = Nd4j.exec(op);
        return result[0].dup();
    }

    /**
     * The native helpers-off eager reference for one batched_gemm execution, one entry per batch
     * member. {@code batched_gemm} self-zeroes its own output inside its op body regardless of
     * what the caller-provided output buffer held, so passing a fresh zero buffer here documents
     * the contract rather than being load-bearing for batched_gemm specifically -- it is still
     * exercised identically to the matmul reference above for parity.
     */
    private static INDArray[] nativeBatchedGemmReference(INDArray[] a, INDArray[] b, double alpha, double beta,
                                                          boolean transposeA, boolean transposeB, long[] outShape) {
        INDArray[] c = new INDArray[a.length];
        for (int e = 0; e < a.length; e++) {
            c[e] = Nd4j.zeros(DataType.FLOAT, outShape);
        }
        BatchMmul op = new BatchMmul(Nd4j.scalar(DataType.FLOAT, alpha), Nd4j.scalar(DataType.FLOAT, beta),
                a, b, transposeA, transposeB);
        op.addOutputArgument(c);
        Nd4j.exec(op);
        INDArray[] result = new INDArray[c.length];
        for (int e = 0; e < c.length; e++) {
            result[e] = c[e].dup();
        }
        return result;
    }

    /** Raw-bit equality per element (the sign of zero included); two NaNs are equal whatever their payload. */
    private static void assertBitwiseEqual(String message, INDArray expected, INDArray actual) {
        float[] e = expected.dup().data().asFloat();
        float[] a = actual.dup().data().asFloat();
        assertEquals(e.length, a.length, message + ": length");
        for (int i = 0; i < e.length; i++) {
            if (Float.isNaN(e[i]) && Float.isNaN(a[i])) continue;
            assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                    message + ": element " + i + " expected " + e[i] + " actual " + a[i]);
        }
    }

    private static long seedFor(String ctx) {
        return 1058300L + (ctx.hashCode() & 0x7fffffffL);
    }

}
