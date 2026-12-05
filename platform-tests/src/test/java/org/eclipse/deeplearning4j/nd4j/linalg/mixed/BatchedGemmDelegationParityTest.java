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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * batched_gemm through the composed delegation backend (ADR-0159 Section 5 G5). The operand-list contraction
 * projects as the central CONTRACT_LIST/1 region (RowDispatch.cpp's MATMUL case: p lefts, p rights, alpha, beta;
 * {@code extent = {p, M, K, N}}, {@code contract_list = {p, 2p, 2p+1}}), and each vendor serves it from a derived
 * row: oneDNN's {@code onednn.matmul} "MatMulList" (one dnnl::matmul per pair with alpha/beta post-ops,
 * platform/mkldnn/batched_gemm.cpp), Accelerate's {@code accelerate.matmul} "MatMulList" (looped
 * cblas_sgemm/dgemm, platform/accelerate/batch_ops.cpp) and MPS's {@code mps.matmul} "MatMulList" (one batched
 * MPSMatrixMultiplication per run of equal alphas, platform/mps/mps_blas.mm). The hand
 * PLATFORM_IMPL(batched_gemm, ENGINE_ONEDNN / ENGINE_ACCELERATE / ENGINE_MPS) helpers are deleted. The p outputs
 * come from the -1 output arity (DerivedDelegationHelper.cpp's operand-list branch: {@code (width - 2) / 2}).
 *
 * <p>Every case asserts the engine actually ran (native op timing records a helper run for batched_gemm on that
 * engine), then compares against the generic op body with helpers disabled. The alpha == 0 case asserts the
 * opposite: every row declines it (native forms no product then), so native runs.
 *
 * <p>Gated per engine on its build flag; the Accelerate and MPS cases are skipped on every non-macOS host.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class BatchedGemmDelegationParityTest {

    private static final String[] ENGINES =
            {HelperEngineTiming.ONEDNN, HelperEngineTiming.ACCELERATE, HelperEngineTiming.MPS};

    private static boolean engineBuilt(String engine) {
        if (!Nd4j.getEnvironment().isCPU()) return false;
        String flag = HelperEngineTiming.ONEDNN.equals(engine) ? "HAVE_ONEDNN"
                : HelperEngineTiming.MPS.equals(engine) ? "HAVE_MPS" : "HAVE_ACCELERATE";
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), flag);
    }

    /**
     * {M, K, N} per engine. The MPS row stages every operand through shared Metal buffers and declines below its
     * GPU crossover (mps_blas.mm's kMpsMinGemmWork: pairs * M * N * K >= 2^30), so its cases use 1024^3 per pair;
     * the CPU vendors take the small shape.
     */
    private static long[] extents(String engine) {
        return HelperEngineTiming.MPS.equals(engine) ? new long[]{1024, 1024, 1024} : new long[]{5, 7, 3};
    }

    /** Matrix dtypes each engine's CONTRACT_LIST/1 rows register. */
    private static DataType[] engineTypes(String engine) {
        return HelperEngineTiming.ACCELERATE.equals(engine) ? new DataType[]{DataType.FLOAT, DataType.DOUBLE}
                : new DataType[]{DataType.FLOAT};
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** Deterministic, non-trivial values; Accelerate's CBLAS rows admit only 'f'-packed operands. */
    private static INDArray matrix(DataType type, int seed, long rows, long cols) {
        float[] values = new float[(int) (rows * cols)];
        for (int i = 0; i < values.length; i++) values[i] = (((i + 7 * seed) * 37) % 23) / 8.0f - 1.25f;
        return Nd4j.create(values, new long[]{rows, cols}).castTo(type).dup('f');
    }

    private static INDArray scalars(float... values) {
        return values.length == 0 ? Nd4j.empty(DataType.FLOAT) : Nd4j.createFromArray(values);
    }

    private static INDArray[] exec(boolean helpers, INDArray[] inputs, int pairs, long m, long n, int transA,
                                   int transB) {
        return withHelpers(helpers, () -> {
            INDArray[] outputs = new INDArray[pairs];
            for (int p = 0; p < pairs; p++) outputs[p] = Nd4j.create(inputs[2].dataType(), new long[]{m, n}, 'f');
            Nd4j.exec(DynamicCustomOp.builder("batched_gemm").addInputs(inputs).addOutputs(outputs)
                    .addIntegerArguments(transA, transB).build());
            INDArray[] copies = new INDArray[pairs];
            for (int p = 0; p < pairs; p++) copies[p] = outputs[p].dup();
            return copies;
        });
    }

    /**
     * A vendor GEMM contracts K terms in an order its API does not expose: {@code actual} agrees with the native
     * {@code expected} within the pair's {@link MatmulContractionBound} {@code bound}, NaN and infinity exact; shape
     * and dtype must match.
     */
    private static void assertParity(INDArray expected, INDArray actual, INDArray bound, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        MatmulContractionBound.assertWithin(what, expected, actual, bound);
    }

    /** One batched_gemm call: alpha, beta, A_0..A_{p-1}, B_0..B_{p-1}. */
    private static INDArray[] inputs(DataType type, int pairs, long m, long k, long n, int transA, int transB,
                                     INDArray alpha, INDArray beta) {
        List<INDArray> list = new ArrayList<>();
        list.add(alpha);
        list.add(beta);
        for (int p = 0; p < pairs; p++)
            list.add(transA == 1 ? matrix(type, p, k, m) : matrix(type, p, m, k));
        for (int p = 0; p < pairs; p++)
            list.add(transB == 1 ? matrix(type, 100 + p, n, k) : matrix(type, 100 + p, k, n));
        return list.toArray(new INDArray[0]);
    }

    static Stream<Arguments> cases() {
        List<Arguments> cases = new ArrayList<>();
        for (String engine : ENGINES) {
            cases.add(Arguments.of(engine, "plain3Pairs", 3, 0, 0, new float[]{1.5f}, new float[]{0f}));
            cases.add(Arguments.of(engine, "transposeA", 2, 1, 0, new float[]{1f}, new float[]{0f}));
            cases.add(Arguments.of(engine, "transposeB", 2, 0, 1, new float[]{1f}, new float[]{0f}));
            cases.add(Arguments.of(engine, "transposeBoth", 2, 1, 1, new float[]{0.5f}, new float[]{0f}));
            cases.add(Arguments.of(engine, "perPairAlphaBeta", 3, 0, 0, new float[]{1f, -2f, 0.25f},
                    new float[]{0f, 0.5f, 3f}));
            cases.add(Arguments.of(engine, "defaultAlphaBeta", 2, 0, 1, new float[0], new float[0]));
            cases.add(Arguments.of(engine, "singlePair", 1, 0, 0, new float[]{2f}, new float[]{1f}));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("cases")
    public void batchedGemmDelegatedMatchesNative(String engine, String name, int pairs, int transA, int transB,
                                                  float[] alpha, float[] beta) {
        assumeTrue(engineBuilt(engine), engine + " is not compiled into this backend");
        final long[] mkn = extents(engine);
        final long m = mkn[0], k = mkn[1], n = mkn[2];
        for (DataType type : engineTypes(engine)) {
            INDArray[] in = inputs(type, pairs, m, k, n, transA, transB, scalars(alpha), scalars(beta));
            INDArray[][] helperOut = new INDArray[1][];
            boolean ran = HelperEngineTiming.helperRanOn("batched_gemm", engine,
                    () -> helperOut[0] = exec(true, in, pairs, m, n, transA, transB));
            String what = engine + " " + name + " " + type;
            assertTrue(ran, what + ": the " + engine + " CONTRACT_LIST/1 row did not execute (it declined)");
            assertEquals(pairs, helperOut[0].length, what + ": one output per pair");
            INDArray[] nativeOut = exec(false, in, pairs, m, n, transA, transB);
            for (int p = 0; p < pairs; p++) {
                double pairAlpha = alpha.length == 0 ? 1.0 : alpha[alpha.length == 1 ? 0 : p];
                INDArray bound = MatmulContractionBound.bound(in[2 + p], in[2 + pairs + p], transA == 1, transB == 1,
                        false, pairAlpha, MatmulContractionBound.unitRoundoff(type));
                assertParity(nativeOut[p], helperOut[0][p], bound, what + " pair " + p);
            }
        }
    }

    static Stream<Arguments> engines() {
        return Stream.of(ENGINES).map(Arguments::of);
    }

    /**
     * alpha == 0: native forms no product, so every derived row declines and native's zeros stand. Sized with the
     * engine's own extents so the MPS decline is the alpha rule, not its GPU crossover.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("engines")
    public void batchedGemmZeroAlphaDeclines(String engine) {
        assumeTrue(engineBuilt(engine), engine + " is not compiled into this backend");
        final int pairs = 2;
        final long[] mkn = extents(engine);
        final long m = mkn[0], k = mkn[1], n = mkn[2];
        INDArray[] in = inputs(DataType.FLOAT, pairs, m, k, n, 0, 0, scalars(0f), scalars(1f));
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("batched_gemm", engine,
                () -> helperOut[0] = exec(true, in, pairs, m, n, 0, 0));
        assertFalse(ran, engine + ": alpha == 0 must decline to native");
        INDArray[] nativeOut = exec(false, in, pairs, m, n, 0, 0);
        for (int p = 0; p < pairs; p++)
            KernelCatalogComparison.assertBitExact(engine + " alpha=0 pair " + p, nativeOut[p], helperOut[0][p]);
    }
}
