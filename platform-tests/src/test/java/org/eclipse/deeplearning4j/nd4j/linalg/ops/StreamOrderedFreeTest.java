/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.bp.StandardDeviationBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Standardize;
import org.nd4j.linalg.api.ops.impl.transforms.custom.StandardizeBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Stream-ordered frees: closing an array (or freeing an op's scratch) no longer waits on the
 * host. {@code DataBuffer::prepareSpecialFree} orders the free stream after the buffer's
 * write event, its recorded use streams, the calling thread's exec stream and, while a DSP
 * gap op runs, the DSP gap stream. The memory therefore returns to the pool only after every
 * kernel that reads it has finished. These tests break if a free ever overtakes a reader.
 *
 * <ul>
 *   <li>{@link #testClosedOperandIsNotRecycledUnderPendingReaders}, all backends, eager. A
 *       large constant {@code A} feeds two chained matmuls and a row reduction. {@code A} and
 *       the first product are closed right after launch, and two new arrays of the same size
 *       are allocated at once and filled with a different value, so a premature free would
 *       let the fill overwrite operands that are still being read. The products are integer
 *       valued and exact in FP32 and TF32, so they must equal {@code n^2 v^3} and {@code n v}
 *       exactly. Repeated with changing {@code v}.</li>
 *   <li>{@link #testEmulatedReplayOfStandardizeGapOpsMatchesOpByOp}, all backends, and
 *       {@link #testCudaGraphReplayOfStandardizeGapOpsMatchesOpByOp}, CUDA only. A SameDiff
 *       graph puts {@code standardize}, {@code standardize_bp} and {@code reduce_stdev_bp}
 *       (gap ops whose native code frees mean/stdev/sum scratch without a host wait) between
 *       heavy integer-valued matmuls. The graph is replayed 24 times through the DSP harness
 *       ({@link SameDiff#setGraphExecutionMode}), alternating two input sets. Placeholders
 *       are fresh every run and closed after it, and the pool is churned between runs. Every
 *       output must be bit-identical to the first replay of the same input set, to the same
 *       graph run op by op without a plan, and to an eager {@code Nd4j.exec} of the same ops.
 *       The CUDA variant also requires a compiled native plan.</li>
 * </ul>
 *
 * <p>Matmul inputs are small integers, so every product and sum is exact whatever cuBLAS
 * algorithm, split or TF32 setting runs. The bit-for-bit comparison therefore tests the data
 * lifetime and not cuBLAS determinism, which is not guaranteed between a replayed and a
 * direct GEMM (see {@code CudaGraphMatmulDeterminismTest}).</p>
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class StreamOrderedFreeTest extends BaseNd4jTestWithBackends {

    private static final long SEED = 0xF4EE_0D3DL;
    private static final int EAGER_ITERATIONS = 8;
    private static final int DSP_RUNS = 24;
    private static final int INPUT_SETS = 2;

    private boolean dynamicShapePlanWasEnabled;

    @Override
    public char ordering() {
        return 'c';
    }

    @BeforeEach
    public void enableDynamicShapePlan() {
        dynamicShapePlanWasEnabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void restoreDynamicShapePlan() {
        Nd4j.getExecutioner().commit();
        InferenceSession.setDynamicShapePlanEnabled(dynamicShapePlanWasEnabled);
    }

    // ---------------------------------------------------------------- (i) eager

    /**
     * A = v everywhere (n x n). B = A.A = n v^2, D = B.A = n^2 v^3, rowSums = sum(A, 1) = n v.
     * A and B are closed right after D and rowSums are launched. Two n x n arrays are then
     * allocated and filled with -(v + 5), so they take A's and B's memory if it was released
     * too early. D, rowSums and the fills must all read back exactly.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(300)
    public void testClosedOperandIsNotRecycledUnderPendingReaders(Nd4jBackend backend) {
        int n = Nd4j.getEnvironment().isCPU() ? 384 : 4096;
        for (int it = 0; it < EAGER_ITERATIONS; it++) {
            int v = 1 + it % 3;
            double expectedProduct = (double) n * n * v * v * v;
            double expectedRowSum = (double) n * v;
            float fill = -(v + 5);
            String ctx = "iteration " + it + " (n=" + n + ", v=" + v + ")";

            INDArray a = Nd4j.create(DataType.FLOAT, n, n).assign(v);
            INDArray b = a.mmul(a);
            INDArray d = b.mmul(a);
            INDArray rowSums = a.sum(1);
            // Close both operands while the second product and the reduction may still be reading them.
            a.close();
            b.close();
            try (INDArray reuse1 = Nd4j.createUninitialized(DataType.FLOAT, n, n);
                 INDArray reuse2 = Nd4j.createUninitialized(DataType.FLOAT, n, n)) {
                reuse1.assign(fill);
                reuse2.assign(fill);

                assertEquals(expectedProduct, d.maxNumber().doubleValue(), 0.0, ctx + ": max of A.A.A");
                assertEquals(expectedProduct, d.minNumber().doubleValue(), 0.0, ctx + ": min of A.A.A");
                assertEquals(expectedProduct, d.getDouble(0, 0), 0.0, ctx + ": A.A.A[0,0]");
                assertEquals(expectedProduct, d.getDouble(n - 1, n / 2), 0.0, ctx + ": A.A.A[n-1,n/2]");
                assertEquals(expectedRowSum, rowSums.maxNumber().doubleValue(), 0.0, ctx + ": max row sum");
                assertEquals(expectedRowSum, rowSums.minNumber().doubleValue(), 0.0, ctx + ": min row sum");
                for (INDArray reuse : new INDArray[]{reuse1, reuse2}) {
                    assertEquals(fill, reuse.maxNumber().doubleValue(), 0.0, ctx + ": reused buffer max");
                    assertEquals(fill, reuse.minNumber().doubleValue(), 0.0, ctx + ": reused buffer min");
                }
            } finally {
                d.close();
                rowSums.close();
            }
        }
    }

    // ---------------------------------------------------------------- (ii) DSP replay

    /**
     * EMULATED_REPLAY plan, pinned to the calling thread's device as
     * {@code FusedElementwiseChainDspParityTest} does. Runs on every backend.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(600)
    public void testEmulatedReplayOfStandardizeGapOpsMatchesOpByOp(Nd4jBackend backend) {
        assertReplayMatchesOpByOp(GraphExecutionMode.EMULATED_REPLAY, true);
    }

    /**
     * Native CUDA_GRAPHS plan, auto-compiled on the first run. The gap ops run on the DSP gap
     * stream and their scratch is freed on the DSP free stream. Needs the CUDA backend.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @Timeout(600)
    public void testCudaGraphReplayOfStandardizeGapOpsMatchesOpByOp(Nd4jBackend backend) {
        String backendName = Nd4j.getBackend().getClass().getSimpleName().toLowerCase();
        assumeTrue(backendName.contains("cuda") || backendName.contains("jcublas"),
                "native CUDA_GRAPHS replay requires the CUDA backend");
        assertReplayMatchesOpByOp(GraphExecutionMode.CUDA_GRAPHS, false);
    }

    private void assertReplayMatchesOpByOp(GraphExecutionMode mode, boolean emulated) {
        boolean cpu = Nd4j.getEnvironment().isCPU();
        int rows = cpu ? 64 : 512;
        int dim = cpu ? 256 : 2048;
        String context = mode + " [" + rows + "x" + dim + "]";

        Random rnd = new Random(SEED);
        float[][] weights = {
                smallInts(rnd, dim * dim, 2),
                smallInts(rnd, dim * dim, 2),
                smallInts(rnd, dim * dim, 2)};
        float[][] xs = new float[INPUT_SETS][];
        float[][] grads = new float[INPUT_SETS][];
        float[][][] eager = new float[INPUT_SETS][][];
        for (int s = 0; s < INPUT_SETS; s++) {
            xs[s] = smallInts(rnd, rows * dim, 2);
            grads[s] = smallInts(rnd, rows, 3);
            eager[s] = eagerReference(rows, dim, weights, xs[s], grads[s]);
            for (int o = 0; o < eager[s].length; o++) {
                for (int j = 0; j < eager[s][o].length; j++) {
                    assertTrue(Float.isFinite(eager[s][o][j]),
                            context + ": eager output " + o + " of input set " + s + " element " + j
                                    + " is " + eager[s][o][j]);
                }
            }
        }

        try (SameDiff reference = SameDiff.create(); SameDiff dsp = SameDiff.create()) {
            String[] outputs = buildGraph(reference, rows, dim, weights);
            String[] dspOutputs = buildGraph(dsp, rows, dim, weights);
            assertArrayEquals(outputs, dspOutputs, context + ": both graphs must name their outputs alike");

            reference.setDspAutoCompileEnabled(false);
            reference.setDspNativeAutoCompileEnabled(false);
            dsp.setGraphExecutionMode(mode);
            dsp.setDspAutoCompileEnabled(true);
            if (emulated) {
                dsp.compileDynamicShapePlan(outputs).assignDevices(Collections.singletonMap(
                        Nd4j.getAffinityManager().getDeviceForCurrentThread(), 1L));
            } else {
                dsp.setDspNativeAutoCompileEnabled(true);
            }

            // Op by op without a plan: must equal the eager exec of the same ops.
            for (int s = 0; s < INPUT_SETS; s++) {
                float[][] got = runOnce(reference, outputs, rows, dim, xs[s], grads[s]);
                for (int o = 0; o < outputs.length; o++) {
                    assertBitIdentical(context + " op-by-op set " + s + " " + outputs[o] + " vs eager",
                            eager[s][o], got[o]);
                }
            }

            float[][][] first = new float[INPUT_SETS][][];
            for (int run = 0; run < DSP_RUNS; run++) {
                int s = run % INPUT_SETS;
                churnPool(rows, dim, run);
                float[][] got = runOnce(dsp, outputs, rows, dim, xs[s], grads[s]);
                for (int o = 0; o < outputs.length; o++) {
                    String what = context + " replay run " + run + " set " + s + " " + outputs[o];
                    if (first[s] != null) {
                        assertBitIdentical(what + " vs first replay of the set", first[s][o], got[o]);
                    }
                    assertBitIdentical(what + " vs eager", eager[s][o], got[o]);
                }
                if (first[s] == null) {
                    first[s] = got;
                }
            }

            if (!emulated) {
                assertTrue(dsp.dsp().isCompiled(), context + ": no native plan was compiled\n"
                        + DspPlanAssertions.snapshotPlanState(dsp));
            }
            DspPlanAssertions.assertNoPhaseContractViolations(dsp, context);
        }
    }

    /**
     * h1 = x.w1, s = standardize(h1, 1); h2 = x.w2, g = standardize_bp(h2, s, 1);
     * h3 = x.w3, sbp = reduce_stdev_bp(h3, gradO, 1). Outputs {s, g, sbp, h3}.
     */
    private static String[] buildGraph(SameDiff sd, int rows, int dim, float[][] w) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, rows, dim);
        SDVariable gradO = sd.placeHolder("gradO", DataType.FLOAT, rows);
        SDVariable w1 = sd.var("w1", Nd4j.create(w[0], new long[]{dim, dim}, DataType.FLOAT));
        SDVariable w2 = sd.var("w2", Nd4j.create(w[1], new long[]{dim, dim}, DataType.FLOAT));
        SDVariable w3 = sd.var("w3", Nd4j.create(w[2], new long[]{dim, dim}, DataType.FLOAT));

        SDVariable h1 = sd.mmul("h1", x, w1);
        SDVariable s = sd.math.standardize("s", h1, 1);
        SDVariable h2 = sd.mmul("h2", x, w2);
        SDVariable g = new StandardizeBp(sd, h2, s, 1).outputVariable();
        SDVariable h3 = sd.mmul("h3", x, w3);
        SDVariable sbp = new StandardDeviationBp(sd, h3, gradO, false, false, 1).outputVariable();
        return new String[]{s.name(), g.name(), sbp.name(), h3.name()};
    }

    /** The same four results through {@code Nd4j.exec}, op by op, outside SameDiff. */
    private static float[][] eagerReference(int rows, int dim, float[][] w, float[] x, float[] grad) {
        try (INDArray xa = Nd4j.create(x, new long[]{rows, dim}, DataType.FLOAT);
             INDArray gradO = Nd4j.create(grad, new long[]{rows}, DataType.FLOAT);
             INDArray w1 = Nd4j.create(w[0], new long[]{dim, dim}, DataType.FLOAT);
             INDArray w2 = Nd4j.create(w[1], new long[]{dim, dim}, DataType.FLOAT);
             INDArray w3 = Nd4j.create(w[2], new long[]{dim, dim}, DataType.FLOAT);
             INDArray h1 = xa.mmul(w1);
             INDArray h2 = xa.mmul(w2);
             INDArray h3 = xa.mmul(w3);
             INDArray s = Nd4j.create(DataType.FLOAT, rows, dim);
             INDArray g = Nd4j.create(DataType.FLOAT, rows, dim);
             INDArray sbp = Nd4j.create(DataType.FLOAT, rows, dim)) {
            Nd4j.exec(new Standardize(h1, s, 1));
            Nd4j.exec(new StandardizeBp(h2, s, g, 1));
            Nd4j.exec(new StandardDeviationBp(h3, gradO, sbp, false, false, 1));
            return new float[][]{hostFloats(s), hostFloats(g), hostFloats(sbp), hostFloats(h3)};
        }
    }

    /**
     * One run with fresh placeholder arrays. The outputs are copied to the host before the
     * placeholders are closed, so the closed memory is free for the next run's allocations.
     */
    private static float[][] runOnce(SameDiff sd, String[] outputs, int rows, int dim, float[] x, float[] grad) {
        INDArray xa = Nd4j.create(x, new long[]{rows, dim}, DataType.FLOAT);
        INDArray gradO = Nd4j.create(grad, new long[]{rows}, DataType.FLOAT);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", xa);
            placeholders.put("gradO", gradO);
            Map<String, INDArray> result = sd.output(placeholders, outputs);
            float[][] host = new float[outputs.length][];
            for (int o = 0; o < outputs.length; o++) {
                INDArray out = result.get(outputs[o]);
                assertNotNull(out, "no output " + outputs[o]);
                assertArrayEquals(new long[]{rows, dim}, out.shape(), outputs[o] + " shape");
                host[o] = hostFloats(out);
            }
            return host;
        } finally {
            xa.close();
            gradO.close();
        }
    }

    /**
     * Allocate and release buffers the size of the ops' outputs and scratch (rows x dim,
     * rows x 1 and rows), filled with a huge value. A plan or gap op that still read a
     * released region would pick the value up.
     */
    private static void churnPool(int rows, int dim, int run) {
        try (INDArray big = Nd4j.createUninitialized(DataType.FLOAT, rows, dim);
             INDArray big2 = Nd4j.createUninitialized(DataType.FLOAT, rows, dim);
             INDArray column = Nd4j.createUninitialized(DataType.FLOAT, rows, 1);
             INDArray vector = Nd4j.createUninitialized(DataType.FLOAT, rows)) {
            float poison = (run % 2 == 0) ? 1e30f : -1e30f;
            big.assign(poison);
            big2.assign(poison);
            column.assign(poison);
            vector.assign(poison);
        }
    }

    // ---------------------------------------------------------------- helpers

    private static float[] smallInts(Random rnd, int n, int bound) {
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = rnd.nextInt(2 * bound + 1) - bound;
        }
        return out;
    }

    /** The array's elements in c order, read from the host copy. */
    private static float[] hostFloats(INDArray a) {
        boolean direct = !a.isView() && a.ordering() == 'c' && a.offset() == 0;
        INDArray c = direct ? a : a.dup('c');
        try {
            float[] all = c.data().asFloat();
            return all.length == a.length() ? all : Arrays.copyOf(all, (int) a.length());
        } finally {
            if (c != a) {
                c.close();
            }
        }
    }

    private static void assertBitIdentical(String what, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, what + ": length");
        for (int i = 0; i < expected.length; i++) {
            if (Float.floatToRawIntBits(expected[i]) != Float.floatToRawIntBits(actual[i])) {
                fail(what + ": element " + i + " is " + actual[i]
                        + " (bits 0x" + Integer.toHexString(Float.floatToRawIntBits(actual[i]))
                        + "), expected " + expected[i]
                        + " (bits 0x" + Integer.toHexString(Float.floatToRawIntBits(expected[i])) + ")");
            }
        }
    }
}
