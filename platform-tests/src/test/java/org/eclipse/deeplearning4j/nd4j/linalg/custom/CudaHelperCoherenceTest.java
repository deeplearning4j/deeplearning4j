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
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Lstsq;
import org.nd4j.linalg.api.ops.impl.shape.Diag;
import org.nd4j.linalg.api.ops.impl.shape.DiagPart;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LinearAttentionDecode;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MatrixDiagPart;
import org.nd4j.linalg.api.ops.impl.transforms.custom.PagedKvAppend;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Red rows for the CUDA helper coherence class audit (~/.cache/c658a921-emission/coherence-class-audit.md):
 * diag / diag_part (INC-f95b068ad562, helpers/cuda/diag.cu:150-189), matrix_diag_part (INC-967e61cdaa08,
 * helpers/cuda/matrix_diag_part.cu:93-98) and lstsq's fast regularized path (INC-3ff68f15bc58,
 * helpers/cuda/lstsq.cu:56-87).
 *
 * <p>Every input is written element by element on the host ({@code putScalar}) with values that change per call,
 * so a launcher that reads a stale device buffer, or leaves its device write unregistered, returns the wrong value.
 * Each op runs through the Java executioner where it has an eager constructor, and through a SameDiff graph on the
 * DSP native plan, whose C++-direct slot call has no Java-side operand synchronization (execCustomOp2's post-hoc
 * ticks, legacy/cuda/NativeOps_customOp.cu:126-144, are skipped under DSP). Expected values are computed here from
 * the known inputs, never from a native result.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class CudaHelperCoherenceTest extends BaseNd4jTestWithBackends {

    /**
     * diag, diag_part and matrix_diag_part declare {@code setAllowedInputTypes(ANY)->setSameMode(true)}
     * (generic/linalg/diag.cpp:51, diagPart.cpp:55, matrixDiagPart.cpp:68), so every implementable storage type:
     * SD_COMMON_TYPES (types/types.h:574 = BOOL + SD_NUMERIC_TYPES). Note that CUDA diag_part dispatches over
     * SD_NUMERIC_TYPES only (helpers/cuda/diag.cu:195, no BOOL), narrower than the descriptor. A BOOL failure
     * here is that narrowing, to be fixed by widening the helper, never by dropping the case.
     */
    private static final DataType[] DIAG_TYPES = {
            DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT,
            DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT,
            DataType.DOUBLE};
    /** lstsq declares {@code setAllowedInputTypes({ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS})} (generic/linalg/lstsq.cpp:120). */
    private static final DataType[] LSTSQ_TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final int N = 5;
    private static final int ITERATIONS = 6;

    public static Stream<Arguments> diagCases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType type : DIAG_TYPES)
                arguments.add(Arguments.of(type.toString(), backend, type));
        return arguments.stream();
    }

    public static Stream<Arguments> lstsqCases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType type : LSTSQ_TYPES)
                arguments.add(Arguments.of(type.toString(), backend, type));
        return arguments.stream();
    }

    // ── diag: vector [N] -> [N, N] with the vector on the diagonal ──

    @ParameterizedTest(name = "{0}")
    @MethodSource("diagCases")
    public void diagJavaExec(String name, Nd4jBackend backend, DataType type) {
        for (int it = 0; it < ITERATIONS; it++) {
            double[] v = vectorValues(it);
            INDArray in = hostWritten(type, new long[]{N}, v);
            INDArray out = Nd4j.create(type, N, N);
            Nd4j.exec(new Diag(in, out));
            assertValues("diag " + type + " iteration=" + it, type, diagMatrix(v), out);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("diagCases")
    public void diagDspPlan(String name, Nd4jBackend backend, DataType type) {
        runDsp("diag " + type, type, new long[]{N}, (sd) -> new Diag(sd, sd.getVariable("in")).outputVariable(),
                CudaHelperCoherenceTest::vectorValues, CudaHelperCoherenceTest::diagMatrix);
    }

    // ── diag_part: [N, N] -> its diagonal [N] ──

    @ParameterizedTest(name = "{0}")
    @MethodSource("diagCases")
    public void diagPartJavaExec(String name, Nd4jBackend backend, DataType type) {
        for (int it = 0; it < ITERATIONS; it++) {
            double[] m = matrixValues(it);
            INDArray in = hostWritten(type, new long[]{N, N}, m);
            INDArray out = Nd4j.create(type, N);
            Nd4j.exec(new DiagPart(in, out));
            assertValues("diag_part " + type + " iteration=" + it, type, diagonalOf(m), out);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("diagCases")
    public void diagPartDspPlan(String name, Nd4jBackend backend, DataType type) {
        runDsp("diag_part " + type, type, new long[]{N, N},
                (sd) -> new DiagPart(sd, sd.getVariable("in")).outputVariable(),
                CudaHelperCoherenceTest::matrixValues, CudaHelperCoherenceTest::diagonalOf);
    }

    // ── matrix_diag_part: [2, N, N] -> [2, N], each batch's diagonal ──

    @ParameterizedTest(name = "{0}")
    @MethodSource("diagCases")
    public void matrixDiagPartDspPlan(String name, Nd4jBackend backend, DataType type) {
        runDsp("matrix_diag_part " + type, type, new long[]{2, N, N},
                (sd) -> new MatrixDiagPart(sd, sd.getVariable("in"), false).outputVariable(),
                CudaHelperCoherenceTest::batchValues, CudaHelperCoherenceTest::batchDiagonals);
    }

    // ── lstsq, fast path, l2 = 0.5: x = (A^T A + l2 I)^-1 A^T b ──

    private static final int LSTSQ_M = 6;
    private static final int LSTSQ_K = 3;
    private static final int LSTSQ_R = 2;
    private static final double L2 = 0.5;

    @ParameterizedTest(name = "{0}")
    @MethodSource("lstsqCases")
    public void lstsqFastRegularizedJavaExec(String name, Nd4jBackend backend, DataType type) {
        for (int it = 0; it < ITERATIONS; it++) {
            double[] a = lstsqMatrix(it);
            double[] b = lstsqRhs(it);
            INDArray regularized = Nd4j.exec(new Lstsq(hostWritten(type, new long[]{LSTSQ_M, LSTSQ_K}, a),
                    hostWritten(type, new long[]{LSTSQ_M, LSTSQ_R}, b), L2, true))[0];
            INDArray plain = Nd4j.exec(new Lstsq(hostWritten(type, new long[]{LSTSQ_M, LSTSQ_K}, a),
                    hostWritten(type, new long[]{LSTSQ_M, LSTSQ_R}, b), 0.0, true))[0];
            String context = "lstsq fast l2=" + L2 + " " + type + " iteration=" + it;
            double[] expectedRegularized = ridge(a, b, L2);
            double[] expectedPlain = ridge(a, b, 0.0);
            double regularizedBound = forwardBound(type, a, L2, expectedRegularized);
            double plainBound = forwardBound(type, a, 0.0, expectedPlain);
            assertClose(context, expectedRegularized, regularized, regularizedBound);
            assertClose(context + " (l2=0 reference run)", expectedPlain, plain, plainBound);
            assertRegularizerTookEffect(context, expectedRegularized, expectedPlain, regularized, regularizedBound);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("lstsqCases")
    public void lstsqFastRegularizedDspPlan(String name, Nd4jBackend backend, DataType type) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable a = sd.placeHolder("a", type, LSTSQ_M, LSTSQ_K);
            SDVariable b = sd.placeHolder("b", type, LSTSQ_M, LSTSQ_R);
            SDVariable x = new Lstsq(sd, a, b, L2, true).outputVariable();
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            for (int it = 0; it < ITERATIONS; it++) {
                double[] av = lstsqMatrix(it);
                double[] bv = lstsqRhs(it);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("a", hostWritten(type, new long[]{LSTSQ_M, LSTSQ_K}, av));
                feeds.put("b", hostWritten(type, new long[]{LSTSQ_M, LSTSQ_R}, bv));
                INDArray result = sd.output(feeds, x.name()).get(x.name());
                double[] expected = ridge(av, bv, L2);
                assertClose("lstsq fast l2=" + L2 + " DSP " + type + " iteration=" + it, expected, result,
                        forwardBound(type, av, L2, expected));
            }
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, "lstsq fast DSP " + type);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    public static Stream<Arguments> floatCases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            arguments.add(Arguments.of(DataType.FLOAT.toString(), backend, DataType.FLOAT));
        return arguments.stream();
    }

    // ── linear_attention_decode: the state is read-modify-write ──

    private static final int LAD_BATCH = 2;
    private static final int LAD_HEADS = 2;
    private static final int LAD_DK = 4;
    private static final int LAD_DV = 3;

    /**
     * state[b,h,v,k] <- exp(-decay[h]) * state[b,h,v,k] + value[b,h,v] * key[b,h,k]; output[b,h,v] = sum_k query[b,h,k] * state'[b,h,v,k]
     * (linear_attention_decode.cu:168-171). decay is 0, so exp(-0) = 1 exactly. The prior state is host-written with values >= 100, so a
     * kernel that reads a stale (zero / recycled) device state cannot produce the expected state or output.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("floatCases")
    public void linearAttentionDecodeReadsHostWrittenState(String name, Nd4jBackend backend, DataType type) {
        final int pairs = LAD_BATCH * LAD_HEADS;
        for (int it = 0; it < ITERATIONS; it++) {
            double[] q = new double[pairs * LAD_DK];
            double[] k = new double[pairs * LAD_DK];
            double[] v = new double[pairs * LAD_DV];
            double[] priorState = new double[pairs * LAD_DV * LAD_DK];
            for (int i = 0; i < q.length; i++) {
                q[i] = 1 + (i + it) % 5;
                k[i] = 1 + (2 * i + it) % 7;
            }
            for (int i = 0; i < v.length; i++) v[i] = 1 + (3 * i + it) % 4;
            for (int i = 0; i < priorState.length; i++) priorState[i] = 100 + i + 10 * it;
            double[] expectedState = new double[priorState.length];
            double[] expectedOutput = new double[pairs * LAD_DV];
            for (int p = 0; p < pairs; p++) {
                for (int dv = 0; dv < LAD_DV; dv++) {
                    double dot = 0;
                    for (int dk = 0; dk < LAD_DK; dk++) {
                        int s = (p * LAD_DV + dv) * LAD_DK + dk;
                        expectedState[s] = priorState[s] + v[p * LAD_DV + dv] * k[p * LAD_DK + dk];
                        dot += q[p * LAD_DK + dk] * expectedState[s];
                    }
                    expectedOutput[p * LAD_DV + dv] = dot;
                }
            }
            INDArray state = hostWritten(type, new long[]{LAD_BATCH, LAD_HEADS, LAD_DV, LAD_DK}, priorState);
            INDArray output = Nd4j.exec(new LinearAttentionDecode(
                    hostWritten(type, new long[]{LAD_BATCH, 1, LAD_HEADS, LAD_DK}, q),
                    hostWritten(type, new long[]{LAD_BATCH, 1, LAD_HEADS, LAD_DK}, k),
                    hostWritten(type, new long[]{LAD_BATCH, 1, LAD_HEADS, LAD_DV}, v),
                    hostWritten(type, new long[]{LAD_HEADS}, new double[LAD_HEADS]),
                    state))[0];
            assertValues("linear_attention_decode output " + type + " iteration=" + it, type, expectedOutput, output);
            assertValues("linear_attention_decode state " + type + " iteration=" + it, type, expectedState, state);
        }
    }

    // ── paged_kv_append: the pools are read-modify-write (only the appended slots are stored) ──

    private static final int PKV_BLOCKS = 3;
    private static final int PKV_BLOCK_SIZE = 2;
    private static final int PKV_HEADS = 1;
    private static final int PKV_DIM = 2;

    /**
     * One sequence, one new token, page table {2, 0}: the token lands at position contextLen = it % 4 -> logical block contextLen / 2,
     * slot contextLen % 2 (paged_attention.cu:272-291). Every OTHER pool slot must keep its host-written baseline (>= 1000).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("floatCases")
    public void pagedKvAppendKeepsHostWrittenPoolSlots(String name, Nd4jBackend backend, DataType type) {
        final int poolLength = PKV_BLOCKS * PKV_BLOCK_SIZE * PKV_HEADS * PKV_DIM;
        final long[] poolShape = {PKV_BLOCKS, PKV_BLOCK_SIZE, PKV_HEADS, PKV_DIM};
        final long[] entryShape = {1, 1, PKV_HEADS, PKV_DIM};
        final int[] pageTable = {2, 0};
        for (int it = 0; it < ITERATIONS; it++) {
            double[] keyPool = new double[poolLength];
            double[] valuePool = new double[poolLength];
            for (int i = 0; i < poolLength; i++) {
                keyPool[i] = 1000 + i + 100 * it;
                valuePool[i] = 5000 + i + 100 * it;
            }
            double[] newKeys = {7 + it, 8 + it};
            double[] newValues = {17 + it, 18 + it};
            int contextLen = it % 4;
            int physicalBlock = pageTable[contextLen / PKV_BLOCK_SIZE];
            int slot = contextLen % PKV_BLOCK_SIZE;
            double[] expectedKeys = keyPool.clone();
            double[] expectedValues = valuePool.clone();
            for (int d = 0; d < PKV_DIM; d++) {
                int index = ((physicalBlock * PKV_BLOCK_SIZE + slot) * PKV_HEADS) * PKV_DIM + d;
                expectedKeys[index] = newKeys[d];
                expectedValues[index] = newValues[d];
            }
            INDArray valuePoolArray = hostWritten(type, poolShape, valuePool);
            INDArray keyPoolOut = Nd4j.exec(new PagedKvAppend(
                    hostWritten(type, poolShape, keyPool), valuePoolArray,
                    hostWritten(type, entryShape, newKeys), hostWritten(type, entryShape, newValues),
                    hostWritten(DataType.INT, new long[]{1, 2}, new double[]{pageTable[0], pageTable[1]}),
                    hostWritten(DataType.INT, new long[]{1}, new double[]{contextLen}),
                    PKV_BLOCK_SIZE))[0];
            assertValues("paged_kv_append value pool " + type + " iteration=" + it, type, expectedValues, valuePoolArray);
            assertValues("paged_kv_append key pool " + type + " iteration=" + it, type, expectedKeys, keyPoolOut);
        }
    }

    // ── shared ──

    private static void runDsp(String label, DataType type, long[] shape, Function<SameDiff, SDVariable> graph,
                               Function<Integer, double[]> inputs, Function<double[], double[]> expected) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.placeHolder("in", type, shape);
            SDVariable out = graph.apply(sd);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Fresh host-written values every call: warmup, freeze and replay all have to read this call's input.
            for (int it = 0; it < ITERATIONS; it++) {
                double[] values = inputs.apply(it);
                Map<String, INDArray> feeds = new HashMap<>();
                feeds.put("in", hostWritten(type, shape, values));
                INDArray result = sd.output(feeds, out.name()).get(out.name());
                assertValues(label + " DSP iteration=" + it, type, expected.apply(values), result);
            }
            // Later calls ran on the frozen plan (needsSync() false: no SlotSyncGuard), the path that exposes a helper
            // with no bracket of its own. A plan that never froze must not pass vacuously.
            DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SHAPES_FROZEN, label);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** An array of {@code type} written on the host element by element, row-major, never touched by a device op. */
    private static INDArray hostWritten(DataType type, long[] shape, double[] values) {
        INDArray array = Nd4j.create(type, shape, 'c');
        long[] coords = new long[shape.length];
        for (int k = 0; k < values.length; k++) {
            long rest = k;
            for (int d = shape.length - 1; d >= 0; d--) {
                coords[d] = rest % shape[d];
                rest /= shape[d];
            }
            array.putScalar(coords, type == DataType.BOOL ? (values[k] != 0.0 ? 1.0 : 0.0) : values[k]);
        }
        return array;
    }

    /** Small integers (exact in every DIAG_TYPES type, HALF included), non-zero, different per iteration. */
    private static double[] vectorValues(int iteration) {
        double[] v = new double[N];
        for (int i = 0; i < N; i++) v[i] = 1 + i + 3 * iteration;
        return v;
    }

    private static double[] matrixValues(int iteration) {
        double[] m = new double[N * N];
        for (int k = 0; k < m.length; k++) m[k] = 1 + k + 2 * iteration;
        return m;
    }

    private static double[] batchValues(int iteration) {
        double[] m = new double[2 * N * N];
        for (int k = 0; k < m.length; k++) m[k] = 1 + (k + 5 * iteration) % 97;
        return m;
    }

    private static double[] diagMatrix(double[] v) {
        double[] m = new double[N * N];
        for (int i = 0; i < N; i++) m[i * N + i] = v[i];
        return m;
    }

    private static double[] diagonalOf(double[] m) {
        double[] d = new double[N];
        for (int i = 0; i < N; i++) d[i] = m[i * N + i];
        return d;
    }

    private static double[] batchDiagonals(double[] m) {
        double[] d = new double[2 * N];
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < N; i++) d[b * N + i] = m[b * N * N + i * N + i];
        return d;
    }

    /**
     * Exact comparison. Every expected value is an integer in [0, 97], exactly representable in every DIAG_TYPES
     * type (BYTE holds 127, BFLOAT16 every integer up to 256). BOOL stores {@code v != 0}.
     */
    private static void assertValues(String context, DataType type, double[] expected, INDArray actual) {
        assertEquals(type, actual.dataType(), context + ": dtype");
        double[] got = actual.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(expected.length, got.length, context + ": length");
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int k = 0; k < expected.length; k++) {
            double want = type == DataType.BOOL ? (expected[k] != 0.0 ? 1.0 : 0.0) : expected[k];
            if (want != got[k] && mismatches++ < 8)
                report.append("\n  [").append(k).append("] expected=").append(want).append(" actual=").append(got[k]);
        }
        if (mismatches > 0) fail(context + ": " + mismatches + "/" + expected.length + " elements differ:" + report);
    }

    /**
     * A small, well-conditioned A whose every entry is a multiple of 1/8 below 1 (exact in HALF and BFLOAT16, so the
     * stored A is the A the double reference solves). Rows 0..K-1 hold 0.25 on the diagonal plus one 1/8 coupling
     * whose sign changes per iteration; the remaining rows hold 0 or +-1/8. A^T A is then about 0.0625 I, so
     * l2 = 0.5 shrinks the answer roughly ninefold, a change every storage precision resolves.
     */
    private static double[] lstsqMatrix(int iteration) {
        double[] a = new double[LSTSQ_M * LSTSQ_K];
        double coupling = (iteration % 2 == 0 ? 1 : -1) * 0.125;
        for (int i = 0; i < LSTSQ_K; i++) {
            a[i * LSTSQ_K + i] = 0.25;
            a[i * LSTSQ_K + (i + 1) % LSTSQ_K] = coupling;
        }
        for (int m = LSTSQ_K; m < LSTSQ_M; m++)
            for (int j = 0; j < LSTSQ_K; j++) a[m * LSTSQ_K + j] = (((m * 3 + j + iteration) % 3) - 1) * 0.125;
        return a;
    }

    /** Multiples of 1/4 in [-1, 1], different per iteration; exact in every LSTSQ_TYPES type. */
    private static double[] lstsqRhs(int iteration) {
        double[] b = new double[LSTSQ_M * LSTSQ_R];
        for (int k = 0; k < b.length; k++) b[k] = (((k * 5 + iteration) % 9) - 4) * 0.25;
        return b;
    }

    /** M = A^T A + l2 I in double. */
    private static double[][] normalMatrix(double[] a, double l2) {
        double[][] m = new double[LSTSQ_K][LSTSQ_K];
        for (int i = 0; i < LSTSQ_K; i++)
            for (int j = 0; j < LSTSQ_K; j++) {
                double s = i == j ? l2 : 0.0;
                for (int r = 0; r < LSTSQ_M; r++) s += a[r * LSTSQ_K + i] * a[r * LSTSQ_K + j];
                m[i][j] = s;
            }
        return m;
    }

    /** M^-1 * rhs (K x c) by Gauss-Jordan elimination with partial pivoting, in double. */
    private static double[][] solve(double[][] m, double[][] rhs) {
        int c = rhs[0].length;
        double[][] w = new double[LSTSQ_K][LSTSQ_K + c];
        for (int i = 0; i < LSTSQ_K; i++) {
            System.arraycopy(m[i], 0, w[i], 0, LSTSQ_K);
            System.arraycopy(rhs[i], 0, w[i], LSTSQ_K, c);
        }
        for (int col = 0; col < LSTSQ_K; col++) {
            int pivot = col;
            for (int row = col + 1; row < LSTSQ_K; row++)
                if (Math.abs(w[row][col]) > Math.abs(w[pivot][col])) pivot = row;
            double[] tmp = w[col];
            w[col] = w[pivot];
            w[pivot] = tmp;
            assertTrue(Math.abs(w[col][col]) > 1e-12, "lstsq reference: singular normal equations");
            for (int row = 0; row < LSTSQ_K; row++) {
                if (row == col) continue;
                double f = w[row][col] / w[col][col];
                for (int k = col; k < LSTSQ_K + c; k++) w[row][k] -= f * w[col][k];
            }
        }
        double[][] x = new double[LSTSQ_K][c];
        for (int i = 0; i < LSTSQ_K; i++)
            for (int k = 0; k < c; k++) x[i][k] = w[i][LSTSQ_K + k] / w[i][i];
        return x;
    }

    /** (A^T A + l2 I)^-1 A^T b in double, row-major [K, R]. */
    private static double[] ridge(double[] a, double[] b, double l2) {
        double[][] atb = new double[LSTSQ_K][LSTSQ_R];
        for (int i = 0; i < LSTSQ_K; i++)
            for (int r = 0; r < LSTSQ_R; r++) {
                double s = 0.0;
                for (int m = 0; m < LSTSQ_M; m++) s += a[m * LSTSQ_K + i] * b[m * LSTSQ_R + r];
                atb[i][r] = s;
            }
        double[][] x = solve(normalMatrix(a, l2), atb);
        double[] flat = new double[LSTSQ_K * LSTSQ_R];
        for (int i = 0; i < LSTSQ_K; i++)
            for (int r = 0; r < LSTSQ_R; r++) flat[i * LSTSQ_R + r] = x[i][r];
        return flat;
    }

    /** The unit roundoff of {@code type}'s storage, 2^-p for a p-bit significand (implicit bit included). */
    private static double unitRoundoff(DataType type) {
        switch (type) {
            case DOUBLE: return Math.scalb(1.0, -53);
            case FLOAT: return Math.scalb(1.0, -24);
            case HALF: return Math.scalb(1.0, -11);
            case BFLOAT16: return Math.scalb(1.0, -8);
            default: throw new IllegalArgumentException("lstsq declares ALL_FLOATS only; not " + type);
        }
    }

    /**
     * Absolute per-element forward-error bound of the fast (normal equations + Cholesky) path at {@code type}'s
     * storage precision: |x - x_hat| <= G * u * kappa_1(M) * max|x|, with M = A^T A + l2 I.
     * Derivation: forming A^T A and A^T b costs about m*u relative per entry; the Cholesky backward error is about
     * (k+1)*u (Higham, Thm 10.3); the two triangular solves add about k*u each. Storing the result adds one more u.
     * Summed for m = 6, k = 3 that is about 2*(6 + 4 + 3 + 3) + 1 = 33 roundings, so G = 64 is a 2x margin.
     * kappa_1 = ||M||_1 * ||M^-1||_1 maps that backward error to a forward error. It is computed here from M itself,
     * never fitted to a native result.
     */
    private static double forwardBound(DataType type, double[] a, double l2, double[] expected) {
        double[][] m = normalMatrix(a, l2);
        double[][] identity = new double[LSTSQ_K][LSTSQ_K];
        for (int i = 0; i < LSTSQ_K; i++) identity[i][i] = 1.0;
        double kappa = norm1(m) * norm1(solve(m, identity));
        double scale = 0.0;
        for (double e : expected) scale = Math.max(scale, Math.abs(e));
        return 64.0 * unitRoundoff(type) * kappa * scale;
    }

    private static double norm1(double[][] m) {
        double best = 0.0;
        for (int j = 0; j < LSTSQ_K; j++) {
            double s = 0.0;
            for (int i = 0; i < LSTSQ_K; i++) s += Math.abs(m[i][j]);
            best = Math.max(best, s);
        }
        return best;
    }

    private static void assertClose(String context, double[] expected, INDArray actual, double bound) {
        assertArrayEquals(new long[]{LSTSQ_K, LSTSQ_R}, actual.shape(), context + ": shape");
        double[] got = actual.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        for (int k = 0; k < expected.length; k++) {
            if (!(Math.abs(expected[k] - got[k]) <= bound))
                fail(context + ": element " + k + " expected=" + expected[k] + " actual=" + got[k] + " bound=" + bound);
        }
    }

    /**
     * The regularizer moved the answer: the l2 = 0.5 run sits away from the unregularized reference by at least the
     * reference separation minus its own bound. The probe must separate the two reference answers by more than four
     * times that bound. Otherwise it is too weak to tell a dropped regularizer from rounding, and that fails as a
     * probe defect, never a pass. Only the regularized run's bound enters. The l2 = 0 run is held to its own
     * (larger, kappa(A^T A)) bound separately, and does not dilute this check.
     */
    private static void assertRegularizerTookEffect(String context, double[] expectedRegularized, double[] expectedPlain,
                                                    INDArray regularized, double regularizedBound) {
        double separation = 0.0;
        for (int k = 0; k < expectedRegularized.length; k++)
            separation = Math.max(separation, Math.abs(expectedRegularized[k] - expectedPlain[k]));
        assertTrue(separation > 4 * regularizedBound, context + ": probe too weak: l2 moves the answer by " + separation
                + ", the regularized run's bound is " + regularizedBound);
        double[] r = regularized.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        double observed = 0.0;
        for (int k = 0; k < r.length; k++) observed = Math.max(observed, Math.abs(r[k] - expectedPlain[k]));
        assertTrue(observed >= separation - regularizedBound, context + ": the l2 regularizer had no effect "
                + "(|x(l2) - x_ref(0)| = " + observed + ", expected " + separation + " within " + regularizedBound + ")");
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
