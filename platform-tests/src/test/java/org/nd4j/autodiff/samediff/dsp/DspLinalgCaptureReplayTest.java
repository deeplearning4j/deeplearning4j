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
package org.nd4j.autodiff.samediff.dsp;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.Lu;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * lu, matrix_inverse and cholesky inside a compiled DSP plan (ADR-0159 §3p): on CUDA the plan captures them into CUDA
 * graphs and replays them, and every replay must equal eager execution bit for bit -- on fresh placeholder values each
 * step, including a batch whose middle matrix is singular / not positive definite.
 *
 * <p>This is the proof that the LINALG helpers synchronize nothing: lu runs cuSOLVER getrf on the context stream with
 * its info words left on the device (it used to run a host elimination with a D2H/H2D round trip), matrix_inverse
 * judges singularity on the device and NaN-fills (it used to copy the info words to the host and wait on the stream),
 * and cholesky uses the launch context's cuSOLVER handle (it used to create and destroy one per call, a device-wide
 * implicit synchronization). A host read or wait inside any of them would either fail the capture or replay stale
 * values, and the comparison against eager would catch it. On other backends the same plan runs in AUTO mode and
 * must equal eager too.
 */
@DisplayName("DSP lu / matrix_inverse / cholesky capture and replay")
public class DspLinalgCaptureReplayTest {

    private static final int BATCH = 3;
    private static final int WARMUP_STEPS = 12;
    private static final int MEASURED_STEPS = 6;
    private static final long SEED = 20261030L;
    private static final String[] LINALG_OPS = {"lu", "matrix_inverse", "cholesky"};

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
            // n < 32: cuSOLVER potrfBatched on a 32-padded copy; n >= 32: unpadded
            for (int n : new int[]{4, 40})
                out.add(Arguments.of(type, n));
        return out.stream();
    }

    private static boolean cuda() {
        return Nd4j.backends().isCudaAvailable();
    }

    private static void enableDsp(SameDiff g) {
        g.setDspAutoCompileEnabled(true);
        g.setDspNativeAutoCompileEnabled(true);
        g.setGraphExecutionMode(cuda() ? GraphExecutionMode.CUDA_GRAPHS : GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    private static double[] flat(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /** Diagonally dominant random matrices: regular, partial pivoting still exchanges rows. */
    private static double[] general(int n, Random rng) {
        double[] a = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                a[i * n + j] = 2 * rng.nextDouble() - 1 + (i == j ? n : 0);
        return a;
    }

    /** B B^T + n I: symmetric positive definite. */
    private static double[] spd(int n, Random rng) {
        double[] b = new double[n * n];
        for (int i = 0; i < b.length; i++)
            b[i] = rng.nextDouble() - 0.5;
        double[] a = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double s = i == j ? n : 0;
                for (int k = 0; k < n; k++)
                    s += b[i * n + k] * b[j * n + k];
                a[i * n + j] = s;
            }
        return a;
    }

    /** A zero first column: lu continues with U_00 = 0, and the matrix is singular (its inverse is NaN). */
    private static double[] zeroColumn(int n, Random rng) {
        double[] a = general(n, rng);
        for (int i = 0; i < n; i++)
            a[i * n] = 0;
        return a;
    }

    /** Symmetric with a negative diagonal entry: not positive definite (its Cholesky result is NaN). */
    private static double[] notPositiveDefinite(int n, Random rng) {
        double[] a = spd(n, rng);
        a[(n - 1) * n + (n - 1)] = -1;
        return a;
    }

    private static INDArray batch(DataType type, int n, double[]... matrices) {
        double[] flat = new double[matrices.length * n * n];
        for (int b = 0; b < matrices.length; b++)
            System.arraycopy(matrices[b], 0, flat, b * n * n, n * n);
        return Nd4j.createFromArray(flat).reshape('c', matrices.length, n, n).castTo(type);
    }

    /** Every plan segment holding a linalg op must be captured on CUDA: capturable, a replay handle, not failed. */
    private static void assertLinalgSegmentsCaptured(SameDiff g) {
        String json = Nd4j.getNativeOps().getPlanSegmentsSummaryJson(DspPlanAssertions.getPlanHandleForQuery(g));
        JsonArray segments = new JsonParser().parse(json).getAsJsonArray();
        boolean[] seen = new boolean[LINALG_OPS.length];
        for (JsonElement element : segments) {
            JsonObject segment = element.getAsJsonObject();
            JsonObject ops = segment.getAsJsonObject("ops");
            if (ops == null) continue;
            boolean holdsLinalg = false;
            for (Map.Entry<String, JsonElement> op : ops.entrySet())
                for (int i = 0; i < LINALG_OPS.length; i++)
                    if (op.getKey().toLowerCase(Locale.ROOT).equals(LINALG_OPS[i])) {
                        seen[i] = true;
                        holdsLinalg = true;
                    }
            if (!holdsLinalg) continue;
            int index = segment.get("index").getAsInt();
            String context = "segment " + index + " " + segment + "\n" + DspPlanAssertions.snapshotPlanState(g);
            assertTrue(segment.get("isCapturable").getAsBoolean(), "a linalg segment must be capturable: " + context);
            assertTrue(segment.get("hasReplayHandle").getAsBoolean(),
                    "a linalg segment must hold a captured replay handle: " + context);
            assertFalse(segment.get("compilationFailed").getAsBoolean(),
                    "a linalg segment must not have failed compilation/capture: " + context);
            assertFalse(DspPlanAssertions.isSegmentCaptureFailed(g, index), "linalg segment capture failed: " + context);
        }
        for (int i = 0; i < LINALG_OPS.length; i++)
            assertTrue(seen[i], LINALG_OPS[i] + " is in no plan segment: " + json);
    }

    private static INDArray[] eager(String op, INDArray input) {
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder(op).addInputs(input.dup()).build());
        Nd4j.getExecutioner().commit();
        INDArray[] copies = new INDArray[out.length];
        for (int i = 0; i < out.length; i++)
            copies[i] = out[i].dup();
        return copies;
    }

    @ParameterizedTest(name = "linalg plan {0} n={1}")
    @MethodSource("cases")
    @Tag("dsp")
    @DisplayName("lu / matrix_inverse / cholesky: every plan replay equals eager, singular batches included")
    void linalgPlanReplayEqualsEager(DataType type, int n) {
        String prevMode = System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        if (!cuda()) System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        Random rng = new Random(SEED + n);
        SameDiff sd = SameDiff.create();
        try {
            SDVariable a = sd.placeHolder("a", type, BATCH, n, n);
            SDVariable s = sd.placeHolder("s", type, BATCH, n, n);
            SDVariable[] lu = new Lu(sd, a).outputVariables();
            SDVariable inverse = sd.linalg().matrixInverse(a);
            SDVariable cholesky = sd.linalg().cholesky(s);
            String[] outputs = {lu[0].name(), lu[1].name(), inverse.name(), cholesky.name()};
            enableDsp(sd);

            for (int i = 0; i < WARMUP_STEPS; i++) {
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("a", batch(type, n, general(n, rng), general(n, rng), general(n, rng)));
                feed.put("s", batch(type, n, spd(n, rng), spd(n, rng), spd(n, rng)));
                sd.output(feed, outputs);
            }
            DspPlanCompilation.requireCompiled(sd.dsp(), "linalg plan warm-up");
            if (cuda()) assertLinalgSegmentsCaptured(sd);
            int replaysBefore = cuda() ? DspPlanAssertions.getTotalGraphReplays(sd) : 0;

            for (int step = 0; step < MEASURED_STEPS; step++) {
                // odd steps put a singular / not positive definite matrix between two regular ones
                boolean special = step % 2 == 1;
                INDArray av = batch(type, n, general(n, rng), special ? zeroColumn(n, rng) : general(n, rng),
                        general(n, rng));
                INDArray sv = batch(type, n, spd(n, rng), special ? notPositiveDefinite(n, rng) : spd(n, rng),
                        spd(n, rng));
                Map<String, INDArray> feed = new HashMap<>();
                feed.put("a", av);
                feed.put("s", sv);
                Map<String, INDArray> plan = sd.output(feed, outputs);
                String what = type + " n=" + n + " step " + step + (special ? " (singular member)" : "");

                // bit-exact (assertArrayEquals on doubles compares bits, so NaN matches NaN)
                INDArray[] luEager = eager("lu", av);
                assertArrayEquals(flat(luEager[0]), flat(plan.get(outputs[0])), "lu factors: replay == eager, " + what);
                assertArrayEquals(flat(luEager[1]), flat(plan.get(outputs[1])), "lu permutation: replay == eager, " + what);
                double[] inv = flat(plan.get(outputs[2]));
                assertArrayEquals(flat(eager("matrix_inverse", av)[0]), inv, "matrix_inverse: replay == eager, " + what);
                double[] chol = flat(plan.get(outputs[3]));
                assertArrayEquals(flat(eager("cholesky", sv)[0]), chol, "cholesky: replay == eager, " + what);

                // the contract's device-encoded results, read from the replayed outputs
                for (int b = 0; b < BATCH; b++) {
                    boolean singular = special && b == 1;
                    for (int e = b * n * n; e < (b + 1) * n * n; e++) {
                        assertTrue(Double.isNaN(inv[e]) == singular,
                                "matrix_inverse matrix " + b + (singular ? " is all NaN" : " is finite") + ", " + what);
                        int r = (e % (n * n)) / n, c = e % n;
                        if (c <= r)
                            assertTrue(Double.isNaN(chol[e]) == singular,
                                    "cholesky matrix " + b + (singular ? " lower triangle is NaN" : " is finite") + ", " + what);
                        else
                            assertTrue(chol[e] == 0.0, "cholesky strict upper triangle is zero, " + what);
                    }
                }
            }
            if (cuda())
                assertTrue(DspPlanAssertions.getTotalGraphReplays(sd) - replaysBefore >= MEASURED_STEPS,
                        "the measured steps must replay captured graphs: " + DspPlanAssertions.snapshotPlanState(sd));
        } finally {
            sd.close();
            if (prevMode != null) System.setProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE, prevMode);
            else System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
        }
    }
}
