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

package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.WinPart;
import org.nd4j.linalg.api.ops.custom.WinUnpart;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Regression tests for the P2 llama.cpp-compat composable ops — GLU-family gated
 * activations (swiglu/geglu/reglu), Swin window partition/unpartition
 * (win_part/win_unpart), and the sinusoidal/timestep embedding generators.
 * All are validated against pure-Java double-precision references (correct
 * semantics — several of the original llamacpp impls were nonstandard, e.g.
 * sinusoidal_position_encoding used RoPE).
 *
 * <h2>Running</h2>
 * <pre>
 * cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && \
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=nd4j-native \
 *   -Dtest=TestLlamacppComposedOps 2>&1 | tee /tmp/test-llamacpp-composed.log
 * </pre>
 */
@Slf4j
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
public class TestLlamacppComposedOps {

    private static INDArray exec1(String opName, INDArray in, long[] iArgs) {
        DynamicCustomOp.DynamicCustomOpsBuilder b = DynamicCustomOp.builder(opName).addInputs(in);
        if (iArgs != null && iArgs.length > 0) b.addIntegerArguments(iArgs);
        return Nd4j.exec(b.build())[0];
    }

    private static double silu(double x) { return x / (1.0 + Math.exp(-x)); }
    private static double gelu(double x) {
        // geglu is composed from transform::PreciseGELU, the tanh form:
        // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
        double sp = Math.sqrt(2.0 / Math.PI);
        double xp = x + 0.044715 * x * x * x;
        return 0.5 * x * (1.0 + Math.tanh(sp * xp));
    }
    private static double relu(double x) { return Math.max(0.0, x); }

    // ── GLU family ───────────────────────────────────────────────────────────

    private void checkGlu(String opName, java.util.function.DoubleUnaryOperator act, double tol) {
        Nd4j.getRandom().setSeed(7);
        int rows = 4, half = 5;
        INDArray x = Nd4j.rand(DataType.FLOAT, rows, 2 * half).subi(0.5).muli(4);
        INDArray out = exec1(opName, x, null);

        assertArrayEquals(new long[]{rows, half}, out.shape(), opName + " output shape");
        for (int r = 0; r < rows; r++) {
            for (int j = 0; j < half; j++) {
                double gate = x.getDouble(r, j);
                double up = x.getDouble(r, j + half);
                assertEquals(act.applyAsDouble(gate) * up, out.getDouble(r, j), tol,
                        opName + " mismatch at [" + r + "," + j + "]");
            }
        }
    }

    @Test public void testSwiglu() { checkGlu("swiglu", TestLlamacppComposedOps::silu, 1e-5); }
    @Test public void testGeglu() { checkGlu("geglu", TestLlamacppComposedOps::gelu, 1e-4); }
    @Test public void testReglu() { checkGlu("reglu", TestLlamacppComposedOps::relu, 1e-6); }

    // ── Swin window partition / unpartition ──────────────────────────────────

    @Test
    public void testWinPartUnpartRoundTrip() {
        Nd4j.getRandom().setSeed(11);
        int n = 2, h = 6, w = 4, c = 3, win = 2;
        INDArray x = Nd4j.rand(DataType.FLOAT, n, h, w, c);

        INDArray windows = exec1("win_part", x, new long[]{win});
        assertArrayEquals(new long[]{n * (h / win) * (w / win), win, win, c}, windows.shape());

        INDArray restored = exec1("win_unpart", windows, new long[]{win, h, w});
        assertArrayEquals(x.shape(), restored.shape());
        assertEquals(x, restored, "win_unpart(win_part(x)) must round-trip");
    }

    @Test
    public void testWinPartFirstWindowContent() {
        // window [0] must equal x[0, 0:win, 0:win, :]
        int win = 2;
        INDArray x = Nd4j.arange(0, 1 * 4 * 4 * 2).castTo(DataType.FLOAT).reshape(1, 4, 4, 2);
        INDArray windows = exec1("win_part", x, new long[]{win});
        INDArray w0 = windows.get(NDArrayIndex.point(0));
        INDArray ref = x.get(NDArrayIndex.point(0), NDArrayIndex.interval(0, win),
                NDArrayIndex.interval(0, win), NDArrayIndex.all());
        assertEquals(ref, w0, "first window must be the top-left win×win patch");
    }

    /** Java reference: window (n, i, j) holds rows i*win.. and columns j*win.. of image n. */
    private static INDArray winPartReference(INDArray x, int win) {
        long n = x.size(0), h = x.size(1), w = x.size(2), c = x.size(3);
        long hb = h / win, wb = w / win;
        INDArray out = Nd4j.create(x.dataType(), n * hb * wb, win, win, c);
        for (long b = 0; b < n; b++)
            for (long i = 0; i < hb; i++)
                for (long j = 0; j < wb; j++)
                    for (long r = 0; r < win; r++)
                        for (long s = 0; s < win; s++)
                            for (long ch = 0; ch < c; ch++)
                                out.putScalar(new long[]{(b * hb + i) * wb + j, r, s, ch},
                                        x.getDouble(b, i * win + r, j * win + s, ch));
        return out;
    }

    @Test
    public void testWinPartUnpartCallerOutputsOfEveryLayout() {
        // The native op views a dense C-order output in place and writes any other output layout
        // back through a dense target; both must land the same bits, and the input may be a view.
        Nd4j.getRandom().setSeed(13);
        int n = 2, h = 4, w = 6, c = 3, win = 2;
        long numWin = (long) n * (h / win) * (w / win);
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16}) {
            INDArray x = Nd4j.rand(DataType.DOUBLE, n, h, w, c).castTo(dtype);
            INDArray expected = winPartReference(x, win);
            INDArray xF = x.dup('f');
            INDArray xView = Nd4j.create(dtype, n, h, w + 2, c).get(NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(1, w + 1), NDArrayIndex.all());
            xView.assign(x);

            for (INDArray input : new INDArray[]{x, xF, xView}) {
                INDArray cOut = Nd4j.create(dtype, new long[]{numWin, win, win, c}, 'c');
                INDArray fOut = Nd4j.create(dtype, new long[]{numWin, win, win, c}, 'f');
                INDArray viewOut = Nd4j.create(dtype, numWin, win, win, c + 2).get(NDArrayIndex.all(),
                        NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.interval(1, c + 1));
                for (INDArray out : new INDArray[]{cOut, fOut, viewOut}) {
                    Nd4j.exec(new WinPart(input, out, win));
                    assertEquals(expected, out, "win_part " + dtype + " input order " + input.ordering()
                            + " view=" + input.isView() + " output order " + out.ordering() + " view=" + out.isView());

                    INDArray imageF = Nd4j.create(dtype, new long[]{n, h, w, c}, 'f');
                    Nd4j.exec(new WinUnpart(out, imageF, win, h, w));
                    assertEquals(x, imageF, "win_unpart into an F-order output must invert win_part (" + dtype + ")");
                }
            }
        }
    }

    @Test
    public void testWinPartUnpartRejectInvalidGeometry() {
        INDArray x = Nd4j.rand(DataType.FLOAT, 1, 4, 4, 2);
        // A zero window size must be rejected, not divide by zero in the shape function.
        assertThrows(RuntimeException.class, () -> exec1("win_part", x, new long[]{0}));
        assertThrows(RuntimeException.class, () -> exec1("win_part", x, new long[]{3}));
        INDArray windows = Nd4j.rand(DataType.FLOAT, 4, 2, 2, 2);
        assertThrows(RuntimeException.class, () -> exec1("win_unpart", windows, new long[]{0, 4, 4}));
        assertThrows(RuntimeException.class, () -> exec1("win_unpart", windows, new long[]{2, 0, 4}));
        // Windows of side 2 cannot tile with a declared window size of 4.
        assertThrows(RuntimeException.class, () -> exec1("win_unpart", windows, new long[]{4, 8, 8}));
        // 4 windows do not fill a whole number of 4x6 images (6 windows each).
        assertThrows(RuntimeException.class, () -> exec1("win_unpart", windows, new long[]{2, 4, 6}));
        assertThrows(IllegalArgumentException.class, () -> new WinPart(x, 0));
        assertThrows(IllegalArgumentException.class, () -> new WinUnpart(windows, 2, 4, 5));
    }

    // ── Embedding generators ─────────────────────────────────────────────────

    @Test
    public void testTimestepEmbeddingCosSinHalves() {
        int T = 5, dim = 8, maxPeriod = 10000;
        int half = dim / 2;
        INDArray timesteps = Nd4j.createFromArray(0f, 1f, 10f, 100f, 999f);
        INDArray emb = exec1("timestep_embedding", timesteps, new long[]{dim, maxPeriod});

        assertArrayEquals(new long[]{T, dim}, emb.shape());
        for (int t = 0; t < T; t++) {
            double ts = timesteps.getDouble(t);
            for (int j = 0; j < half; j++) {
                double freq = Math.exp(-Math.log(maxPeriod) * j / half);
                double arg = ts * freq;
                assertEquals(Math.cos(arg), emb.getDouble(t, j), 1e-4, "cos half [" + t + "," + j + "]");
                assertEquals(Math.sin(arg), emb.getDouble(t, j + half), 1e-4, "sin half [" + t + "," + j + "]");
            }
        }
    }

    @Test
    public void testSinusoidalPositionEncodingSinCosHalves() {
        int T = 4, dim = 6;
        int half = dim / 2;
        INDArray positions = Nd4j.createFromArray(0f, 1f, 2f, 3f);
        INDArray pe = exec1("sinusoidal_position_encoding", positions, new long[]{dim});

        assertArrayEquals(new long[]{T, dim}, pe.shape());
        for (int t = 0; t < T; t++) {
            double p = positions.getDouble(t);
            for (int j = 0; j < half; j++) {
                double freq = Math.exp(-Math.log(10000.0) * j / half);
                double arg = p * freq;
                assertEquals(Math.sin(arg), pe.getDouble(t, j), 1e-4, "sin half [" + t + "," + j + "]");
                assertEquals(Math.cos(arg), pe.getDouble(t, j + half), 1e-4, "cos half [" + t + "," + j + "]");
            }
        }
    }

    @Test
    public void testEmbeddingsRejectANonPositiveWidthOrPeriod() {
        INDArray timesteps = Nd4j.createFromArray(0f, 1f, 10f);
        // A non-positive width sized the frequency table negatively, and a non-positive period made log(period) NaN or
        // -inf, so every column came out NaN.
        assertThrows(RuntimeException.class, () -> exec1("timestep_embedding", timesteps, new long[]{0, 10000}));
        assertThrows(RuntimeException.class, () -> exec1("timestep_embedding", timesteps, new long[]{-8, 10000}));
        assertThrows(RuntimeException.class, () -> exec1("timestep_embedding", timesteps, new long[]{8, 0}));
        assertThrows(RuntimeException.class, () -> exec1("timestep_embedding", timesteps, new long[]{8, -10000}));
        assertThrows(RuntimeException.class, () -> exec1("sinusoidal_position_encoding", timesteps, new long[]{0}));
        assertThrows(RuntimeException.class, () -> exec1("sinusoidal_position_encoding", timesteps, new long[]{-6}));
        // the embedding width is a required argument
        assertThrows(RuntimeException.class, () -> exec1("sinusoidal_position_encoding", timesteps, null));
    }
}
