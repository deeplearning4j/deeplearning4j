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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeSharedExperts;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * moe_shared_experts computes the shared expert's intermediate, hidden[j] = silu(x @ gate[:, j]) * (x @ up[:, j]), once per
 * token and projects it down for every output dimension: O(hidden * intermediate) work per token. The CUDA kernel used to
 * recompute the gate and the up dot products for every output dimension (O(hidden * hidden * intermediate)); this class
 * pins that the restructured kernel returns, bit for bit, what that per-output-dimension formula returns.
 *
 * The data is chosen so that every operation of both formulas is exact, whatever order or fused form a backend sums in:
 * integer features and weights whose partial sums stay below 2^24 (a FLOAT is exact there), and gate pre-activations that
 * are exactly 0 or at least 40, where silu(x) = x / (1 + exp(-x)) is 0 or x exactly (exp(-40) is far below half an ulp of
 * 1 in FLOAT and in DOUBLE) and so does not depend on the exp implementation. The routed experts' weights are zero, so the
 * output is the shared expert alone.
 *
 * The intermediate of the CUDA kernel lives in shared memory when it fits beside the routing scratch (48 KiB limit) and in
 * a global scratch row per token otherwise; the widths below cover both, the thread-block boundary (256) and a
 * hidden size wider than the thread block.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class MoeSharedExpertsIntermediateTest extends BaseNd4jTestWithBackends {

    private static final DataType[] TYPES = {DataType.FLOAT, DataType.DOUBLE};

    /**
     * Shared-intermediate widths: below, at and above the 256 threads of a block; a width that is in shared memory for FLOAT
     * and DOUBLE (3000); one in shared memory for FLOAT (28000 bytes) and over the limit for DOUBLE (56000 bytes) (7000);
     * and one over the limit for both (12288 FLOAT entries are 48 KiB before the routing scratch).
     */
    private static final int[] WIDTHS = {1, 255, 256, 257, 3000, 7000, 12288};

    private static Stream<Arguments> backendsAndTypes() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(TYPES).map(type -> Arguments.of(backend, type)));
    }

    private static Stream<Arguments> backendsTypesAndWidths() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(TYPES).flatMap(
                type -> Arrays.stream(WIDTHS).mapToObj(width -> Arguments.of(backend, type, width))));
    }

    /** The random-data rows: every type the op admits, including the two whose AccT widening differs from HEAD. */
    private static final DataType[] RANDOM_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static Stream<Arguments> backendsAndRandomTypes() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(RANDOM_TYPES).map(type -> Arguments.of(backend, type)));
    }

    private static INDArray array(DataType type, double[] flat, long... shape) {
        return Nd4j.createFromArray(flat).reshape('c', shape).castTo(type);
    }

    /** The previous kernel's shared-expert formula, verbatim, in FLOAT arithmetic: every output dimension recomputes every column. */
    private static float previousFormulaFloat(float[] x, float[][] gate, float[][] up, float[][] down, int d) {
        float value = 0f;
        final int intermediate = gate[0].length;
        for (int j = 0; j < intermediate; j++) {
            float gateVal = 0f;
            float upVal = 0f;
            for (int id = 0; id < x.length; id++) {
                final float in = x[id];
                gateVal += in * gate[id][j];
                upVal += in * up[id][j];
            }
            gateVal = gateVal / (1f + (float) Math.exp(-(double) gateVal));
            value += (gateVal * upVal) * down[j][d];
        }
        return value;
    }

    /** The previous kernel's shared-expert formula, verbatim, in DOUBLE arithmetic. */
    private static double previousFormulaDouble(double[] x, double[][] gate, double[][] up, double[][] down, int d) {
        double value = 0.0;
        final int intermediate = gate[0].length;
        for (int j = 0; j < intermediate; j++) {
            double gateVal = 0.0;
            double upVal = 0.0;
            for (int id = 0; id < x.length; id++) {
                final double in = x[id];
                gateVal += in * gate[id][j];
                upVal += in * up[id][j];
            }
            gateVal = gateVal / (1.0 + Math.exp(-gateVal));
            value += (gateVal * upVal) * down[j][d];
        }
        return value;
    }

    private static double[] flatten(double[][] rows) {
        final int cols = rows[0].length;
        final double[] flat = new double[rows.length * cols];
        for (int r = 0; r < rows.length; r++) {
            System.arraycopy(rows[r], 0, flat, r * cols, cols);
        }
        return flat;
    }

    private static void assertSameBits(DataType type, double expected, double actual, String what) {
        if (type == DataType.FLOAT) {
            assertEquals(Float.floatToIntBits((float) expected), Float.floatToIntBits((float) actual),
                    what + ": expected " + expected + " but was " + actual);
        } else {
            assertEquals(Double.doubleToLongBits(expected), Double.doubleToLongBits(actual),
                    what + ": expected " + expected + " but was " + actual);
        }
    }

    /**
     * The shared expert of a small model against the previous per-output-dimension formula, bit for bit where the two
     * can agree bit for bit (the exactness guard below pins the data so every operation is exact): 2 x 3 tokens,
     * hidden 6, shared intermediate 10, four of the ten gate columns with zero weights (silu(0) * up = 0 exactly).
     * On general data the claim is the same association order and accumulator, held to the ulp bound of
     * {@link #testSharedExpertRandomDataTracksADoubleReference} -- device FMA contraction and the device exp are not
     * a host build's, so "bit for bit" is only provable on the guarded data.
     */
    @ParameterizedTest
    @MethodSource("backendsAndTypes")
    public void testSharedExpertIsBitIdenticalToThePerOutputDimensionFormula(Nd4jBackend backend, DataType type) {
        final int batch = 2, seqLen = 3, hidden = 6, intermediate = 10, numExperts = 3, topK = 2;
        final int tokens = batch * seqLen;

        final double[][] x = new double[tokens][hidden];
        for (int t = 0; t < tokens; t++) {
            for (int i = 0; i < hidden; i++) {
                x[t][i] = ((t * 7 + i * 5) % 4) + 1;
            }
        }
        final double[][] gate = new double[hidden][intermediate];
        final double[][] up = new double[hidden][intermediate];
        final double[][] down = new double[intermediate][hidden];
        for (int j = 0; j < intermediate; j++) {
            for (int i = 0; i < hidden; i++) {
                // Columns 3 and 7 are zero: a gate pre-activation of exactly 0
                gate[i][j] = (j % 4 == 3) ? 0.0 : 8 + ((i * 3 + j * 5) % 5);
                up[i][j] = ((i * 7 + j * 3) % 7) - 3;
            }
            for (int d = 0; d < hidden; d++) {
                down[j][d] = ((j * 5 + d * 3) % 7) - 3;
            }
        }
        // The guard of the exactness argument: every gate pre-activation is exactly 0 or at least 40
        for (int t = 0; t < tokens; t++) {
            for (int j = 0; j < intermediate; j++) {
                double pre = 0.0;
                for (int i = 0; i < hidden; i++) {
                    pre += x[t][i] * gate[i][j];
                }
                assertTrue(pre == 0.0 || pre >= 40.0, "gate pre-activation " + pre + " of token " + t + ", column " + j);
            }
        }

        Nd4j.getRandom().setSeed(20261119);
        final INDArray input = array(type, flatten(x), batch, seqLen, hidden);
        final INDArray router = Nd4j.randn(DataType.DOUBLE, hidden, numExperts).castTo(type);
        final INDArray experts = Nd4j.zeros(type, numExperts, hidden, hidden);
        final INDArray[] results = Nd4j.exec(new MoeSharedExperts(input, router, experts,
                array(type, flatten(gate), hidden, intermediate), array(type, flatten(up), hidden, intermediate),
                array(type, flatten(down), intermediate, hidden), numExperts, topK));
        final INDArray output = results[0];
        assertEquals(type, output.dataType());

        final float[][] fGate = new float[hidden][intermediate];
        final float[][] fUp = new float[hidden][intermediate];
        final float[][] fDown = new float[intermediate][hidden];
        for (int i = 0; i < hidden; i++) {
            for (int j = 0; j < intermediate; j++) {
                fGate[i][j] = (float) gate[i][j];
                fUp[i][j] = (float) up[i][j];
            }
        }
        for (int j = 0; j < intermediate; j++) {
            for (int d = 0; d < hidden; d++) {
                fDown[j][d] = (float) down[j][d];
            }
        }
        for (int t = 0; t < tokens; t++) {
            final int b = t / seqLen;
            final int s = t % seqLen;
            final float[] fx = new float[hidden];
            for (int i = 0; i < hidden; i++) {
                fx[i] = (float) x[t][i];
            }
            for (int d = 0; d < hidden; d++) {
                final double expected = type == DataType.FLOAT ? previousFormulaFloat(fx, fGate, fUp, fDown, d)
                        : previousFormulaDouble(x[t], gate, up, down, d);
                assertSameBits(type, expected, output.getDouble(b, s, d), type + " output[" + b + "," + s + "," + d + "]");
            }
        }
    }

    /**
     * The same shared expert at every intermediate width, against exact integer arithmetic: hidden 2, two tokens, the sum
     * over up to 12288 intermediate columns. A width that does not fit in shared memory takes the global scratch path.
     */
    @ParameterizedTest
    @MethodSource("backendsTypesAndWidths")
    public void testSharedIntermediateOfAnyWidth(Nd4jBackend backend, DataType type, int width) {
        final int batch = 1, seqLen = 2, hidden = 2, numExperts = 2, topK = 1;
        final double[][] x = {{1, 1}, {2, 1}};
        final double[][] gate = new double[hidden][width];
        final double[][] up = new double[hidden][width];
        final double[][] down = new double[width][hidden];
        for (int j = 0; j < width; j++) {
            for (int i = 0; i < hidden; i++) {
                gate[i][j] = 21 + (j % 3);
                up[i][j] = 1 + ((i + j) % 2);
            }
            for (int d = 0; d < hidden; d++) {
                down[j][d] = 1 + ((j + d) % 3);
            }
        }

        // Exact in long: every gate pre-activation is at least 42, so silu leaves it unchanged
        final long[][] expected = new long[x.length][hidden];
        for (int t = 0; t < x.length; t++) {
            for (int j = 0; j < width; j++) {
                long pre = 0;
                long upVal = 0;
                for (int i = 0; i < hidden; i++) {
                    pre += (long) (x[t][i] * gate[i][j]);
                    upVal += (long) (x[t][i] * up[i][j]);
                }
                assertTrue(pre >= 42, "gate pre-activation " + pre);
                for (int d = 0; d < hidden; d++) {
                    expected[t][d] += pre * upVal * (long) down[j][d];
                }
            }
            for (int d = 0; d < hidden; d++) {
                // Every partial sum is an integer below 2^24, so the FLOAT accumulation is exact too
                assertTrue(expected[t][d] < (1L << 24), "the reference must stay exact in FLOAT");
            }
        }

        Nd4j.getRandom().setSeed(width);
        final INDArray[] results = Nd4j.exec(new MoeSharedExperts(array(type, flatten(x), batch, seqLen, hidden),
                Nd4j.randn(DataType.DOUBLE, hidden, numExperts).castTo(type), Nd4j.zeros(type, numExperts, hidden, hidden),
                array(type, flatten(gate), hidden, width), array(type, flatten(up), hidden, width),
                array(type, flatten(down), width, hidden), numExperts, topK));
        for (int t = 0; t < x.length; t++) {
            for (int d = 0; d < hidden; d++) {
                assertEquals((double) expected[t][d], results[0].getDouble(0, t, d),
                        type + " width " + width + " output[0," + t + "," + d + "]");
            }
        }
    }

    /**
     * A hidden size wider than the 256 threads of a block: a thread takes more than one output dimension, and the routed
     * experts' [numExperts, hidden, hidden] weights are large. Every feature is 1 and every gate and up weight 1, so each
     * of the 5 intermediate columns is 300 * 300 = 90000 and output[d] = 90000 * sum_j down[j][d].
     */
    @ParameterizedTest
    @MethodSource("backendsAndTypes")
    public void testHiddenSizeWiderThanTheThreadBlock(Nd4jBackend backend, DataType type) {
        final int batch = 1, seqLen = 2, hidden = 300, intermediate = 5, numExperts = 2, topK = 1;
        final double[] x = new double[batch * seqLen * hidden];
        Arrays.fill(x, 1.0);
        final double[] gate = new double[hidden * intermediate];
        Arrays.fill(gate, 1.0);
        final double[] up = gate.clone();
        final double[] down = new double[intermediate * hidden];
        for (int j = 0; j < intermediate; j++) {
            for (int d = 0; d < hidden; d++) {
                down[j * hidden + d] = 1 + ((j + d) % 3);
            }
        }

        Nd4j.getRandom().setSeed(300);
        final INDArray[] results = Nd4j.exec(new MoeSharedExperts(array(type, x, batch, seqLen, hidden),
                Nd4j.randn(DataType.DOUBLE, hidden, numExperts).castTo(type), Nd4j.zeros(type, numExperts, hidden, hidden),
                array(type, gate, hidden, intermediate), array(type, up, hidden, intermediate),
                array(type, down, intermediate, hidden), numExperts, topK));
        for (int s = 0; s < seqLen; s++) {
            for (int d = 0; d < hidden; d++) {
                double sum = 0;
                for (int j = 0; j < intermediate; j++) {
                    sum += down[j * hidden + d];
                }
                assertEquals(90000.0 * sum, results[0].getDouble(0, s, d), type + " output[0," + s + "," + d + "]");
            }
        }
    }

    /**
     * Random data the exactness guard above does not pin: the shared expert tracks a double-precision reference of the
     * previous per-output-dimension formula within an explicit relative bound, for every type including HALF and
     * BFLOAT16 (whose AccT widening is exactly what distinguishes the current kernel from HEAD). The claim this pins is
     * the one the lane makes: the same association order ((gate dot) -> silu -> * up -> down sum) and the same
     * accumulator, not bit-for-bit equality with a host build -- the device's FMA contraction and exp differ from a
     * host build's, so the bound is relative and generous for the narrow types whose input rounding dominates.
     */
    @ParameterizedTest
    @MethodSource("backendsAndRandomTypes")
    public void testSharedExpertRandomDataTracksADoubleReference(Nd4jBackend backend, DataType type) {
        final int batch = 1, seqLen = 2, hidden = 5, numExperts = 2, topK = 1;
        final int width = 300;
        final int tokens = batch * seqLen;

        Nd4j.getRandom().setSeed(7000 + width);
        final INDArray input = Nd4j.randn(DataType.DOUBLE, batch, seqLen, hidden).muli(0.75).castTo(type);
        final INDArray gate = Nd4j.randn(DataType.DOUBLE, hidden, width).muli(0.5).castTo(type);
        final INDArray up = Nd4j.randn(DataType.DOUBLE, hidden, width).muli(0.5).castTo(type);
        final INDArray down = Nd4j.randn(DataType.DOUBLE, width, hidden).muli(0.5).castTo(type);
        final INDArray router = Nd4j.randn(DataType.DOUBLE, hidden, numExperts).muli(0.5).castTo(type);
        final INDArray experts = Nd4j.zeros(type, numExperts, hidden, hidden);

        final INDArray[] results = Nd4j.exec(new MoeSharedExperts(input, router, experts, gate, up, down,
                numExperts, topK));
        final INDArray output = results[0];

        // The reference of the previous formula, in double, from the SAME rounded inputs the op read (castTo(type)
        // first, back to double here), so only the kernel's accumulator and contraction differ from it.
        final INDArray inputD = input.castTo(DataType.DOUBLE);
        final INDArray gateD = gate.castTo(DataType.DOUBLE);
        final INDArray upD = up.castTo(DataType.DOUBLE);
        final INDArray downD = down.castTo(DataType.DOUBLE);
        for (int t = 0; t < tokens; t++) {
            for (int d = 0; d < hidden; d++) {
                final double[] x = new double[hidden];
                // input is [batch = 1, seqLen, hidden]: token t is (0, t), as the output is read below.
                for (int i = 0; i < hidden; i++) x[i] = inputD.getDouble(0, t, i);
                double reference = 0.0;
                for (int j = 0; j < width; j++) {
                    double gateVal = 0.0;
                    double upVal = 0.0;
                    for (int i = 0; i < hidden; i++) {
                        gateVal += x[i] * gateD.getDouble(i, j);
                        upVal += x[i] * upD.getDouble(i, j);
                    }
                    gateVal = gateVal / (1.0 + Math.exp(-gateVal));
                    reference += (gateVal * upVal) * downD.getDouble(j, d);
                }
                final double actual = output.getDouble(0, t, d);
                // HALF/BFLOAT16 inputs round the operands themselves: the relative bound is dominated by that
                // representation rounding, not by the kernel's association.
                final double relative = Math.abs(reference) < 1.0 ? Math.abs(reference) : 1.0;
                final double bound = type == DataType.DOUBLE ? 1e-9 : type == DataType.FLOAT ? 1e-4 : 4e-2;
                assertTrue(Math.abs(actual - reference) <= bound * relative,
                        type + " width " + width + " output[0," + t + "," + d + "]: " + actual
                                + " tracks the double reference " + reference + " within " + bound + " relative");
            }
        }
    }

    private static int numRoutedExpertsOf(int numExperts) {
        return numExperts;
    }
}
