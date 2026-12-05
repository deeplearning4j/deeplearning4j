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

import org.eclipse.deeplearning4j.llm.generation.sampling.SampledTokenContract;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopKSample;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GpuTopPSample;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A masked logit given as the FINITE mask sentinel of its storage type weighs exactly 0 in every weight rule of the
 * token-sampling ops, the way a -inf logit does.
 *
 * Every sampler stage (the penalty/filter stores, applyTokenSampleMask, stop-token suppression) masks a column by
 * storing {@code -DataTypeUtils::maskSentinelOrMax<T>()}: -inf for FLOAT and DOUBLE but the finite -65504 for HALF and
 * -max for BFLOAT16 ({@link SampledTokenContract#maskSentinel}). The weight functions of the standalone draws
 * (gpu_top_k_sample, gpu_top_p_sample: tokenSampleWeight) and of the renormalization ops (top_k_renorm, top_p_renorm:
 * renormWeight) recognised only -inf: a HALF/BFLOAT16 sentinel was an ordinary logit, whose distance to the row maximum
 * sd_exp clamps to [-88, 88], so it weighed exp(-88) at the default temperature (a draw at u = 0 landed on it) and
 * anything up to 0.94 at a temperature that scaled it towards 0. A row of only sentinels weighed 1 per column. The
 * decision is made on the RAW logit against the storage type's own sentinel, because the scaled value cannot tell
 * (-65504 / 1e6 is -0.07), and there is no magic threshold: the value one step above the sentinel is a live logit.
 * The greedy selection starts its scan at that sentinel too, so a HALF/BFLOAT16 row of sentinels has no candidate.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class TokenSampleFiniteSentinelContractTest extends BaseNd4jTestWithBackends {

    private static final DataType[] LOGIT_TYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT};

    /** The draws of one batch: row b is sampled at uniformValues[b]. */
    private static final float[] UNIFORM_VALUES = {0.0f, 0.2f, 0.7f, 0.9999f};

    /** The value every sampler filter stage stores into a masked column of a {@code type} buffer. */
    private static double sentinelOf(DataType type) {
        return SampledTokenContract.maskSentinel(type);
    }

    /** The lowest value of {@code type} that is not masked: one step above the sentinel (-FLT_MAX for FLOAT). */
    private static double lowestLiveOf(DataType type) {
        return SampledTokenContract.clampUnmaskedStore(-Double.MAX_VALUE, type);
    }

    /** The absolute tolerance of a probability stored in {@code type}. */
    private static double toleranceOf(DataType type) {
        switch (type) {
            case HALF:
                return 2.0e-3;
            case BFLOAT16:
                return 1.0e-2;
            default:
                return 1.0e-5;
        }
    }

    private static double[] storedRow(INDArray logits, int row) {
        return logits.getRow(row).castTo(DataType.DOUBLE).toDoubleVector();
    }

    /** {@code rows} logits rows of {@code type}, each holding {@code row}; every value is exact in the type. */
    private static INDArray logitsOf(DataType type, int rows, double[] row) {
        double[][] values = new double[rows][];
        for (int r = 0; r < rows; r++) {
            values[r] = row;
        }
        INDArray logits = Nd4j.createFromArray(values).castTo(type);
        for (int r = 0; r < rows; r++) {
            assertArrayEquals(row, storedRow(logits, r), "row " + r + " as stored in " + type);
        }
        return logits;
    }

    private static void assertExactlyZero(double value, String what) {
        assertTrue(value == 0.0, what + " must weigh exactly 0, got " + value);
    }

    /**
     * The draw of one row at {@code u}, {token, probability}, by the rule of token_sample.h tokenSampleDraw: a column
     * at or below the sentinel of {@code type} weighs 0, the others exp(scaled - rowMax); top-k keeps the weights that
     * reach the topK-th largest positive one (all when fewer are positive); the token is the first kept one, in
     * vocabulary order, whose cumulative weight exceeds u times the kept total (the last when rounding leaves none); a row
     * without a kept token yields token 0 with probability 0.
     */
    private static double[] drawOracle(double[] stored, DataType type, double temperature, int topK, double u) {
        final int vocab = stored.length;
        final double sentinel = sentinelOf(type);
        final double invTemp = temperature > 0.0 ? 1.0 / temperature : 1.0;
        double rowMax = Double.NEGATIVE_INFINITY;
        for (double value : stored) {
            if (!(value <= sentinel)) {
                rowMax = Math.max(rowMax, value * invTemp);
            }
        }
        final double[] weight = new double[vocab];
        for (int v = 0; v < vocab; v++) {
            weight[v] = stored[v] <= sentinel ? 0.0 : Math.exp(stored[v] * invTemp - rowMax);
        }
        double threshold = 0.0;
        if (topK > 0 && topK < vocab) {
            double[] positive = Arrays.stream(weight).filter(w -> w > 0.0).sorted().toArray();
            if (positive.length >= topK) {
                threshold = positive[positive.length - topK];
            }
        }
        double total = 0.0;
        int last = -1;
        for (int v = 0; v < vocab; v++) {
            if (weight[v] > 0.0 && weight[v] >= threshold) {
                total += weight[v];
                last = v;
            }
        }
        if (last < 0) {
            return new double[]{0.0, 0.0};
        }
        final double target = u * total;
        double cumulative = 0.0;
        int token = last;
        for (int v = 0; v < last; v++) {
            if (weight[v] > 0.0 && weight[v] >= threshold) {
                cumulative += weight[v];
                if (cumulative > target) {
                    token = v;
                    break;
                }
            }
        }
        return new double[]{token, weight[token] / total};
    }

    /** Every row of a draw lands on the oracle's token with the oracle's probability, never on a masked column. */
    private static void assertDrawsOfTheOracle(String what, INDArray[] out, DataType type, double[] row,
                                               double temperature, int topK) {
        assertEquals(DataType.INT64, out[0].dataType(), what + ": token type");
        assertEquals(type, out[1].dataType(), what + ": the probabilities have the logits' type");
        final long[] tokens = out[0].toLongVector();
        final double[] probabilities = out[1].castTo(DataType.DOUBLE).toDoubleVector();
        assertEquals(UNIFORM_VALUES.length, tokens.length, what + ": one token per row");
        for (int b = 0; b < UNIFORM_VALUES.length; b++) {
            final double[] expected = drawOracle(row, type, temperature, topK, UNIFORM_VALUES[b]);
            final String at = what + " u=" + UNIFORM_VALUES[b];
            assertEquals((long) expected[0], tokens[b], at + ": token");
            assertEquals(expected[1], probabilities[b], toleranceOf(type), at + ": probability");
            if (expected[1] > 0.0) {
                assertTrue(!(row[(int) tokens[b]] <= sentinelOf(type)),
                        at + ": drew the masked column " + tokens[b]);
            }
        }
    }

    /** The rows of the draw tests: the masked column first (u = 0 landed on it), last, twice among live ones, all masked. */
    private static double[][] drawRows(DataType type) {
        final double s = sentinelOf(type);
        return new double[][]{{s, 3.0, 1.0}, {1.0, 3.0, s}, {s, 3.0, 1.0, 2.0, s}, {s, s, s}};
    }

    // ------------------------------------------------------------------------------------------------------------
    // gpu_top_k_sample / gpu_top_p_sample: tokenSampleWeight
    // ------------------------------------------------------------------------------------------------------------

    // The temperatures 0.7 and 1.0 leave the sentinel far below the row maximum (exp(-88) at best: a draw at u = 0 used
    // to land on it) and 1e6 scales it to -0.07 (HALF), where its weight used to be 0.94. The ks reach into the masked
    // columns (3 and 4 keep the whole row of the 3 and the 5 columns, 2 keeps the live ones) or past the vocabulary.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopKDrawGivesAMaskedColumnNoWeight(Nd4jBackend backend) {
        final INDArray uniforms = Nd4j.createFromArray(UNIFORM_VALUES);
        for (DataType type : LOGIT_TYPES) {
            for (double[] row : drawRows(type)) {
                final INDArray logits = logitsOf(type, UNIFORM_VALUES.length, row);
                for (double temperature : new double[]{1.0, 0.7, 1.0e6}) {
                    for (int k : new int[]{0, 2, 3, 4, 9}) {
                        final INDArray[] out = Nd4j.exec(new GpuTopKSample(logits, uniforms, k, temperature));
                        assertDrawsOfTheOracle("gpu_top_k_sample " + type + " row=" + Arrays.toString(row)
                                + " T=" + temperature + " k=" + k, out, type, row, temperature, k);
                    }
                }
            }
        }
    }

    // p = 1 keeps every token of positive weight: the same weights, a different op.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTopPDrawGivesAMaskedColumnNoWeight(Nd4jBackend backend) {
        final INDArray uniforms = Nd4j.createFromArray(UNIFORM_VALUES);
        for (DataType type : LOGIT_TYPES) {
            for (double[] row : drawRows(type)) {
                final INDArray logits = logitsOf(type, UNIFORM_VALUES.length, row);
                for (double temperature : new double[]{1.0, 0.7, 1.0e6}) {
                    final INDArray[] out = Nd4j.exec(new GpuTopPSample(logits, uniforms, 1.0, temperature));
                    assertDrawsOfTheOracle("gpu_top_p_sample " + type + " row=" + Arrays.toString(row)
                            + " T=" + temperature + " p=1", out, type, row, temperature, 0);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // greedy selection
    // ------------------------------------------------------------------------------------------------------------

    // The scan starts at the sentinel of the STORAGE type, not at -inf: a HALF/BFLOAT16 sentinel is never a candidate, so
    // a row of them has none (token 0, probability 0) instead of "candidate 0 with probability 1".
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGreedySelectionNeverTakesAMaskedColumn(Nd4jBackend backend) {
        for (DataType type : LOGIT_TYPES) {
            final double s = sentinelOf(type);
            final double live = lowestLiveOf(type);
            final double[][] rows = {
                    {s, s, -5.0, s},       // one candidate, however negative
                    {s, s, s, s},          // no candidate
                    {s, live, s, s},       // the value one step above the sentinel is a candidate
                    {2.0, 2.0, s, 1.0},    // exact ties keep the lowest index
                    {s, 4.0, 4.0, s},      // ... after a masked column too
            };
            final long[] expectedTokens = {2, 0, 1, 0, 1};
            final double[] expectedProbabilities = {1.0, 0.0, 1.0, 1.0, 1.0};
            final INDArray logits = Nd4j.createFromArray(rows).castTo(type);
            for (int r = 0; r < rows.length; r++) {
                assertArrayEquals(rows[r], storedRow(logits, r), "row " + r + " as stored in " + type);
            }

            final INDArray[] topK = Nd4j.exec(new GpuTopKSample(logits, (INDArray) null, 0, 0.0));
            final INDArray[] topP = Nd4j.exec(new GpuTopPSample(logits, (INDArray) null, 0.0, 0.0));
            final String[] names = {"gpu_top_k_sample", "gpu_top_p_sample"};
            final INDArray[][] results = {topK, topP};
            for (int op = 0; op < results.length; op++) {
                final long[] tokens = results[op][0].toLongVector();
                final double[] probabilities = results[op][1].castTo(DataType.DOUBLE).toDoubleVector();
                for (int r = 0; r < rows.length; r++) {
                    final String at = names[op] + " greedy " + type + " row=" + Arrays.toString(rows[r]);
                    assertEquals(expectedTokens[r], tokens[r], at + ": token");
                    assertEquals(expectedProbabilities[r], probabilities[r], 0.0, at + ": probability");
                }
            }
        }
    }

    // The sentinel is a property of the storage type, not a numeric threshold: -65504 masks a HALF column but is an
    // ordinary value of FLOAT (whose sentinel is -inf) and of BFLOAT16 (whose is -max), and so is FLOAT's -FLT_MAX.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testTheSentinelIsThatOfTheStorageType(Nd4jBackend backend) {
        for (DataType type : LOGIT_TYPES) {
            final INDArray logits = Nd4j.createFromArray(new double[][]{{-65504.0, -65504.0}}).castTo(type);
            final INDArray[] out = Nd4j.exec(new GpuTopKSample(logits, (INDArray) null, 0, 0.0));
            final boolean masked = type == DataType.HALF;
            assertEquals(0L, out[0].getLong(0), "greedy " + type + " token over two -65504 logits");
            assertEquals(masked ? 0.0 : 1.0, out[1].getDouble(0), 0.0,
                    "greedy " + type + " probability over two -65504 logits: a candidate unless it is the sentinel");
        }

        final INDArray floatLogits = Nd4j.createFromArray(
                new float[][]{{Float.NEGATIVE_INFINITY, -Float.MAX_VALUE, Float.NEGATIVE_INFINITY}});
        final INDArray[] floatOut = Nd4j.exec(new GpuTopKSample(floatLogits, (INDArray) null, 0, 0.0));
        assertEquals(1L, floatOut[0].getLong(0), "greedy FLOAT picks -FLT_MAX, which is not its sentinel");
        assertEquals(1.0, floatOut[1].getDouble(0), 0.0, "greedy FLOAT probability of -FLT_MAX");
    }

    // ------------------------------------------------------------------------------------------------------------
    // top_k_renorm / top_p_renorm: renormWeight
    // ------------------------------------------------------------------------------------------------------------

    private static DataType[] renormOutputTypes(DataType logitsType) {
        // the descriptor admits any floating output type: the row is converted when the output's type is another one
        return logitsType == DataType.FLOAT
                ? new DataType[]{DataType.FLOAT, DataType.DOUBLE}
                : new DataType[]{logitsType, DataType.FLOAT, DataType.DOUBLE};
    }

    private static double[][] renorm(String op, INDArray logits, DataType outputType, int k, double p) {
        final INDArray out = Nd4j.create(outputType, logits.shape());
        final DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op)
                .addInputs(logits).addOutputs(out);
        if ("top_k_renorm".equals(op)) {
            builder.addIntegerArguments(k);
        } else {
            builder.addFloatingPointArguments(p);
        }
        Nd4j.exec(builder.build());
        return out.castTo(DataType.DOUBLE).toDoubleMatrix();
    }

    // A masked column has probability exactly 0 and the live ones are the softmax of the live logits: with the maximum
    // outside a k that reaches into the masked tokens (3) or past the vocabulary (4, 9) and in a nucleus (0.95), and with
    // the masked columns first, last and between. HALF and BFLOAT16 logits are checked into FLOAT and DOUBLE outputs, where
    // the exp(-88) a sentinel used to weigh is representable instead of rounding away.
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testRenormGivesAMaskedColumnExactlyZero(Nd4jBackend backend) {
        final double e = Math.exp(1.0);
        final double high = e / (1.0 + e);      // softmax over the two live logits (1, 2)
        final double low = 1.0 / (1.0 + e);
        final double[][] expected = {{low, high, 0.0, 0.0}, {0.0, 0.0, low, high}, {0.0, low, 0.0, high}};
        for (DataType type : LOGIT_TYPES) {
            final double s = sentinelOf(type);
            final double[][] rows = {{1.0, 2.0, s, s}, {s, s, 1.0, 2.0}, {s, 1.0, s, 2.0}};
            final INDArray logits = Nd4j.createFromArray(rows).castTo(type);
            for (int r = 0; r < rows.length; r++) {
                assertArrayEquals(rows[r], storedRow(logits, r), "row " + r + " as stored in " + type);
            }
            for (DataType outputType : renormOutputTypes(type)) {
                final double tolerance = outputType == DataType.HALF ? 1.0e-3 : toleranceOf(outputType);
                for (int k : new int[]{2, 3, 4, 9}) {
                    assertRenormRows("top_k_renorm " + type + "->" + outputType + " k=" + k, expected, tolerance,
                            renorm("top_k_renorm", logits, outputType, k, 0.0), rows, type);
                }
                for (double p : new double[]{1.0, 0.95}) {
                    assertRenormRows("top_p_renorm " + type + "->" + outputType + " p=" + p, expected, tolerance,
                            renorm("top_p_renorm", logits, outputType, 0, p), rows, type);
                }
            }
        }
    }

    private static void assertRenormRows(String what, double[][] expected, double tolerance, double[][] actual,
                                         double[][] logitRows, DataType type) {
        assertEquals(expected.length, actual.length, what + ": rows");
        for (int r = 0; r < expected.length; r++) {
            assertArrayEquals(expected[r], actual[r], tolerance, what + " row " + r + " " + Arrays.toString(actual[r]));
            for (int c = 0; c < expected[r].length; c++) {
                if (logitRows[r][c] <= sentinelOf(type)) {
                    assertExactlyZero(actual[r][c], what + " row " + r + " column " + c);
                }
            }
        }
    }
}
