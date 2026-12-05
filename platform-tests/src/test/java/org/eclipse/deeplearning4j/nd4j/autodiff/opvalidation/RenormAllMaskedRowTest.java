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
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A row of top_k_renorm / top_p_renorm with NO CANDIDATE - every column at or below the storage dtype's mask sentinel
 * (-inf for FLOAT and DOUBLE, the finite -65504 for HALF, -max for BFLOAT16) - renormalizes to NaN in every column, for
 * every dtype, on CPU and CUDA (ADR-0182, "Renormalization of an all-masked row").
 *
 * The softmax of such a row has no maximum to subtract. FLOAT and DOUBLE formed (-inf) - (-inf) = NaN; HALF and BFLOAT16,
 * whose sentinel is finite, formed exp(0) = 1 per column and returned a UNIFORM row of probabilities for tokens that were
 * all masked, and a HALF row of true -inf logits gave NaN where a row of -65504 gave the uniform row. One rule: NaN. A row
 * with a live column beside masked ones is unchanged, and a row holding a NaN logit is NaN (the softmax propagates it).
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class RenormAllMaskedRowTest extends BaseNd4jTestWithBackends {

    private static final DataType[] LOGIT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};

    private static final int VOCAB = 4;

    private static Stream<Arguments> backendsAndTypes() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(LOGIT_TYPES).map(type -> Arguments.of(backend, type)));
    }

    /** The value every sampler filter stage stores into a masked column of a {@code type} buffer. */
    private static double sentinelOf(DataType type) {
        return SampledTokenContract.maskSentinel(type);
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

    /**
     * The output types the descriptor admits for logits of {@code logitsType}: its own and the wider floating ones (the
     * row is converted when the output's type is another one).
     */
    private static DataType[] outputTypes(DataType logitsType) {
        switch (logitsType) {
            case DOUBLE:
                return new DataType[]{DataType.DOUBLE};
            case FLOAT:
                return new DataType[]{DataType.FLOAT, DataType.DOUBLE};
            default:
                return new DataType[]{logitsType, DataType.FLOAT, DataType.DOUBLE};
        }
    }

    private static INDArray logitsOf(DataType type, double[][] rows) {
        final INDArray logits = Nd4j.createFromArray(rows).castTo(type);
        for (int r = 0; r < rows.length; r++) {
            final double[] stored = logits.getRow(r).castTo(DataType.DOUBLE).toDoubleVector();
            for (int c = 0; c < rows[r].length; c++) {
                if (!Double.isNaN(rows[r][c])) {
                    assertEquals(rows[r][c], stored[c], 0.0, "row " + r + " column " + c + " as stored in " + type);
                }
            }
        }
        return logits;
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
        Nd4j.getExecutioner().commit();
        return out.rank() == 1 ? new double[][]{out.castTo(DataType.DOUBLE).toDoubleVector()}
                : out.castTo(DataType.DOUBLE).toDoubleMatrix();
    }

    private static void assertAllNaN(String what, double[] row) {
        for (int c = 0; c < row.length; c++) {
            assertTrue(Double.isNaN(row[c]), what + " column " + c + " must be NaN, got " + Arrays.toString(row));
        }
    }

    /** Every (op, parameter) pair of the contract: top-k with a k inside, at and past the vocabulary, and top-p. */
    private interface RowCheck {
        void check(String what, double[][] actual);
    }

    private static void forEveryOpAndOutputType(DataType type, INDArray logits, RowCheck check) {
        for (DataType outputType : outputTypes(type)) {
            for (int k : new int[]{1, 2, VOCAB - 1, VOCAB, VOCAB + 5}) {
                check.check("top_k_renorm " + type + "->" + outputType + " k=" + k,
                        renorm("top_k_renorm", logits, outputType, k, 0.0));
            }
            for (double p : new double[]{0.5, 0.95, 1.0}) {
                check.check("top_p_renorm " + type + "->" + outputType + " p=" + p,
                        renorm("top_p_renorm", logits, outputType, 0, p));
            }
        }
    }

    /**
     * A row of the dtype's own sentinel is NaN. For HALF and BFLOAT16 that sentinel is finite, so it is the row that used
     * to come back uniform (1/4 per column); for FLOAT and DOUBLE it is -inf.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("backendsAndTypes")
    public void testRowOfTheDtypeSentinelIsNaN(Nd4jBackend backend, DataType type) {
        final double s = sentinelOf(type);
        final INDArray logits = logitsOf(type, new double[][]{{s, s, s, s}, {s, s, s, s}});
        forEveryOpAndOutputType(type, logits, (what, actual) -> {
            assertEquals(2, actual.length, what + ": rows");
            for (int r = 0; r < actual.length; r++) {
                assertAllNaN(what + " row " + r, actual[r]);
            }
        });
    }

    /** A row of true -inf logits is NaN at every dtype: for HALF and BFLOAT16 it is masked just as the finite sentinel is. */
    @ParameterizedTest(name = "{1}")
    @MethodSource("backendsAndTypes")
    public void testRowOfNegativeInfinityIsNaN(Nd4jBackend backend, DataType type) {
        final double inf = Double.NEGATIVE_INFINITY;
        final INDArray logits = logitsOf(type, new double[][]{{inf, inf, inf, inf}, {inf, inf, inf, inf}});
        forEveryOpAndOutputType(type, logits, (what, actual) -> {
            for (int r = 0; r < actual.length; r++) {
                assertAllNaN(what + " row " + r, actual[r]);
            }
        });
    }

    /** A row of the sentinel and -inf together has no candidate either. */
    @ParameterizedTest(name = "{1}")
    @MethodSource("backendsAndTypes")
    public void testRowOfSentinelAndNegativeInfinityIsNaN(Nd4jBackend backend, DataType type) {
        final double s = sentinelOf(type);
        final double inf = Double.NEGATIVE_INFINITY;
        final INDArray logits = logitsOf(type, new double[][]{{s, inf, s, inf}, {inf, s, inf, s}});
        forEveryOpAndOutputType(type, logits, (what, actual) -> {
            for (int r = 0; r < actual.length; r++) {
                assertAllNaN(what + " row " + r, actual[r]);
            }
        });
    }

    /**
     * An all-masked row beside rows that have candidates, in one batch: only the all-masked row is NaN, the others are
     * the softmax of their live logits with the masked columns exactly 0 (a live maximum is unaffected by the rule),
     * and a row holding a NaN logit is NaN.
     */
    @ParameterizedTest(name = "{1}")
    @MethodSource("backendsAndTypes")
    public void testOnlyTheRowWithoutACandidateIsNaN(Nd4jBackend backend, DataType type) {
        final double s = sentinelOf(type);
        final double e = Math.exp(1.0);
        final double high = e / (1.0 + e);      // softmax over the two live logits (1, 2)
        final double low = 1.0 / (1.0 + e);
        final double[][] rows = {{s, s, s, s}, {1.0, 2.0, s, s}, {s, 1.0, s, 2.0}, {Double.NaN, 1.0, 2.0, 3.0}};
        final INDArray logits = logitsOf(type, rows);
        final double tolerance = toleranceOf(type);
        for (DataType outputType : outputTypes(type)) {
            final double outputTolerance = Math.max(tolerance, toleranceOf(outputType));
            // k, p reach every live column (a k at or past the number of live columns, p = 1)
            for (int k : new int[]{VOCAB, VOCAB + 5}) {
                final String what = "top_k_renorm " + type + "->" + outputType + " k=" + k;
                final double[][] actual = renorm("top_k_renorm", logits, outputType, k, 0.0);
                assertOnlyTheEmptyRowIsNaN(what, actual, low, high, outputTolerance);
            }
            final String what = "top_p_renorm " + type + "->" + outputType + " p=1.0";
            assertOnlyTheEmptyRowIsNaN(what, renorm("top_p_renorm", logits, outputType, 0, 1.0), low, high,
                    outputTolerance);
        }
    }

    private static void assertOnlyTheEmptyRowIsNaN(String what, double[][] actual, double low, double high,
                                                    double tolerance) {
        assertEquals(4, actual.length, what + ": rows");
        assertAllNaN(what + " row 0 (every column masked)", actual[0]);
        assertArrayEquals(new double[]{low, high, 0.0, 0.0}, actual[1], tolerance,
                what + " row 1 " + Arrays.toString(actual[1]));
        assertArrayEquals(new double[]{0.0, low, 0.0, high}, actual[2], tolerance,
                what + " row 2 " + Arrays.toString(actual[2]));
        // the masked columns of a row with candidates weigh exactly 0, not a clamped exp(-88)
        assertTrue(actual[1][2] == 0.0 && actual[1][3] == 0.0, what + " row 1 masked columns: " + Arrays.toString(actual[1]));
        assertTrue(actual[2][0] == 0.0 && actual[2][2] == 0.0, what + " row 2 masked columns: " + Arrays.toString(actual[2]));
        assertAllNaN(what + " row 3 (a NaN logit propagates)", actual[3]);
    }

    /** The same rule for a rank 1 logits vector. */
    @ParameterizedTest(name = "{1}")
    @MethodSource("backendsAndTypes")
    public void testRankOneRowWithoutACandidateIsNaN(Nd4jBackend backend, DataType type) {
        final double s = sentinelOf(type);
        final INDArray logits = Nd4j.createFromArray(new double[]{s, s, s, s}).castTo(type);
        for (DataType outputType : outputTypes(type)) {
            for (int k : new int[]{2, VOCAB + 5}) {
                assertAllNaN("top_k_renorm rank 1 " + type + "->" + outputType + " k=" + k,
                        renorm("top_k_renorm", logits, outputType, k, 0.0)[0]);
            }
            assertAllNaN("top_p_renorm rank 1 " + type + "->" + outputType,
                    renorm("top_p_renorm", logits, outputType, 0, 0.9)[0]);
        }
    }
}
