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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RelativePositionBias;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The ALiBi mode of relative_position_bias takes its sequence length from input 0: a rank-0 scalar's VALUE is the
 * sequence length (the documented meaning; the shape used to be a fixed 512 whatever the scalar held), and a tensor of
 * rank 1 or more keeps the first-extent semantics. Because the output extent depends on that value the op declares
 * input 0 as a shape-value input and carries OP_TRAIT_VALUE_DEPENDENT_SHAPE.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
@DisplayName("relative_position_bias ALiBi sequence length")
public class TestRelativePositionBiasAlibiSequenceLength extends BaseOpValidation {

    @Override
    public long getTimeoutMilliseconds() {
        return 90000L;
    }

    /** helpers/relative_position_bias.h alibiSlopes: base = powf(2, -8 / numHeads), slope[h] = (float) pow(base, h + 1). */
    private static float[] alibiSlopes(int numHeads) {
        float base = (float) Math.pow(2.0, (double) (-8.0f / (float) numHeads));
        float[] slopes = new float[numHeads];
        for (int h = 0; h < numHeads; h++) {
            slopes[h] = (float) Math.pow((double) base, (double) (h + 1));
        }
        return slopes;
    }

    /** Element (h, i, j) of the ALiBi output is slope[h] * (j - i), a SIGNED distance. */
    private static void assertAlibi(INDArray actual, int numHeads, int seqLen, String message) {
        assertArrayEquals(new long[]{numHeads, seqLen, seqLen}, actual.shape(), message + ": output shape");
        float[] slopes = alibiSlopes(numHeads);
        INDArray values = actual.castTo(DataType.DOUBLE);
        for (int h = 0; h < numHeads; h++) {
            for (int i = 0; i < seqLen; i++) {
                for (int j = 0; j < seqLen; j++) {
                    double expected = (double) slopes[h] * (j - i);
                    double got = values.getDouble(h, i, j);
                    assertEquals(expected, got, 1e-5 * Math.max(1.0, Math.abs(expected)),
                            message + ": element (" + h + "," + i + "," + j + ")");
                }
            }
        }
    }

    private static INDArray alibi(INDArray sequenceLength, int numHeads) {
        return Nd4j.exec(new RelativePositionBias(sequenceLength, numHeads, true))[0];
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("a scalar input's VALUE is the sequence length, whatever its dtype")
    public void testScalarValueIsTheSequenceLength(Nd4jBackend backend) {
        int numHeads = 4;
        int seqLen = 7;
        for (DataType type : new DataType[]{DataType.INT32, DataType.INT64, DataType.FLOAT, DataType.DOUBLE}) {
            INDArray sequenceLength = Nd4j.scalar(type, seqLen);
            assertEquals(0, sequenceLength.rank(), "the sequence length is a rank-0 scalar for " + type);
            INDArray output = alibi(sequenceLength, numHeads);
            // the output is floating: the input's type when it is floating, FLOAT32 otherwise
            DataType expectedType = type.isFPType() ? type : DataType.FLOAT;
            assertEquals(expectedType, output.dataType(), "output type for a " + type + " sequence length");
            assertAlibi(output, numHeads, seqLen, "scalar " + type);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("the scalar's value, not a default, sizes the output: different values, different shapes")
    public void testDifferentScalarValuesGiveDifferentShapes(Nd4jBackend backend) {
        int numHeads = 3;
        long[] previous = null;
        for (int seqLen : new int[]{3, 5, 11, 2}) {
            INDArray output = alibi(Nd4j.scalar(DataType.INT32, seqLen), numHeads);
            assertArrayEquals(new long[]{numHeads, seqLen, seqLen}, output.shape(), "sequence length " + seqLen);
            assertNotEquals(512, output.size(1), "the scalar's value is never replaced by a default of 512");
            assertTrue(previous == null || previous[1] != output.size(1), "each value gives its own shape");
            previous = output.shape();
            assertAlibi(output, numHeads, seqLen, "sequence length " + seqLen);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("a tensor input of rank 1 or more keeps the first-extent semantics")
    public void testTensorInputKeepsTheFirstExtent(Nd4jBackend backend) {
        int numHeads = 2;
        // rank 1: its first extent (not its values) is the sequence length
        assertAlibi(alibi(Nd4j.zeros(DataType.FLOAT, 6), numHeads), numHeads, 6, "rank 1");
        // rank 2: the first extent again
        assertAlibi(alibi(Nd4j.zeros(DataType.FLOAT, 5, 3), numHeads), numHeads, 5, "rank 2");
        // a one-element VECTOR is not a scalar: its first extent is 1 whatever it holds
        INDArray oneElementVector = Nd4j.createFromArray(new float[]{9.0f});
        assertEquals(1, oneElementVector.rank(), "a one-element vector has rank 1");
        assertAlibi(alibi(oneElementVector, numHeads), numHeads, 1, "one-element vector holding 9");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("a negative sequence length is rejected")
    public void testNegativeSequenceLengthIsRejected(Nd4jBackend backend) {
        assertThrows(RuntimeException.class, () -> alibi(Nd4j.scalar(DataType.INT32, -3), 4));
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("learned mode is unchanged: a payload-sized table sizes the output from the iArgs only")
    public void testLearnedModeIsUnchanged(Nd4jBackend backend) {
        int numHeads = 2;
        int windowSize = 3;
        int rows = (2 * windowSize - 1) * (2 * windowSize - 1);
        INDArray table = Nd4j.rand(DataType.FLOAT, rows, numHeads);
        INDArray output = Nd4j.exec(new RelativePositionBias(table, numHeads, windowSize))[0];
        int area = windowSize * windowSize;
        assertArrayEquals(new long[]{numHeads, area, area}, output.shape(), "learned output shape");
        int span = 2 * windowSize - 1;
        for (int h = 0; h < numHeads; h++) {
            for (int i = 0; i < area; i++) {
                for (int j = 0; j < area; j++) {
                    int rowDiff = i / windowSize - j / windowSize + windowSize - 1;
                    int colDiff = i % windowSize - j % windowSize + windowSize - 1;
                    assertEquals(table.getFloat(rowDiff * span + colDiff, h), output.getFloat(h, i, j), 0.0f,
                            "learned element (" + h + "," + i + "," + j + ")");
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    @DisplayName("the op is value-dependent and only a tiny sequence-length scalar is a shape-value control input")
    public void testValueDependentShapeIsResolvedPerWiring(Nd4jBackend backend) {
        String op = "relative_position_bias";
        assertTrue(OpTraits.has(op, OpTraits.VALUE_DEPENDENT_SHAPE),
                "the ALiBi sequence-length scalar sizes the output, so the op is value dependent");
        // one input (the sequence length) and the three iArgs {numHeads, windowSize, useAlibi}
        assertTrue(OpTraits.shapeDependsOnInputValues(op, 1, 3), "the per-wiring answer for the scalar wiring");
        assertTrue(OpTraits.isShapeValueControlInput(op, 0, 1, 3, new boolean[0], DataType.INT32, 1),
                "a scalar INT32 sequence length is a shape-value control input");
        assertTrue(OpTraits.isShapeValueControlInput(op, 0, 1, 3, new boolean[0], DataType.FLOAT, 1),
                "a scalar FLOAT sequence length is a shape-value control input");
        // a learned-bias table is payload sized and floating: its values never enter the shape key
        assertFalse(OpTraits.isShapeValueControlInput(op, 0, 1, 3, new boolean[0], DataType.FLOAT, 25 * 12),
                "a payload-sized floating-point bias table is not a control input");
    }
}
