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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * reverse, reverse_bp and reverse_sequence store with value conversion (ADR-0166, "Movement into another dtype"). Their
 * kernels dispatch on the source's dtype and used to write that type through an output of another dtype: a narrower
 * output overran its buffer, an equal width reinterpreted the bits. Each value case here is compared with the same
 * reverse in the source's own dtype, cast to the output's dtype; an output that a narrower-than-source write would
 * overrun sits at the head of a larger buffer whose tail holds a canary.
 *
 * <p>Expected state before the fix: RED. The FP8 witnesses either overrun (canary, values) or, without the input-role
 * carrier, refuse the byte-viewed FP8 axes; the integer cases return reinterpreted bits; the string calls throw inside
 * the body (or write a FLOAT32 gradient into a string output) rather than being refused at admission, and reverse_bp of
 * strings throws. With the fix: GREEN.
 */
@NativeTag
public class ReverseConvertAtStoreTest extends BaseNd4jTestWithBackends {

    /** Exact in FLOAT32, e4m3 and e5m2, so every conversion below is exact. */
    private static final float[] VALUES = {1.0f, -1.5f, 2.0f, 3.0f, -0.5f, 0.75f};
    private static final double FP8_CANARY = 0.5;
    private static final double INT_CANARY = 77;
    /** validateDataTypes' text for an inheriting output that differs in being a string from an input the op moves. */
    private static final String STRING_KIND_MISMATCH = "the output and an input the op moves differ in being strings";

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reverseStoresIntoAnOutputTypedLikeItsAxes(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1.5f, -2.25f, 3.75f, -4.5f, 5.25f, -6.75f).reshape('c', 2, 3);
        INDArray out = Nd4j.create(DataType.INT32, 2, 3);
        Nd4j.exec(DynamicCustomOp.builder("reverse").addInputs(x, Nd4j.createFromArray(1)).addOutputs(out).build());
        assertArrayEquals(values(reversedAlongAxis1(x).castTo(DataType.INT32)), values(out), 0.0,
                "reverse of FLOAT32 x along INT32 axes {1} into an INT32 output is cast(reverse(x))");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reverseBpStoresAFloat32GradientIntoAnFp8Output(Nd4jBackend backend) {
        INDArray x = grid();
        INDArray axes = Nd4j.createFromArray(1.0f).castTo(DataType.FLOAT8);
        INDArray eps = grid();
        INDArray backing = padded(DataType.FLOAT8, FP8_CANARY);
        INDArray out = head(backing);
        Nd4j.exec(DynamicCustomOp.builder("reverse_bp").addInputs(x, axes, eps).addOutputs(out).build());
        assertArrayEquals(values(reversedAlongAxis1(eps).castTo(DataType.FLOAT8)), values(out), 0.0,
                "reverse_bp of a FLOAT32 eps into an FP8 output is reverse(eps) rounded to FP8");
        assertCanary(backing, FP8_CANARY, "reverse_bp FLOAT32 eps into an FP8 output");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reverseBpFrameworkOutputTakesXsDtype(Nd4jBackend backend) {
        INDArray x = grid().castTo(DataType.FLOAT8);
        INDArray eps = grid();
        INDArray[] result =
                Nd4j.exec(DynamicCustomOp.builder("reverse_bp").addInputs(x, eps).addIntegerArguments(1).build());
        assertEquals(DataType.FLOAT8, result[0].dataType(), "the shape function gives the output x's dtype");
        assertArrayEquals(values(reversedAlongAxis1(eps).castTo(DataType.FLOAT8)), values(result[0]), 0.0,
                "reverse_bp of a FLOAT32 eps into its framework-allocated FP8 output");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reverseBpConvertsE4m3IntoE5m2(Nd4jBackend backend) {
        INDArray x = grid().castTo(DataType.FLOAT8_E5M2);
        INDArray eps = grid().castTo(DataType.FLOAT8);
        INDArray out = Nd4j.create(DataType.FLOAT8_E5M2, 2, 3);
        Nd4j.exec(DynamicCustomOp.builder("reverse_bp").addInputs(x, Nd4j.createFromArray(1), eps).addOutputs(out)
                .build());
        assertArrayEquals(values(reversedAlongAxis1(grid()).castTo(DataType.FLOAT8_E5M2)), values(out), 0.0,
                "an e4m3 eps reaches an e5m2 output by value, not as e4m3 codes");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reverseSequenceStoresFloat64IntoAnInt32Output(Nd4jBackend backend) {
        INDArray x = Nd4j.createFromArray(1.5, -2.5, 3.25, 4.75, -5.5, 6.25).reshape('c', 2, 3);
        INDArray seqLengths = Nd4j.createFromArray(3, 2);
        INDArray backing = padded(DataType.INT32, INT_CANARY);
        INDArray out = head(backing);
        Nd4j.exec(DynamicCustomOp.builder("reverse_sequence").addInputs(x, seqLengths).addIntegerArguments(1, 0)
                .addOutputs(out).build());
        INDArray reference = Nd4j.exec(DynamicCustomOp.builder("reverse_sequence").addInputs(x, seqLengths)
                .addIntegerArguments(1, 0).build())[0];
        assertArrayEquals(values(reference.castTo(DataType.INT32)), values(out), 0.0,
                "reverse_sequence of FLOAT64 x into an INT32 output is cast(reverse_sequence(x))");
        assertCanary(backing, INT_CANARY, "reverse_sequence FLOAT64 into an INT32 output");
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void stringsAndNumbersMeetOnlyAtAdmission(Nd4jBackend backend) {
        String[] text = {"a", "b", "c", "d", "e", "f"};
        String[] reversedText = {"c", "b", "a", "f", "e", "d"};

        INDArray x = strings(text, DataType.UTF8, 2, 3);
        try {
            Nd4j.exec(DynamicCustomOp.builder("reverse").addInputs(x, Nd4j.createFromArray(1))
                    .addOutputs(Nd4j.create(DataType.INT32, 2, 3)).build());
            fail("reverse of a string tensor into an INT32 output (typed like its axes) was admitted");
        } catch (RuntimeException e) {
            assertTrue(causeChainContains(e, "failed check for output [0]")
                            && causeChainContains(e, STRING_KIND_MISMATCH),
                    "the string-to-number output must be refused by validateDataTypes, got: " + e);
        }

        // A string output stays admitted: the same reverse, and reverse_bp of a string gradient.
        INDArray reversed = Nd4j.exec(DynamicCustomOp.builder("reverse").addInputs(x, Nd4j.createFromArray(1))
                .build())[0];
        assertStrings(reversedText, reversed, "reverse of strings along tensor axes {1}");
        INDArray gradient = Nd4j.exec(DynamicCustomOp.builder("reverse_bp").addInputs(x, strings(text, DataType.UTF8,
                2, 3)).addIntegerArguments(1).build())[0];
        assertStrings(reversedText, gradient, "reverse_bp of a string eps");
    }

    /**
     * reverse_bp reads x only for its rank, so x is a SHAPE input and the output inherits what the body moves, eps. A
     * string x with a FLOAT32 eps into a FLOAT32 output is a numeric reverse, admitted and exact; the same gradient into a
     * string output typed like x has no conversion and is refused at admission, not inside the body.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void reverseBpReadsXOnlyForItsRank(Nd4jBackend backend) {
        String[] text = {"a", "b", "c", "d", "e", "f"};
        INDArray x = strings(text, DataType.UTF8, 2, 3);
        INDArray eps = grid();

        INDArray out = Nd4j.create(DataType.FLOAT, 2, 3);
        Nd4j.exec(DynamicCustomOp.builder("reverse_bp").addInputs(x, Nd4j.createFromArray(1), eps).addOutputs(out)
                .build());
        assertArrayEquals(values(reversedAlongAxis1(eps)), values(out), 0.0,
                "a FLOAT32 eps into a FLOAT32 output, x a string read only for its rank");

        try {
            Nd4j.exec(DynamicCustomOp.builder("reverse_bp").addInputs(x, Nd4j.createFromArray(1), eps)
                    .addOutputs(strings(new String[] {"p", "q", "r", "s", "t", "u"}, DataType.UTF8, 2, 3)).build());
            fail("reverse_bp of a FLOAT32 eps into a UTF8 output (typed like its string x) was admitted");
        } catch (RuntimeException e) {
            assertTrue(causeChainContains(e, "failed check for output [0]")
                            && causeChainContains(e, STRING_KIND_MISMATCH),
                    "a numeric gradient into a string output must be refused by validateDataTypes, got: " + e);
        }
    }

    // ---- helpers ----

    private static INDArray grid() {
        return Nd4j.createFromArray(VALUES).reshape('c', 2, 3);
    }

    /** The reference: reverse along axis 1 in the array's own dtype (the direct, same-dtype kernel). */
    private static INDArray reversedAlongAxis1(INDArray x) {
        return Nd4j.exec(DynamicCustomOp.builder("reverse").addInputs(x).addIntegerArguments(1).build())[0];
    }

    /** A [8, 3] buffer filled with the canary; the [2, 3] output is its head, so rows 2..7 lie past the output. */
    private static INDArray padded(DataType type, double canary) {
        return Nd4j.zeros(DataType.DOUBLE, 8, 3).addi(canary).castTo(type);
    }

    private static INDArray head(INDArray backing) {
        return backing.get(NDArrayIndex.interval(0, 2), NDArrayIndex.all());
    }

    private static void assertCanary(INDArray backing, double canary, String what) {
        double[] tail = values(backing.get(NDArrayIndex.interval(2, 8), NDArrayIndex.all()));
        for (int i = 0; i < tail.length; i++)
            assertEquals(canary, tail[i], 0.0, what + ": element " + (6 + i) + " past the output was written");
    }

    private static double[] values(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    private static INDArray strings(String[] values, DataType type, long... shape) {
        long[] strides = shape.length == 0 ? new long[0] : Nd4j.getStrides(shape, 'c');
        return Nd4j.create(Nd4j.createTypedBuffer(values, type), shape, strides, 0L, 'c', type);
    }

    private static void assertStrings(String[] expected, INDArray actual, String what) {
        assertEquals(expected.length, actual.length(), what + ": length");
        for (int i = 0; i < expected.length; i++)
            assertEquals(expected[i], actual.getString(i), what + ": element " + i);
    }

    private static boolean causeChainContains(Throwable error, String text) {
        for (Throwable t = error; t != null; t = t.getCause())
            if (t.getMessage() != null && t.getMessage().contains(text)) return true;
        return false;
    }
}
