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
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * A FLOAT8 (E4M3FN) or FLOAT8_E5M2 buffer holds one code per element. Reading an element from Java has to give the
 * value native gives the code, and writing a value has to store the code native's conversion of that value stores:
 * {@code INDArray.getDouble}, {@code putScalar} and the {@code DataBuffer} element accessors had no case for either
 * type and threw, so a gradient check could not perturb an 8-bit float variable.
 *
 * <p>The native cast is the oracle for every value; a handful of codes derived by hand keep the test from depending
 * on it alone.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class Fp8ElementAccessTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FP8 = {DataType.FLOAT8, DataType.FLOAT8_E5M2};

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void everyCodeReadsAsTheValueNativeGivesIt(Nd4jBackend backend) {
        for (DataType type : FP8) {
            INDArray codes = fromCodes(type, allCodes());
            INDArray expected = codes.castTo(DataType.DOUBLE);
            for (int code = 0; code < 256; code++) {
                assertSameValue(expected.getDouble(code), codes.getDouble(code),
                        String.format("%s code 0x%02x read with getDouble", type, code));
                assertSameValue(expected.getDouble(code), codes.getFloat(code),
                        String.format("%s code 0x%02x read with getFloat", type, code));
                assertSameValue(expected.getDouble(code), codes.data().getNumber(code).doubleValue(),
                        String.format("%s code 0x%02x read with getNumber", type, code));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void codesDerivedByHandReadAndWrite(Nd4jBackend backend) {
        // E4M3FN: 1.0 is exponent 7, fraction 0; 448 is the largest finite value; there is no infinity
        assertWrites(DataType.FLOAT8, 1.0, 0x38);
        assertWrites(DataType.FLOAT8, 1.125, 0x39);
        assertWrites(DataType.FLOAT8, -1.0, 0xB8);
        assertWrites(DataType.FLOAT8, 448.0, 0x7E);
        assertWrites(DataType.FLOAT8, 1.0e6, 0x7E);
        assertWrites(DataType.FLOAT8, -1.0e6, 0xFE);
        assertWrites(DataType.FLOAT8, Double.POSITIVE_INFINITY, 0x7F);
        assertWrites(DataType.FLOAT8, Double.NEGATIVE_INFINITY, 0xFF);
        assertWrites(DataType.FLOAT8, -0.0, 0x80);
        // 1.0625 is halfway from 1.0 (code 0x38, even) to 1.125 (0x39): the even code. 1.1875 is halfway from
        // 1.125 (0x39) to 1.25 (0x3A): the even code again, this time above
        assertWrites(DataType.FLOAT8, 1.0625, 0x38);
        assertWrites(DataType.FLOAT8, 1.1875, 0x3A);
        // above the halfway point by less than a float can hold: the float nearest this double is 1.0625 itself,
        // whose tie would round down
        assertWrites(DataType.FLOAT8, 1.0625 + Math.scalb(1.0, -40), 0x39);
        // the smallest code is 2^-9; half of it ties to zero, anything above half of it rounds up to it
        assertWrites(DataType.FLOAT8, Math.scalb(1.0, -10), 0x00);
        assertWrites(DataType.FLOAT8, Math.nextUp(Math.scalb(1.0, -10)), 0x01);

        // E5M2: 1.0 is exponent 15, fraction 0; 57344 is the largest finite value; 61440 is halfway to 2^16
        assertWrites(DataType.FLOAT8_E5M2, 1.0, 0x3C);
        assertWrites(DataType.FLOAT8_E5M2, 1.25, 0x3D);
        assertWrites(DataType.FLOAT8_E5M2, 57344.0, 0x7B);
        assertWrites(DataType.FLOAT8_E5M2, Math.nextDown(61440.0), 0x7B);
        assertWrites(DataType.FLOAT8_E5M2, 61440.0, 0x7C);
        assertWrites(DataType.FLOAT8_E5M2, Double.NEGATIVE_INFINITY, 0xFC);
        assertWrites(DataType.FLOAT8_E5M2, 1.125, 0x3C);
        assertWrites(DataType.FLOAT8_E5M2, 1.125 + Math.scalb(1.0, -40), 0x3D);

        assertEquals(1.125, fromCodes(DataType.FLOAT8, new byte[]{0x39}).getDouble(0), 0.0);
        assertEquals(-448.0, fromCodes(DataType.FLOAT8, new byte[]{(byte) 0xFE}).getDouble(0), 0.0);
        assertEquals(Math.scalb(1.0, -9), fromCodes(DataType.FLOAT8, new byte[]{0x01}).getDouble(0), 0.0);
        assertTrue(Double.isNaN(fromCodes(DataType.FLOAT8, new byte[]{0x7F}).getDouble(0)));
        assertEquals(57344.0, fromCodes(DataType.FLOAT8_E5M2, new byte[]{0x7B}).getDouble(0), 0.0);
        assertEquals(Math.scalb(1.0, -16), fromCodes(DataType.FLOAT8_E5M2, new byte[]{0x01}).getDouble(0), 0.0);
        assertEquals(Double.NEGATIVE_INFINITY, fromCodes(DataType.FLOAT8_E5M2, new byte[]{(byte) 0xFC}).getDouble(0), 0.0);
    }

    /**
     * Around every pair of neighbouring codes: both values, the halfway point, and the doubles and floats next to
     * the halfway point on either side. Each is written with {@code put(long, double)}, with {@code put(long, float)}
     * where it is a float, and with {@code INDArray.putScalar}.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void scalarWritesStoreTheCodeNativeCastsTo(Nd4jBackend backend) {
        for (DataType type : FP8) {
            double[] values = roundingSweep(type);
            int[] expected = codesOf(Nd4j.createFromArray(values).castTo(type));

            DataBuffer doubles = Nd4j.createBuffer(type, values.length, false);
            INDArray scalars = Nd4j.create(type, values.length);
            for (int i = 0; i < values.length; i++) {
                doubles.put(i, values[i]);
                scalars.putScalar(i, values[i]);
            }
            assertCodes(type + " put(long, double)", values, expected, codesOf(Nd4j.create(doubles, new long[]{values.length})));
            assertCodes(type + " putScalar(long, double)", values, expected, codesOf(scalars));

            List<Double> exactFloats = new ArrayList<>();
            for (double value : values)
                if ((double) (float) value == value || Double.isNaN(value))
                    exactFloats.add(value);
            double[] floatValues = new double[exactFloats.size()];
            float[] asFloats = new float[exactFloats.size()];
            for (int i = 0; i < floatValues.length; i++) {
                floatValues[i] = exactFloats.get(i);
                asFloats[i] = (float) floatValues[i];
            }
            int[] expectedFloats = codesOf(Nd4j.createFromArray(asFloats).castTo(type));
            DataBuffer floats = Nd4j.createBuffer(type, asFloats.length, false);
            for (int i = 0; i < asFloats.length; i++)
                floats.put(i, asFloats[i]);
            assertCodes(type + " put(long, float)", floatValues, expectedFloats, codesOf(Nd4j.create(floats, new long[]{asFloats.length})));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void integerAndBooleanWritesStoreTheCodeNativeCastsTo(Nd4jBackend backend) {
        long[] longs = {0, 1, -1, 2, 3, 7, 15, 17, 447, 448, 449, 464, 465, -465, 57344, 61439, 61440, 61441, -61440,
                (1L << 24) + 1, (1L << 40) + 1, Long.MAX_VALUE, Long.MIN_VALUE};
        int[] ints = {0, 1, -1, 2, 3, 7, 15, 17, 447, 448, 449, 464, 465, -465, 57344, 61439, 61440, 61441, -61440,
                (1 << 24) + 1, Integer.MAX_VALUE, Integer.MIN_VALUE};
        for (DataType type : FP8) {
            int[] expectedLongs = codesOf(Nd4j.createFromArray(longs).castTo(type));
            DataBuffer longBuffer = Nd4j.createBuffer(type, longs.length, false);
            for (int i = 0; i < longs.length; i++)
                longBuffer.put(i, longs[i]);
            int[] actualLongs = codesOf(Nd4j.create(longBuffer, new long[]{longs.length}));
            for (int i = 0; i < longs.length; i++)
                assertEquals(expectedLongs[i], actualLongs[i], String.format("%s put(long, long) of %d", type, longs[i]));

            int[] expectedInts = codesOf(Nd4j.createFromArray(ints).castTo(type));
            DataBuffer intBuffer = Nd4j.createBuffer(type, ints.length, false);
            for (int i = 0; i < ints.length; i++)
                intBuffer.put(i, ints[i]);
            int[] actualInts = codesOf(Nd4j.create(intBuffer, new long[]{ints.length}));
            for (int i = 0; i < ints.length; i++)
                assertEquals(expectedInts[i], actualInts[i], String.format("%s put(long, int) of %d", type, ints[i]));

            DataBuffer booleans = Nd4j.createBuffer(type, 2, false);
            booleans.put(0, true);
            booleans.put(1, false);
            int[] expectedBooleans = codesOf(Nd4j.createFromArray(new double[]{1.0, 0.0}).castTo(type));
            int[] actualBooleans = codesOf(Nd4j.create(booleans, new long[]{2}));
            assertEquals(expectedBooleans[0], actualBooleans[0], type + " put(long, true)");
            assertEquals(expectedBooleans[1], actualBooleans[1], type + " put(long, false)");

            INDArray read = Nd4j.createFromArray(new double[]{3.0, -3.0, 0.75, 448.0}).castTo(type);
            assertEquals(3L, read.getLong(0), type + " getLong");
            assertEquals(-3, read.getInt(1), type + " getInt");
            assertEquals(0L, read.getLong(2), type + " getLong truncates toward zero");
        }
    }

    /** The bulk {@code setData} overloads are their own code paths on each backend. */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void bulkSetDataMatchesNativeCast(Nd4jBackend backend) {
        int[] ints = {0, 1, -1, 2, 3, 17, 447, 448, 449, 465, -465, 57344, 61439, 61440, -61440, (1 << 24) + 1,
                Integer.MAX_VALUE, Integer.MIN_VALUE};
        long[] longs = new long[ints.length + 3];
        for (int i = 0; i < ints.length; i++)
            longs[i] = ints[i];
        longs[ints.length] = (1L << 40) + 1;
        longs[ints.length + 1] = Long.MAX_VALUE;
        longs[ints.length + 2] = Long.MIN_VALUE;

        for (DataType type : FP8) {
            double[] doubles = roundingSweep(type);
            List<Float> exactFloats = new ArrayList<>();
            for (double value : doubles)
                if ((double) (float) value == value || Double.isNaN(value))
                    exactFloats.add((float) value);
            float[] floats = new float[exactFloats.size()];
            double[] floatsAsDoubles = new double[floats.length];
            for (int i = 0; i < floats.length; i++) {
                floats[i] = exactFloats.get(i);
                floatsAsDoubles[i] = floats[i];
            }

            DataBuffer doubleBuffer = Nd4j.createBuffer(type, doubles.length, false);
            doubleBuffer.setData(doubles);
            assertCodes(type + " setData(double[])", doubles, codesOf(Nd4j.createFromArray(doubles).castTo(type)),
                    codesOf(Nd4j.create(doubleBuffer, new long[]{doubles.length})));

            DataBuffer floatBuffer = Nd4j.createBuffer(type, floats.length, false);
            floatBuffer.setData(floats);
            assertCodes(type + " setData(float[])", floatsAsDoubles, codesOf(Nd4j.createFromArray(floats).castTo(type)),
                    codesOf(Nd4j.create(floatBuffer, new long[]{floats.length})));

            DataBuffer intBuffer = Nd4j.createBuffer(type, ints.length, false);
            intBuffer.setData(ints);
            int[] expectedInts = codesOf(Nd4j.createFromArray(ints).castTo(type));
            int[] actualInts = codesOf(Nd4j.create(intBuffer, new long[]{ints.length}));
            for (int i = 0; i < ints.length; i++)
                assertEquals(expectedInts[i], actualInts[i], String.format("%s setData(int[]) of %d", type, ints[i]));

            DataBuffer longBuffer = Nd4j.createBuffer(type, longs.length, false);
            longBuffer.setData(longs);
            int[] expectedLongs = codesOf(Nd4j.createFromArray(longs).castTo(type));
            int[] actualLongs = codesOf(Nd4j.create(longBuffer, new long[]{longs.length}));
            for (int i = 0; i < longs.length; i++)
                assertEquals(expectedLongs[i], actualLongs[i], String.format("%s setData(long[]) of %d", type, longs[i]));
        }
    }

    /**
     * {@code setData(byte[])} takes the codes themselves, as {@code setData(short[])} takes half bit patterns: every
     * code, the NaNs and both zeros among them, lands as given.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void byteSetDataCopiesCodes(Nd4jBackend backend) {
        byte[] codes = allCodes();
        for (DataType type : FP8) {
            DataBuffer buffer = Nd4j.createBuffer(type, codes.length, false);
            buffer.setData(codes);
            int[] actual = codesOf(Nd4j.create(buffer, new long[]{codes.length}));
            for (int code = 0; code < 256; code++)
                assertEquals(code, actual[code], String.format("%s setData(byte[]) code 0x%02x", type, code));
        }
    }

    private static void assertWrites(DataType type, double value, int expectedCode) {
        DataBuffer buffer = Nd4j.createBuffer(type, 1, false);
        buffer.put(0, value);
        int actual = codesOf(Nd4j.create(buffer, new long[]{1}))[0];
        assertEquals(expectedCode, actual, String.format("%s put(long, double) of %s: expected code 0x%02x, wrote 0x%02x",
                type, value, expectedCode, actual));
    }

    /** NaN codes differ in payload and sign between conversions, so any two NaN codes match. */
    private static void assertCodes(String context, double[] values, int[] expected, int[] actual) {
        DataType type = context.startsWith(DataType.FLOAT8_E5M2.toString()) ? DataType.FLOAT8_E5M2 : DataType.FLOAT8;
        for (int i = 0; i < expected.length; i++) {
            if (expected[i] == actual[i] || (isNaN(type, expected[i]) && isNaN(type, actual[i])))
                continue;
            fail(String.format("%s: %s (0x%016x) casts to code 0x%02x natively but Java wrote 0x%02x", context,
                    values[i], Double.doubleToRawLongBits(values[i]), expected[i], actual[i]));
        }
    }

    /** The same value, the sign of a zero included; two NaNs are the same value. */
    private static void assertSameValue(double expected, double actual, String context) {
        if (Double.isNaN(expected) && Double.isNaN(actual))
            return;
        assertEquals(Double.doubleToRawLongBits(expected), Double.doubleToRawLongBits(actual),
                context + ": native gives " + expected + ", Java read " + actual);
    }

    private static boolean isNaN(DataType type, int code) {
        if (type == DataType.FLOAT8)
            return (code & 0x7F) == 0x7F;
        return (code & 0x7C) == 0x7C && (code & 0x03) != 0;
    }

    private static byte[] allCodes() {
        byte[] codes = new byte[256];
        for (int code = 0; code < 256; code++)
            codes[code] = (byte) code;
        return codes;
    }

    private static INDArray fromCodes(DataType type, byte[] codes) {
        INDArray array = Nd4j.create(type, codes.length);
        Nd4j.exec(new BitCast(Nd4j.createFromArray(codes), type, array));
        return array;
    }

    private static int[] codesOf(INDArray fp8) {
        INDArray bytes = Nd4j.create(DataType.INT8, fp8.length());
        Nd4j.exec(new BitCast(fp8, DataType.INT8, bytes));
        int[] codes = bytes.toIntVector();
        for (int i = 0; i < codes.length; i++)
            codes[i] &= 0xFF;
        return codes;
    }

    /**
     * Each non-negative finite code's value, the halfway point to the next one and the doubles and floats next to
     * that halfway point, with their negatives; then the region past the largest finite value, the values too small
     * for any code, and the specials.
     */
    private static double[] roundingSweep(DataType type) {
        INDArray decoded = fromCodes(type, allCodes()).castTo(DataType.DOUBLE);
        List<Double> finite = new ArrayList<>();
        for (int code = 0; code < 128; code++) {
            double value = decoded.getDouble(code);
            if (!Double.isNaN(value) && !Double.isInfinite(value))
                finite.add(value);
        }
        List<Double> values = new ArrayList<>();
        for (int i = 0; i < finite.size(); i++) {
            double value = finite.get(i);
            addWithNegative(values, value);
            if (i + 1 == finite.size())
                break;
            double halfway = (value + finite.get(i + 1)) / 2;
            addWithNegative(values, halfway);
            addWithNegative(values, Math.nextUp(halfway));
            addWithNegative(values, Math.nextDown(halfway));
            addWithNegative(values, Math.nextUp((float) halfway));
            addWithNegative(values, Math.nextDown((float) halfway));
        }
        double largest = finite.get(finite.size() - 1);
        double step = largest - finite.get(finite.size() - 2);
        double pastLargest = largest + step / 2;
        for (double value : new double[]{Math.nextUp(largest), pastLargest, Math.nextDown(pastLargest),
                Math.nextUp(pastLargest), Math.nextDown((float) pastLargest), Math.nextUp((float) pastLargest),
                largest + step, 1.0e30, 1.0e300, Float.MAX_VALUE, Float.MIN_VALUE, Double.MIN_VALUE, Double.MIN_NORMAL,
                Double.POSITIVE_INFINITY})
            addWithNegative(values, value);
        values.add(Double.NaN);

        double[] sweep = new double[values.size()];
        for (int i = 0; i < sweep.length; i++)
            sweep[i] = values.get(i);
        return sweep;
    }

    private static void addWithNegative(List<Double> values, double value) {
        values.add(value);
        values.add(-value);
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
