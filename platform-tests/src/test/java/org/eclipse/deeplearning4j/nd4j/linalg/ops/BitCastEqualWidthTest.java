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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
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
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * {@code bitcast} between a float type and an integer type of the same width keeps every element's bits. Each pair
 * runs at lengths on both sides of the length from which a compiled kernel may take the call over from the native
 * copy: the result may not depend on which of the two ran.
 *
 * <p>A 16-bit float's bits are its own sixteen, not sixteen bits of the FLOAT32 it widens to for arithmetic: half
 * {@code 0x3c01} is {@code 0x3c01} as a SHORT, where the low half of its FLOAT32 {@code 0x3f802000} is
 * {@code 0x2000}.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class BitCastEqualWidthTest extends BaseNd4jTestWithBackends {

    private static final int[] LENGTHS = {7, 1023, 1024, 1025, 4096, 65536};

    public static Stream<Arguments> pairs() {
        DataType[][] pairs = {
                {DataType.HALF, DataType.SHORT}, {DataType.HALF, DataType.UINT16},
                {DataType.BFLOAT16, DataType.SHORT}, {DataType.BFLOAT16, DataType.UINT16},
                {DataType.SHORT, DataType.HALF}, {DataType.UINT16, DataType.HALF},
                {DataType.SHORT, DataType.BFLOAT16}, {DataType.UINT16, DataType.BFLOAT16},
                {DataType.FLOAT, DataType.INT32}, {DataType.FLOAT, DataType.UINT32},
                {DataType.INT32, DataType.FLOAT}, {DataType.UINT32, DataType.FLOAT},
                {DataType.DOUBLE, DataType.INT64}, {DataType.DOUBLE, DataType.UINT64},
                {DataType.INT64, DataType.DOUBLE}, {DataType.UINT64, DataType.DOUBLE},
        };
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (DataType[] pair : pairs)
                for (int length : LENGTHS)
                    arguments.add(Arguments.of(pair[0] + "to" + pair[1] + "/n" + length, backend, pair[0], pair[1], length));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("pairs")
    public void bitsSurvive(String name, Nd4jBackend backend, DataType from, DataType to, int length) {
        int width = from.width() * 8;
        long[] patterns = patterns(width, length, from.isFPType() ? from : to);
        INDArray source = withBits(from, patterns);
        INDArray result = Nd4j.create(to, length);
        Nd4j.exec(new BitCast(source, to, result));

        for (int i = 0; i < length; i++) {
            long expected = patterns[i];
            long actual = bitsOf(result, to, i);
            if (expected != actual)
                fail(String.format("bitcast %s -> %s, %d elements: element %d holds 0x%x, bitcast gave 0x%x", from, to,
                        length, i, expected, actual));
        }
    }

    /**
     * Distinct patterns of the given width with the top bit clear (every integer type, unsigned included, holds them
     * as the same value) and an exponent field that is not all ones (a finite float, so that reading the element
     * back as a number identifies its bits).
     */
    private static long[] patterns(int width, int length, DataType floatType) {
        long mask = width == 64 ? Long.MAX_VALUE : (1L << (width - 1)) - 1;
        long exponentMask = exponentMask(floatType);
        long[] patterns = new long[length];
        long state = 0x9E3779B97F4A7C15L;
        for (int i = 0; i < length; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            long pattern = (state >>> 7) & mask;
            if ((pattern & exponentMask) == exponentMask)
                pattern &= ~(exponentMask & -exponentMask);
            patterns[i] = pattern;
        }
        // the cases a widened 16-bit float gets wrong first: one, and one with only low fraction bits set
        if (width == 16 && length >= 4) {
            patterns[0] = floatType == DataType.HALF ? 0x3c00 : 0x3f80;
            patterns[1] = floatType == DataType.HALF ? 0x3c01 : 0x3f81;
            patterns[2] = floatType == DataType.HALF ? 0x3c07 : 0x3fff;
            patterns[3] = 0x0001;
        }
        return patterns;
    }

    private static long exponentMask(DataType floatType) {
        switch (floatType) {
            case HALF:
                return 0x7c00L;
            case BFLOAT16:
                return 0x7f80L;
            case FLOAT:
                return 0x7f800000L;
            case DOUBLE:
                return 0x7ff0000000000000L;
            default:
                throw new IllegalArgumentException("Not a float type of this test: " + floatType);
        }
    }

    /** An array of the type whose elements hold exactly the given bits; no bitcast is involved in building it. */
    private static INDArray withBits(DataType type, long[] patterns) {
        int length = patterns.length;
        switch (type) {
            case HALF:
            case BFLOAT16: {
                // setData(short[]) on a 16-bit float buffer copies bit patterns
                short[] shorts = new short[length];
                for (int i = 0; i < length; i++)
                    shorts[i] = (short) patterns[i];
                DataBuffer buffer = Nd4j.createBuffer(type, length, false);
                buffer.setData(shorts);
                return Nd4j.create(buffer, new long[]{length});
            }
            case FLOAT: {
                float[] floats = new float[length];
                for (int i = 0; i < length; i++)
                    floats[i] = Float.intBitsToFloat((int) patterns[i]);
                return Nd4j.createFromArray(floats);
            }
            case DOUBLE: {
                double[] doubles = new double[length];
                for (int i = 0; i < length; i++)
                    doubles[i] = Double.longBitsToDouble(patterns[i]);
                return Nd4j.createFromArray(doubles);
            }
            default:
                // every pattern is non-negative and below the type's range, so the cast keeps its value
                return Nd4j.createFromArray(patterns).castTo(type);
        }
    }

    /** The bits element {@code i} holds, read as a number and re-encoded here. */
    private static long bitsOf(INDArray array, DataType type, int i) {
        switch (type) {
            case HALF:
                return halfBits(array.getFloat(i));
            case BFLOAT16:
                // a bfloat16 is the top sixteen bits of the float it reads as
                return (Float.floatToRawIntBits(array.getFloat(i)) >>> 16) & 0xffffL;
            case FLOAT:
                return Float.floatToRawIntBits(array.getFloat(i)) & 0xffffffffL;
            case DOUBLE:
                return Double.doubleToRawLongBits(array.getDouble(i));
            default:
                return array.getLong(i);
        }
    }

    /** The half pattern of a float a finite half reads as: exact, since every finite half is a float. */
    private static long halfBits(float value) {
        int bits = Float.floatToRawIntBits(value);
        int sign = (bits >>> 16) & 0x8000;
        int exponent = ((bits >>> 23) & 0xff) - 127;
        int fraction = bits & 0x7fffff;
        if ((bits & 0x7fffffff) == 0)
            return sign;
        if (exponent >= -14)
            return sign | ((exponent + 15) << 10) | (fraction >>> 13);
        // a half subnormal: the float's leading one and fraction, shifted under half's smallest exponent
        return sign | ((0x800000 | fraction) >>> (-exponent - 14 + 13));
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
