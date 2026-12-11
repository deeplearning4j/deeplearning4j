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
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * javacpp's {@code HalfIndexer.fromFloat(float)} rounds ties away from zero and saturates the floats in
 * [65520, 65536) to 65504, and {@code Bfloat16Indexer.fromFloat(float)} truncates, so a Java-side
 * {@code DataBuffer.put(i, float)} into a HALF or BFLOAT16 buffer disagreed with a native
 * {@code castTo(HALF)}/{@code castTo(BFLOAT16)}. {@code HalfPrecisionRounding}/{@code RneHalfIndexer}/{@code RneBfloat16Indexer} fix the
 * write path to round to nearest-even, matching libnd4j's {@code cpu_float2ihalf_rn} and
 * {@code bfloat16::operator=(const float&)}.
 * <p>
 * Narrowing a {@code double} or a 64-bit integer straight down to half/bfloat16 precision through a plain
 * {@code (float)} cast double-rounds: the intermediate float rounding can itself land exactly on a half/bfloat16
 * midpoint, which the second rounding then breaks the wrong way. {@code BaseDataBuffer}'s double/long puts for
 * BFLOAT16 (and double puts for HALF) now narrow through {@code HalfPrecisionRounding.floatRoundedToOdd}, a Java
 * port of libnd4j's {@code round_to_odd.h}, which provably rounds in one correctly-rounded step instead of two.
 */
@NativeTag
@Tag(TagNames.SMOKE)
@Isolated("The native-cast oracle toggles the process-wide helper switch")
public class HalfPrecisionWriteRoundingTest extends BaseNd4jTestWithBackends {

    // Half has 10 explicit mantissa bits, so its ulp at [1,2) is 2^-10 and the midpoint between two
    // adjacent half values near 1.0 is offset from 1.0 by half that: 2^-11.
    private static final double HALF_ULP_AT_ONE = Math.scalb(1.0, -10);
    private static final double HALF_TIE_OFFSET = Math.scalb(1.0, -11);

    // Bfloat16 has 7 explicit mantissa bits, so its ulp at [1,2) is 2^-7 and the midpoint offset is 2^-8.
    private static final double BF16_ULP_AT_ONE = Math.scalb(1.0, -7);
    private static final double BF16_TIE_OFFSET = Math.scalb(1.0, -8);

    /**
     * Every curated float value, written through {@link DataBuffer#put(long, float)}, must read back identically
     * (including sign of zero, and NaN-ness for NaN) to the same value run through a native
     * {@code castTo(HALF)}/{@code castTo(BFLOAT16)} conversion. The two tie values below are additionally checked
     * against a hand-derived expected value, so the test does not depend solely on the native path being correct.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void floatWritesRoundToNearestEven(Nd4jBackend backend) {
        float halfTie1 = (float) (1.0 + HALF_TIE_OFFSET);
        float halfTie2 = (float) (1.0 + 3 * HALF_TIE_OFFSET);
        assertFloatWriteMatches(DataType.HALF, halfTie1, "HALF tie 1+2^-11 (rounds to even, down)");
        assertEquals(1.0f, readBackViaPut(DataType.HALF, halfTie1), "HALF tie 1+2^-11 hand-derived expectation");
        assertFloatWriteMatches(DataType.HALF, halfTie2, "HALF tie 1+3*2^-11 (rounds to even, up)");
        assertEquals((float) (1.0 + 2 * HALF_ULP_AT_ONE), readBackViaPut(DataType.HALF, halfTie2),
                "HALF tie 1+3*2^-11 hand-derived expectation");

        float[] halfValues = {
                halfTie1, -halfTie1, halfTie2,
                Math.nextUp(halfTie1), Math.nextDown(halfTie1),
                (float) Math.scalb(1.0, -25), (float) (3 * Math.scalb(1.0, -25)), // subnormal ties
                65520.0f, -65520.0f, // overflow tie region (half max finite is 65504)
                1.0e6f, -1.0e6f, // clearly overflows to infinity
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
                0.0f, -0.0f,
        };
        for (float value : halfValues)
            assertFloatWriteMatches(DataType.HALF, value, "HALF " + value);

        float bf16Tie1 = (float) (1.0 + BF16_TIE_OFFSET);
        float bf16Tie2 = (float) (1.0 + 3 * BF16_TIE_OFFSET);
        assertFloatWriteMatches(DataType.BFLOAT16, bf16Tie1, "BFLOAT16 tie 1+2^-8 (rounds to even, down)");
        assertEquals(1.0f, readBackViaPut(DataType.BFLOAT16, bf16Tie1), "BFLOAT16 tie 1+2^-8 hand-derived expectation");
        assertFloatWriteMatches(DataType.BFLOAT16, bf16Tie2, "BFLOAT16 tie 1+3*2^-8 (rounds to even, up)");
        assertEquals((float) (1.0 + 2 * BF16_ULP_AT_ONE), readBackViaPut(DataType.BFLOAT16, bf16Tie2),
                "BFLOAT16 tie 1+3*2^-8 hand-derived expectation");

        float[] bf16Values = {
                bf16Tie1, -bf16Tie1, bf16Tie2,
                Math.nextUp(bf16Tie1), Math.nextDown(bf16Tie1),
                Float.MIN_VALUE, // smallest float subnormal, far below bfloat16's resolution: rounds to 0
                Float.MAX_VALUE, -Float.MAX_VALUE, // every low mantissa bit set: rounds up, overflowing to infinity
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN,
                0.0f, -0.0f,
        };
        for (float value : bf16Values)
            assertFloatWriteMatches(DataType.BFLOAT16, value, "BFLOAT16 " + value);
    }

    /**
     * Both values are a tie value nudged up by 2^-40, far too small to survive a plain {@code (float)} cast: that
     * cast rounds straight back down to the exact tie, whose nearest-even rounding then breaks the wrong way
     * (down). {@code put(long, double)} must narrow through round-to-odd instead, landing on the value actually
     * nearest the original double.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void doubleWritesAvoidDoubleRounding(Nd4jBackend backend) {
        double tiny = Math.scalb(1.0, -40);

        double halfValue = 1.0 + HALF_TIE_OFFSET + tiny;
        DataBuffer halfBuffer = Nd4j.createBuffer(DataType.HALF, 1, false);
        halfBuffer.put(0, halfValue);
        assertEquals(1.0 + HALF_ULP_AT_ONE, halfBuffer.getDouble(0), 0.0,
                "DOUBLE " + halfValue + " to HALF: a plain (float) cast would double-round down to 1.0");
        assertEquals(nativeCastToDouble(DataType.DOUBLE, halfValue, DataType.HALF), halfBuffer.getDouble(0), 0.0,
                "put(long, double) must match a native castTo(HALF) for " + halfValue);

        double negativeHalfValue = -halfValue;
        DataBuffer negativeHalfBuffer = Nd4j.createBuffer(DataType.HALF, 1, false);
        negativeHalfBuffer.put(0, negativeHalfValue);
        assertEquals(-(1.0 + HALF_ULP_AT_ONE), negativeHalfBuffer.getDouble(0), 0.0,
                "DOUBLE " + negativeHalfValue + " to HALF, negative counterpart");

        double bf16Value = 1.0 + BF16_TIE_OFFSET + tiny;
        DataBuffer bf16Buffer = Nd4j.createBuffer(DataType.BFLOAT16, 1, false);
        bf16Buffer.put(0, bf16Value);
        assertEquals(1.0 + BF16_ULP_AT_ONE, bf16Buffer.getDouble(0), 0.0,
                "DOUBLE " + bf16Value + " to BFLOAT16: a plain (float) cast would double-round down to 1.0");
        assertEquals(nativeCastToDouble(DataType.DOUBLE, bf16Value, DataType.BFLOAT16), bf16Buffer.getDouble(0), 0.0,
                "put(long, double) must match a native castTo(BFLOAT16) for " + bf16Value);
    }

    /**
     * A plain {@code (float) longValue} cast double-rounds for the same reason as the double case above. Half's
     * integer puts are exempt (any long needing this treatment already overflows half's finite range), so only
     * BFLOAT16 is checked here. Each expected value comes from a native {@code castTo(BFLOAT16)}, which libnd4j's
     * own round-to-odd narrowing already backs.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void longWritesAvoidDoubleRoundingForBfloat16(Nd4jBackend backend) {
        long[] longValues = {(1L << 25) + (1L << 17) + 1, -((1L << 25) + (1L << 17) + 1), Long.MIN_VALUE, Long.MAX_VALUE};
        for (long value : longValues) {
            DataBuffer buffer = Nd4j.createBuffer(DataType.BFLOAT16, 1, false);
            buffer.put(0, value);
            double expected = nativeCastToDouble(DataType.INT64, value, DataType.BFLOAT16);
            assertEquals(expected, buffer.getDouble(0), 0.0, "INT64 " + value + " to BFLOAT16 via put(long, long)");
        }
    }

    /**
     * The bulk {@code setData} overloads are separate code paths from {@code put}: the CPU buffers encode through
     * the rounding indexer, the CUDA buffers through {@code ArrayTypeConverters}. Every element must carry the bits
     * a native {@code castTo} gives the same source array. The integers cover half's overflow edge, integers past
     * float's 24-bit significand and the bfloat16 double-rounding cases; the floats and doubles cover the tie values
     * above, the double-rounding cases and the specials.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void bulkSetDataMatchesNativeCast(Nd4jBackend backend) {
        int doubleRoundingInt = (1 << 25) + (1 << 17) + 1;
        int[] ints = {0, 1, -1, 2049, -2049, 40000, -40000, 65519, 65520, -65520, 70000, -70000, (1 << 24) + 1,
                doubleRoundingInt, -doubleRoundingInt, Integer.MAX_VALUE, Integer.MIN_VALUE};
        long[] longs = new long[ints.length + 3];
        for (int i = 0; i < ints.length; i++)
            longs[i] = ints[i];
        longs[ints.length] = (1L << 40) + (1L << 32) + 1;
        longs[ints.length + 1] = Long.MAX_VALUE;
        longs[ints.length + 2] = Long.MIN_VALUE;

        float[] floats = {(float) (1.0 + HALF_TIE_OFFSET), (float) (1.0 + 3 * HALF_TIE_OFFSET),
                (float) (1.0 + BF16_TIE_OFFSET), (float) (1.0 + 3 * BF16_TIE_OFFSET), -(float) (1.0 + BF16_TIE_OFFSET),
                (float) Math.scalb(1.0, -25), 65519.0f, 65520.0f, -65520.0f, Float.MAX_VALUE, Float.MIN_VALUE,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, 0.0f, -0.0f};

        // Each tie nudged up by 2^-40 and half's overflow tie nudged down by 2^-30: a plain (float) cast lands on
        // the exact tie, which then rounds to even the wrong way.
        double tiny = Math.scalb(1.0, -40);
        double[] doubles = {1.0 + HALF_TIE_OFFSET + tiny, -(1.0 + HALF_TIE_OFFSET + tiny), 1.0 + BF16_TIE_OFFSET + tiny,
                -(1.0 + BF16_TIE_OFFSET + tiny), 1.0 + HALF_TIE_OFFSET, 65520.0 - Math.scalb(1.0, -30), 65520.0,
                1.0e300, -1.0e300, Double.MIN_VALUE, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN,
                0.0, -0.0};

        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            DataBuffer intBuffer = Nd4j.createBuffer(type, ints.length, false);
            intBuffer.setData(ints);
            assertBufferBitsMatchNativeCast(type + " setData(int[])", intBuffer, Nd4j.createFromArray(ints));

            DataBuffer longBuffer = Nd4j.createBuffer(type, longs.length, false);
            longBuffer.setData(longs);
            assertBufferBitsMatchNativeCast(type + " setData(long[])", longBuffer, Nd4j.createFromArray(longs));

            DataBuffer floatBuffer = Nd4j.createBuffer(type, floats.length, false);
            floatBuffer.setData(floats);
            assertBufferBitsMatchNativeCast(type + " setData(float[])", floatBuffer, Nd4j.createFromArray(floats));

            DataBuffer doubleBuffer = Nd4j.createBuffer(type, doubles.length, false);
            doubleBuffer.setData(doubles);
            assertBufferBitsMatchNativeCast(type + " setData(double[])", doubleBuffer, Nd4j.createFromArray(doubles));
        }
    }

    /**
     * {@code setData(short[])} takes bit patterns, so signalling NaNs, NaN payloads and negative NaNs must land as
     * given. Decoding them to float and re-encoding them canonicalized every NaN.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void shortSetDataCopiesBitPatterns(Nd4jBackend backend) {
        short[] halfPatterns = {0x3c00, (short) 0xbc00, 0x0001, (short) 0x8000, 0x7bff, 0x7c00, 0x7c01, 0x7d55,
                0x7e00, 0x7fff, (short) 0xfc01, (short) 0xfe55};
        short[] bf16Patterns = {0x3f80, (short) 0xbf80, 0x0001, (short) 0x8000, 0x7f7f, 0x7f80, 0x7f81, 0x7fa5,
                0x7fc0, 0x7fff, (short) 0xff81, (short) 0xffc5};
        assertBitPatternsSurvive(DataType.HALF, halfPatterns);
        assertBitPatternsSurvive(DataType.BFLOAT16, bf16Patterns);
    }

    private static void assertBitPatternsSurvive(DataType type, short[] patterns) {
        DataBuffer buffer = Nd4j.createBuffer(type, patterns.length, false);
        buffer.setData(patterns);
        int[] actual = bitsOf(Nd4j.create(buffer, new long[]{patterns.length}));
        for (int i = 0; i < patterns.length; i++)
            assertEquals(patterns[i] & 0xffff, actual[i] & 0xffff,
                    String.format("%s setData(short[]) pattern 0x%04x", type, patterns[i] & 0xffff));
    }

    /**
     * {@code source} converted by libnd4j's own cast kernel, the oracle every write path here is held to. Platform
     * helpers are off for the call: with them on, a vendor primitive may serve the cast, and its rounding is the
     * vendor's, a declared difference from native (the oneDNN reorder rounds INT32 into BFLOAT16 twice, through FLOAT,
     * on hosts whose ISA computes BFLOAT16).
     */
    private static INDArray nativeCast(INDArray source, DataType type) {
        Environment environment = Nd4j.getEnvironment();
        boolean previous = environment.helpersAllowed();
        environment.allowHelpers(false);
        try {
            return source.castTo(type);
        } finally {
            environment.allowHelpers(previous);
        }
    }

    /** NaN payloads differ between conversions, so any two NaNs match. */
    private static void assertBufferBitsMatchNativeCast(String context, DataBuffer buffer, INDArray source) {
        DataType type = buffer.dataType();
        int[] actual = bitsOf(Nd4j.create(buffer, new long[]{source.length()}));
        int[] expected = bitsOf(nativeCast(source, type));
        for (int i = 0; i < expected.length; i++) {
            int e = expected[i] & 0xffff;
            int a = actual[i] & 0xffff;
            if (e == a || (isNaN(type, e) && isNaN(type, a)))
                continue;
            fail(String.format("%s: element %d (%s) casts to 0x%04x natively but setData wrote 0x%04x",
                    context, i, source.getDouble(i), e, a));
        }
    }

    private static int[] bitsOf(INDArray halfPrecision) {
        INDArray bits = Nd4j.create(DataType.SHORT, halfPrecision.length());
        Nd4j.exec(new BitCast(halfPrecision, DataType.SHORT, bits));
        return bits.toIntVector();
    }

    private static boolean isNaN(DataType type, int bits) {
        int exponentMask = type == DataType.HALF ? 0x7c00 : 0x7f80;
        return (bits & exponentMask) == exponentMask && (bits & 0x7fff & ~exponentMask) != 0;
    }

    /** Writes {@code value} via {@link DataBuffer#put(long, float)} and compares it bit-for-bit (NaN-aware) against
     * the same value run through a native {@code castTo(type)}. */
    private static void assertFloatWriteMatches(DataType type, float value, String label) {
        float actual = readBackViaPut(type, value);
        float expected = nativeCastToFloat(type, value);
        if (Float.isNaN(expected)) {
            assertTrue(Float.isNaN(actual), label + ": expected NaN, got " + actual);
        } else {
            assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual),
                    label + ": put(long, float) wrote " + actual + " but castTo(" + type + ") wrote " + expected);
        }
    }

    private static float readBackViaPut(DataType type, float value) {
        DataBuffer buffer = Nd4j.createBuffer(type, 1, false);
        buffer.put(0, value);
        return buffer.getFloat(0);
    }

    private static float nativeCastToFloat(DataType targetType, float value) {
        INDArray cast = nativeCast(Nd4j.createFromArray(new float[]{value}), targetType);
        return cast.getFloat(0);
    }

    private static double nativeCastToDouble(DataType sourceType, double value, DataType targetType) {
        return nativeCast(Nd4j.scalar(sourceType, value), targetType).getDouble(0);
    }

    private static double nativeCastToDouble(DataType sourceType, long value, DataType targetType) {
        return nativeCast(Nd4j.scalar(sourceType, value), targetType).getDouble(0);
    }
}
