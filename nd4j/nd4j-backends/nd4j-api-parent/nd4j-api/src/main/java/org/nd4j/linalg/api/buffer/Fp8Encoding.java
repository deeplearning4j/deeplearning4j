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

package org.nd4j.linalg.api.buffer;

/**
 * The value of an 8-bit float code and the code of a value, for {@link DataType#FLOAT8} (E4M3FN) and
 * {@link DataType#FLOAT8_E5M2} (E5M2). A buffer of either type holds one code per element; this class is how a
 * Java-side element read or write agrees, bit for bit, with libnd4j's conversions in {@code types/float8.h}.
 *
 * <p>Reading follows {@code cpu_e4m3_2float} and {@code cpu_e5m2_2float}. Every code's value is exactly a float.
 *
 * <p>Writing follows {@code cpu_float2e4m3_rn} and {@code cpu_float2e5m2_rn}: the nearest code, ties to the even
 * code. E4M3FN has no infinity: a finite value beyond 448 becomes ±448, an infinity becomes the NaN of its sign.
 * E5M2 has infinities: a value at or beyond 61440, the midpoint above its largest finite value 57344, becomes the
 * infinity of its sign. Every NaN becomes the canonical NaN, {@code 0x7F}.
 *
 * <p>A double is rounded once. Native reaches the same code by first narrowing to the float rounded to odd
 * ({@code floatRoundedToOdd}, {@code types/round_to_odd.h}); here the double's own exponent and fraction are
 * rounded directly, and each step before the rounding is a scaling by a power of two, which is exact.
 */
public final class Fp8Encoding {

    private static final int CANONICAL_NAN = 0x7F;
    private static final int E4M3_SIGNED_NAN = 0x7F;
    private static final int E4M3_LARGEST = 0x7E;
    private static final double E4M3_LARGEST_VALUE = 448.0;
    private static final int E5M2_INFINITY = 0x7C;
    private static final double E5M2_OVERFLOW = 61440.0;

    private Fp8Encoding() {
    }

    /**
     * @param type {@link DataType#FLOAT8} or {@link DataType#FLOAT8_E5M2}
     * @param code one element's stored byte
     * @return the value the code stands for
     */
    public static float decode(DataType type, byte code) {
        switch (type) {
            case FLOAT8:
                return decodeE4m3(code);
            case FLOAT8_E5M2:
                return decodeE5m2(code);
            default:
                throw new IllegalArgumentException("Not an 8-bit float type: " + type);
        }
    }

    /**
     * @param type  {@link DataType#FLOAT8} or {@link DataType#FLOAT8_E5M2}
     * @param value the value to store
     * @return the code nearest {@code value}, as libnd4j's conversion of the same value gives it
     */
    public static byte encode(DataType type, double value) {
        switch (type) {
            case FLOAT8:
                return encodeE4m3(value);
            case FLOAT8_E5M2:
                return encodeE5m2(value);
            default:
                throw new IllegalArgumentException("Not an 8-bit float type: " + type);
        }
    }

    public static byte[] encode(DataType type, double[] values) {
        byte[] codes = new byte[values.length];
        for (int i = 0; i < values.length; i++)
            codes[i] = encode(type, values[i]);
        return codes;
    }

    public static byte[] encode(DataType type, float[] values) {
        byte[] codes = new byte[values.length];
        for (int i = 0; i < values.length; i++)
            codes[i] = encode(type, values[i]);
        return codes;
    }

    public static byte[] encode(DataType type, long[] values) {
        byte[] codes = new byte[values.length];
        for (int i = 0; i < values.length; i++)
            codes[i] = encode(type, (double) values[i]);
        return codes;
    }

    public static byte[] encode(DataType type, int[] values) {
        byte[] codes = new byte[values.length];
        for (int i = 0; i < values.length; i++)
            codes[i] = encode(type, values[i]);
        return codes;
    }

    public static byte[] encode(DataType type, short[] values) {
        byte[] codes = new byte[values.length];
        for (int i = 0; i < values.length; i++)
            codes[i] = encode(type, values[i]);
        return codes;
    }

    public static byte[] encode(DataType type, boolean[] values) {
        byte[] codes = new byte[values.length];
        for (int i = 0; i < values.length; i++)
            codes[i] = encode(type, values[i] ? 1.0 : 0.0);
        return codes;
    }

    /** E4M3FN: sign, 4 exponent bits (bias 7), 3 fraction bits; exponent 15 with fraction 7 is NaN. */
    private static float decodeE4m3(byte code) {
        int bits = code & 0xFF;
        int exponent = (bits >> 3) & 0xF;
        int fraction = bits & 0x7;
        if (exponent == 0xF && fraction == 0x7)
            return Float.NaN;
        // exponent 0: fraction/8 * 2^-6. Otherwise 2^(exponent-7) * (1 + fraction/8), built as float bits
        float magnitude = exponent == 0
                ? fraction / 512.0f
                : Float.intBitsToFloat(((exponent + 120) << 23) | (fraction << 20));
        return (bits & 0x80) != 0 ? -magnitude : magnitude;
    }

    /** E5M2: sign, 5 exponent bits (bias 15), 2 fraction bits; exponent 31 is infinity (fraction 0) or NaN. */
    private static float decodeE5m2(byte code) {
        int bits = code & 0xFF;
        int exponent = (bits >> 2) & 0x1F;
        int fraction = bits & 0x3;
        boolean negative = (bits & 0x80) != 0;
        if (exponent == 0x1F) {
            if (fraction != 0)
                return Float.NaN;
            return negative ? Float.NEGATIVE_INFINITY : Float.POSITIVE_INFINITY;
        }
        // exponent 0: fraction/4 * 2^-14. Otherwise 2^(exponent-15) * (1 + fraction/4), built as float bits
        float magnitude = exponent == 0
                ? fraction / 65536.0f
                : Float.intBitsToFloat(((exponent + 112) << 23) | (fraction << 21));
        return negative ? -magnitude : magnitude;
    }

    private static byte encodeE4m3(double value) {
        if (Double.isNaN(value))
            return (byte) CANONICAL_NAN;
        int sign = (int) (Double.doubleToRawLongBits(value) >>> 63) << 7;
        double magnitude = Math.abs(value);
        if (Double.isInfinite(magnitude))
            return (byte) (sign | E4M3_SIGNED_NAN);
        if (magnitude > E4M3_LARGEST_VALUE)
            return (byte) (sign | E4M3_LARGEST);
        // zero and the doubles below 2^-1022 report an exponent below every bound here
        int binaryExponent = Math.getExponent(magnitude);
        // below 2^-10, half of the smallest code 2^-9: rounds to zero. 2^-10 itself ties to the even code, zero
        if (binaryExponent < -10)
            return (byte) sign;
        int exponent;
        double fraction;
        if (binaryExponent < -6) {
            // in units of the smallest code, 2^-9
            exponent = 0;
            fraction = magnitude * 512.0;
        } else {
            // the part above 1, in eighths
            exponent = binaryExponent + 7;
            fraction = Math.scalb(magnitude, 3 - binaryExponent) - 8.0;
        }
        int rounded = (int) Math.rint(fraction);
        if (rounded >= 8) {
            // carries into the next exponent, or from the last code below 2^-6 to 2^-6. No value at or below 448
            // carries out of exponent 15: its fraction is at most 6
            rounded = 0;
            exponent++;
        }
        return (byte) (sign | (exponent << 3) | rounded);
    }

    private static byte encodeE5m2(double value) {
        if (Double.isNaN(value))
            return (byte) CANONICAL_NAN;
        int sign = (int) (Double.doubleToRawLongBits(value) >>> 63) << 7;
        double magnitude = Math.abs(value);
        if (magnitude >= E5M2_OVERFLOW)
            return (byte) (sign | E5M2_INFINITY);
        int binaryExponent = Math.getExponent(magnitude);
        // below 2^-17, half of the smallest code 2^-16: rounds to zero. 2^-17 itself ties to the even code, zero
        if (binaryExponent < -17)
            return (byte) sign;
        int exponent;
        double fraction;
        if (binaryExponent < -14) {
            // in units of the smallest code, 2^-16
            exponent = 0;
            fraction = magnitude * 65536.0;
        } else {
            // the part above 1, in quarters
            exponent = binaryExponent + 15;
            fraction = Math.scalb(magnitude, 2 - binaryExponent) - 4.0;
        }
        int rounded = (int) Math.rint(fraction);
        if (rounded >= 4) {
            // carries into the next exponent. No value below 61440 carries out of exponent 30: its fraction
            // rounds to at most 3
            rounded = 0;
            exponent++;
        }
        return (byte) (sign | (exponent << 2) | rounded);
    }
}
