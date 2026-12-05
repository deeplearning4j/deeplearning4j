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

package org.nd4j.common.util;

import lombok.val;
import org.nd4j.shade.guava.primitives.Ints;

import java.math.BigInteger;
import java.nio.ByteBuffer;

/**
 * Type-conversion utilities for primitive arrays.
 *
 * <p>Handles conversions across the full matrix of primitive types:
 * boolean, byte, short, int, long, float, double, half (FP16), bfloat16,
 * as well as boxed-to-primitive (toPrimitives) and byte-buffer
 * encode/decode variants.
 *
 * <p>Methods here were extracted from {@link ArrayUtil} to improve cohesion.
 * {@link ArrayUtil} retains one-line delegates annotated {@code @Deprecated}
 * for backward compatibility.
 */
public final class ArrayTypeConverters {

    private ArrayTypeConverters() {}

    // -------------------------------------------------------------------------
    // toBoolean*
    // -------------------------------------------------------------------------

    public static boolean[] toBooleanArray(byte[] input) {
        boolean[] output = new boolean[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] != 0;
        return output;
    }

    public static boolean[] toBooleanArray(short[] input) {
        boolean[] output = new boolean[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] != 0;
        return output;
    }

    public static boolean[] toBooleanArray(int[] input) {
        boolean[] output = new boolean[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] != 0;
        return output;
    }

    public static boolean[] toBooleanArray(long[] input) {
        boolean[] output = new boolean[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] != 0L;
        return output;
    }

    public static boolean[] toBooleanArray(float[] input) {
        boolean[] output = new boolean[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] != 0.0f;
        return output;
    }

    public static boolean[] toBooleanArray(double[] input) {
        boolean[] output = new boolean[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] != 0.0;
        return output;
    }

    /** Converts a float array to boolean: nonzero → true. */
    public static boolean[] fromFloat(float[] elements) {
        boolean[] ret = new boolean[elements.length];
        for (int i = 0; i < elements.length; i++) ret[i] = elements[i] != 0.0f;
        return ret;
    }

    /** Single-value boolean from int (0 → false, nonzero → true). */
    public static int fromBoolean(boolean bool) {
        return bool ? 1 : 0;
    }

    // -------------------------------------------------------------------------
    // toInt* / toInts
    // -------------------------------------------------------------------------

    public static int[] toIntArray(short[] input) {
        int[] output = new int[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static int[] toIntArray(boolean[] input) {
        int[] output = new int[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] ? 1 : 0;
        return output;
    }

    public static int[] toIntArray(char[] input) {
        int[] output = new int[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static int[] toIntArray(int[] input) {
        int[] output = new int[input.length];
        System.arraycopy(input, 0, output, 0, input.length);
        return output;
    }

    public static int[] toIntArray(long[] input) {
        int[] output = new int[input.length];
        for (int i = 0; i < input.length; i++) output[i] = (int) input[i];
        return output;
    }

    public static int[] toIntArray(float[] input) {
        int[] output = new int[input.length];
        for (int i = 0; i < input.length; i++) output[i] = (int) input[i];
        return output;
    }

    public static int[] toIntArray(double[] input) {
        int[] output = new int[input.length];
        for (int i = 0; i < input.length; i++) output[i] = (int) input[i];
        return output;
    }

    /** Decode a raw byte[] (4 bytes per int, big-endian via ByteBuffer) → int[]. */
    public static int[] toIntArray(byte[] byteArray) {
        int times = Integer.SIZE / Byte.SIZE;
        int[] ints = new int[byteArray.length / times];
        for (int i = 0; i < ints.length; i++)
            ints[i] = ByteBuffer.wrap(byteArray, i * times, times).getInt();
        return ints;
    }

    /** Simple element-wise byte → int cast (no byte-buffer decoding). */
    public static int[] toIntArraySimple(byte[] byteArray) {
        int[] ints = new int[byteArray.length];
        for (int i = 0; i < ints.length; i++) ints[i] = byteArray[i];
        return ints;
    }

    public static int[] toInts(boolean[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i] ? 1 : 0;
        return ret;
    }

    public static int[] toInts(byte[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static int[] toInts(short[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static int[] toInts(float[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = (int) data[i];
        return ret;
    }

    public static int[] toInts(double[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = (int) data[i];
        return ret;
    }

    public static int[] toInts(long[] array) {
        int[] retVal = new int[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (int) array[i];
        return retVal;
    }

    public static int[] toInt(short[] v) {
        int[] ret = new int[v.length];
        for (int i = 0; i < v.length; i++) ret[i] = v[i];
        return ret;
    }

    public static int[] toInt(byte[] v) {
        int[] ret = new int[v.length];
        for (int i = 0; i < v.length; i++) ret[i] = v[i];
        return ret;
    }

    public static int[] toInt(char[] v) {
        int[] ret = new int[v.length];
        for (int i = 0; i < v.length; i++) ret[i] = v[i];
        return ret;
    }

    // -------------------------------------------------------------------------
    // toDouble* / toDoubles
    // -------------------------------------------------------------------------

    public static double[] toDoubleArray(short[] input) {
        double[] output = new double[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static double[] toDoubleArray(char[] input) {
        double[] output = new double[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static double[] toDoubleArray(boolean[] input) {
        double[] output = new double[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] ? 1.0 : 0.0;
        return output;
    }

    public static double[] toDoubleArray(int[] input) {
        double[] output = new double[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static double[] toDoubleArray(long[] input) {
        double[] output = new double[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static double[] toDoubleArray(float[] input) {
        double[] output = new double[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static double[] toDoubleArray(double[] input) {
        double[] output = new double[input.length];
        System.arraycopy(input, 0, output, 0, input.length);
        return output;
    }

    /** Decode a raw byte[] (8 bytes per double, big-endian via ByteBuffer) → double[]. */
    public static double[] toDoubleArray(byte[] byteArray) {
        int times = Double.SIZE / Byte.SIZE;
        double[] doubles = new double[byteArray.length / times];
        for (int i = 0; i < doubles.length; i++)
            doubles[i] = ByteBuffer.wrap(byteArray, i * times, times).getDouble();
        return doubles;
    }

    /** Simple element-wise byte → double cast (no byte-buffer decoding). */
    public static double[] toDoubleArraySimple(byte[] byteArray) {
        double[] doubles = new double[byteArray.length];
        for (int i = 0; i < doubles.length; i++) doubles[i] = byteArray[i];
        return doubles;
    }

    public static double[] toDoubles(int[] ints) {
        double[] ret = new double[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static double[] toDoubles(long[] ints) {
        double[] ret = new double[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static double[] toDoubles(float[] ints) {
        double[] ret = new double[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static double[] toDoubles(int[][] ints) {
        return toDoubles(Ints.concat(ints));
    }

    public static double[] toDouble(boolean[] data) {
        double[] ret = new double[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i] ? 1.0 : 0.0;
        return ret;
    }

    public static double[] toDouble(byte[] data) {
        double[] ret = new double[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static double[] toDouble(int[] data) {
        double[] ret = new double[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static double[] toDouble(long[] data) {
        double[] ret = new double[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static double[] toDouble(float[] v) {
        double[] ret = new double[v.length];
        for (int i = 0; i < v.length; i++) ret[i] = v[i];
        return ret;
    }

    // -------------------------------------------------------------------------
    // toLong* / toLongs
    // -------------------------------------------------------------------------

    public static long[] toLongArray(byte[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static long[] toLongArray(boolean[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] ? 1 : 0;
        return output;
    }

    public static long[] toLongArray(short[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static long[] toLongArray(char[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static long[] toLongArrayInt(int[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static long[] toLongArrayFloat(float[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = (long) input[i];
        return output;
    }

    public static long[] toLongArray(double[] input) {
        long[] output = new long[input.length];
        for (int i = 0; i < input.length; i++) output[i] = (long) input[i];
        return output;
    }

    public static long[] toLongArray(long[] input) {
        long[] output = new long[input.length];
        System.arraycopy(input, 0, output, 0, input.length);
        return output;
    }

    public static long[] toLongArray(int[] intArray) {
        if (intArray == null) return null;
        long[] ret = new long[intArray.length];
        for (int i = 0; i < intArray.length; i++) ret[i] = intArray[i];
        return ret;
    }

    public static long[] toLongArray(float[] array) {
        val ret = new long[array.length];
        for (int i = 0; i < array.length; i++) ret[i] = (long) array[i];
        return ret;
    }

    public static long[] toLongs(byte[] data) {
        val ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static long[] toLongs(boolean[] data) {
        val ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i] ? 1 : 0;
        return ret;
    }

    public static long[] toLongs(short[] data) {
        val ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static long[] toLongs(int[] data) {
        val ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = data[i];
        return ret;
    }

    public static long[] toLongs(float[] data) {
        val ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = (long) data[i];
        return ret;
    }

    public static long[] toLongs(double[] data) {
        val ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = (long) data[i];
        return ret;
    }

    // -------------------------------------------------------------------------
    // toFloat* / toFloats
    // -------------------------------------------------------------------------

    public static float[] toFloatArray(short[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static float[] toFloatArray(boolean[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i] ? 1.0f : 0.0f;
        return output;
    }

    public static float[] toFloatArray(char[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static float[] toFloatArray(int[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static float[] toFloatArray(long[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) output[i] = input[i];
        return output;
    }

    public static float[] toFloatArray(double[] input) {
        float[] output = new float[input.length];
        for (int i = 0; i < input.length; i++) output[i] = (float) input[i];
        return output;
    }

    public static float[] toFloatArray(float[] input) {
        float[] output = new float[input.length];
        System.arraycopy(input, 0, output, 0, input.length);
        return output;
    }

    /** Decode a raw byte[] (4 bytes per float, big-endian via ByteBuffer) → float[]. */
    public static float[] toFloatArray(byte[] byteArray) {
        int times = Float.SIZE / Byte.SIZE;
        float[] doubles = new float[byteArray.length / times];
        for (int i = 0; i < doubles.length; i++)
            doubles[i] = ByteBuffer.wrap(byteArray, i * times, times).getFloat();
        return doubles;
    }

    /** Simple element-wise byte → float cast (no byte-buffer decoding). */
    public static float[] toFloatArraySimple(byte[] byteArray) {
        float[] doubles = new float[byteArray.length];
        for (int i = 0; i < doubles.length; i++) doubles[i] = byteArray[i];
        return doubles;
    }

    public static float[] toFloats(int[][] ints) {
        return toFloats(Ints.concat(ints));
    }

    public static float[] toFloats(boolean[] ints) {
        float[] ret = new float[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i] ? 1f : 0f;
        return ret;
    }

    public static float[] toFloats(byte[] ints) {
        float[] ret = new float[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static float[] toFloats(short[] ints) {
        float[] ret = new float[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static float[] toFloats(int[] ints) {
        float[] ret = new float[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static float[] toFloats(long[] ints) {
        float[] ret = new float[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = ints[i];
        return ret;
    }

    public static float[] toFloats(double[] ints) {
        float[] ret = new float[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (float) ints[i];
        return ret;
    }

    // -------------------------------------------------------------------------
    // toShort* / toShorts
    // -------------------------------------------------------------------------

    public static short[] toShorts(long[] ints) {
        val ret = new short[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (short) ints[i];
        return ret;
    }

    public static short[] toShorts(byte[] ints) {
        val ret = new short[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (short) ints[i];
        return ret;
    }

    public static short[] toShorts(boolean[] ints) {
        short[] ret = new short[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (short) (ints[i] ? 1 : 0);
        return ret;
    }

    public static short[] toShorts(int[] ints) {
        short[] ret = new short[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (short) ints[i];
        return ret;
    }

    public static short[] toShorts(float[] ints) {
        short[] ret = new short[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (short) ints[i];
        return ret;
    }

    public static short[] toShorts(double[] ints) {
        short[] ret = new short[ints.length];
        for (int i = 0; i < ints.length; i++) ret[i] = (short) ints[i];
        return ret;
    }

    // -------------------------------------------------------------------------
    // toByte* / toBytes / toByteArray*
    // -------------------------------------------------------------------------

    public static byte[] toBytes(int[] array) {
        val retVal = new byte[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (byte) array[i];
        return retVal;
    }

    public static byte[] toBytes(short[] array) {
        val retVal = new byte[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (byte) array[i];
        return retVal;
    }

    public static byte[] toBytes(boolean[] array) {
        val retVal = new byte[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (byte) (array[i] ? 1 : 0);
        return retVal;
    }

    public static byte[] toBytes(float[] array) {
        val retVal = new byte[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (byte) array[i];
        return retVal;
    }

    public static byte[] toBytes(double[] array) {
        val retVal = new byte[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (byte) array[i];
        return retVal;
    }

    public static byte[] toBytes(long[] array) {
        val retVal = new byte[array.length];
        for (int i = 0; i < array.length; i++) retVal[i] = (byte) array[i];
        return retVal;
    }

    /** Encode double[] → raw bytes (8 bytes per element, big-endian). */
    public static byte[] toByteArray(double[] doubleArray) {
        int times = Double.SIZE / Byte.SIZE;
        byte[] bytes = new byte[doubleArray.length * times];
        for (int i = 0; i < doubleArray.length; i++)
            ByteBuffer.wrap(bytes, i * times, times).putDouble(doubleArray[i]);
        return bytes;
    }

    /** Encode long[] → raw bytes (8 bytes per element, big-endian). */
    public static byte[] toByteArray(long[] longArray) {
        int times = Long.SIZE / Byte.SIZE;
        byte[] bytes = new byte[longArray.length * times];
        for (int i = 0; i < longArray.length; i++)
            ByteBuffer.wrap(bytes, i * times, times).putLong(longArray[i]);
        return bytes;
    }

    /** Simple element-wise long → byte cast (not a full 8-byte-per-element encode). */
    public static byte[] toByteArraySimple(long[] longArray) {
        byte[] bytes = new byte[longArray.length];
        for (int i = 0; i < longArray.length; i++) bytes[i] = (byte) longArray[i];
        return bytes;
    }

    /** Encode float[] → raw bytes (4 bytes per element, big-endian). */
    public static byte[] toByteArray(float[] doubleArray) {
        int times = Float.SIZE / Byte.SIZE;
        byte[] bytes = new byte[doubleArray.length * times];
        for (int i = 0; i < doubleArray.length; i++)
            ByteBuffer.wrap(bytes, i * times, times).putFloat(doubleArray[i]);
        return bytes;
    }

    /** Encode int[] → raw bytes (4 bytes per element, big-endian). */
    public static byte[] toByteArray(int[] intArray) {
        int times = Integer.SIZE / Byte.SIZE;
        byte[] bytes = new byte[intArray.length * times];
        for (int i = 0; i < intArray.length; i++)
            ByteBuffer.wrap(bytes, i * times, times).putInt(intArray[i]);
        return bytes;
    }

    // -------------------------------------------------------------------------
    // Round-to-odd narrowing
    // -------------------------------------------------------------------------

    /**
     * Narrows {@code value} to a float that rounds to nearest-even into half/bfloat16 precision
     * exactly as if {@code value} had been rounded to that precision directly in one step.
     *
     * <p>Narrowing a double straight to half/bfloat16 by first casting to {@code float} and then
     * rounding that float double-rounds: the first rounding (double -&gt; float) can itself land
     * exactly on the midpoint between two representable halfs/bfloat16s, which the second rounding
     * (float -&gt; half/bfloat16) then breaks the wrong way. Rounding to odd instead (truncated
     * toward zero, with the least-significant bit forced to 1 whenever the truncation was inexact)
     * keeps which side of every narrower midpoint the value lies on, so rounding the odd float to
     * nearest-even into a type of at most 22 significant bits (half has 11, bfloat16 has 8) is
     * provably equal to rounding the original value once (Boldo &amp; Melquiond, "Emulation of FMA
     * and correctly rounded sums: proved algorithms using rounding to odd", 2008). This is a direct
     * port of {@code sd::floatRoundedToOdd(double)} in {@code libnd4j/include/types/round_to_odd.h}.
     *
     * @param value a double
     * @return a float one correctly-rounded step away from {@code value}
     */
    public static float floatRoundedToOdd(double value) {
        final float nearest = (float) value;
        // (double) nearest == value: the cast was exact, nothing to round again.
        // value != value: value is NaN, and (float) NaN is already NaN.
        if ((double) nearest == value || value != value) {
            return nearest;
        }
        int bits = Float.floatToRawIntBits(nearest);
        // Rounding to nearest went past the value, away from zero: one step back toward zero is
        // the truncation. The encoding is sign-magnitude, so decrementing the bit pattern shrinks
        // the magnitude regardless of sign; an infinity steps down to +-FLT_MAX.
        if (value > 0 ? nearest > value : nearest < value) {
            bits -= 1;
        }
        bits |= 1;
        return Float.intBitsToFloat(bits);
    }

    /**
     * Port of {@code sd::floatRoundedToOdd(long long)} / {@code sd::floatRoundedToOdd(unsigned long
     * long)} (round_to_odd.h), collapsed into the single overload Java needs since it has no
     * unsigned 64-bit type. See {@link #floatRoundedToOdd(double)}. Half-precision integer writes
     * never need this: a {@code long} magnitude that rounds inexactly to a float is always at or
     * beyond 2^24, which already overflows half's finite range, so plain {@code (float) value} is
     * sufficient when narrowing an integer straight to half.
     *
     * @param value a long
     * @return a float one correctly-rounded step away from {@code value}
     */
    public static float floatRoundedToOdd(long value) {
        // Two's-complement wraparound: -Long.MIN_VALUE overflows back to Long.MIN_VALUE, whose bit
        // pattern is already the correct unsigned magnitude (2^63). Every unsigned operation below
        // (compareUnsigned, >>>) treats that bit pattern correctly regardless of its signed value.
        final long magnitude = value < 0 ? -value : value;
        final float rounded = floatRoundedToOddUnsignedMagnitude(magnitude);
        return value < 0 ? -rounded : rounded;
    }

    /**
     * {@code magnitude} is treated as an unsigned 64-bit value (see {@link #floatRoundedToOdd(long)}).
     * Below 2^53 it is exact as a double, so rounding it to odd is just {@link #floatRoundedToOdd(double)}.
     * At or above 2^53 the low 11 bits a double would round away are folded into a sticky low bit
     * first: that double is the integer rounded to odd at 43 or more bits, and rounding to odd at 43
     * bits and then at 24 is rounding to odd at 24.
     */
    private static float floatRoundedToOddUnsignedMagnitude(long magnitude) {
        if (Long.compareUnsigned(magnitude, 1L << 53) < 0) {
            return floatRoundedToOdd((double) magnitude);
        }
        final long kept = (magnitude >>> 11) | ((magnitude & 0x7FFL) != 0L ? 1L : 0L);
        return floatRoundedToOdd((double) kept * 2048.0);
    }

    // -------------------------------------------------------------------------
    // Half-precision (FP16) conversions
    // -------------------------------------------------------------------------

    /**
     * Convert a single float to its IEEE 754 half-precision (FP16) bit pattern,
     * stored as a short. The rounding is libnd4j's float16 conversion
     * (cpu_float2ihalf_rn, the host twin of __float2half_rn), so a half built
     * here holds the bits a native cast would: round to nearest even, the sign
     * of zero kept, subnormals rounded at their own precision, magnitudes of
     * 65520 and above to infinity, and every NaN to 0x7fff.
     */
    public static short fromFloat(float v) {
        final int bits = Float.floatToRawIntBits(v);
        final int magnitude = bits & 0x7fffffff;
        if (magnitude > 0x7f800000) return (short) 0x7fff;
        final int sign = (bits >>> 16) & 0x8000;
        if (magnitude > 0x477fefff) return (short) (sign | 0x7c00);
        // At most half the smallest subnormal: the tie rounds to the even zero.
        if (magnitude < 0x33000001) return (short) sign;

        int exponent = magnitude >>> 23;
        int mantissa = magnitude & 0x7fffff;
        final int shift;
        if (exponent > 0x70) {
            shift = 13;
            exponent -= 0x70;
        } else {
            // Subnormal half: the implicit bit joins the mantissa, which then
            // drops the bits below 2^-24.
            shift = 0x7e - exponent;
            exponent = 0;
            mantissa |= 0x800000;
        }
        final int lsb = 1 << shift;
        final int halfLsb = lsb >>> 1;
        final int remainder = mantissa & (lsb - 1);
        mantissa >>>= shift;
        if (remainder > halfLsb || (remainder == halfLsb && (mantissa & 1) != 0)) {
            ++mantissa;
            if ((mantissa & 0x3ff) == 0) {
                ++exponent;
                mantissa = 0;
            }
        }
        return (short) (sign | (exponent << 10) | mantissa);
    }

    public static short toHalf(float data) {
        return fromFloat(data);
    }

    public static short toHalf(double data) {
        return fromFloat(floatRoundedToOdd(data));
    }

    /** The float a half-precision (FP16) bit pattern holds; every half is exactly a float. */
    public static float halfToFloat(short half) {
        final int bits = half & 0xffff;
        final int sign = (bits & 0x8000) << 16;
        final int exponent = (bits >>> 10) & 0x1f;
        final int mantissa = bits & 0x3ff;
        if (exponent == 0) {
            // Zero or subnormal: mantissa * 2^-24 is exact in float.
            return Float.intBitsToFloat(sign | Float.floatToRawIntBits(mantissa * 0x1p-24f));
        }
        if (exponent == 0x1f) {
            return Float.intBitsToFloat(sign | 0x7f800000 | (mantissa << 13));
        }
        return Float.intBitsToFloat(sign | ((exponent + 112) << 23) | (mantissa << 13));
    }

    public static short[] toHalfs(boolean[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat(data[i] ? 1 : 0);
        return ret;
    }

    public static short[] toHalfs(byte[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat(data[i]);
        return ret;
    }

    public static short[] toHalfs(short[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat(data[i]);
        return ret;
    }

    public static short[] toHalfs(float[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat(data[i]);
        return ret;
    }

    public static short[] toHalfs(int[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat((float) data[i]);
        return ret;
    }

    public static short[] toHalfs(long[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat((float) data[i]);
        return ret;
    }

    public static short[] toHalfs(double[] data) {
        // Round-to-odd avoids double-rounding: a plain (float) cast can land a double exactly on
        // a half midpoint, which then rounds to even the wrong way.
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = fromFloat(floatRoundedToOdd(data[i]));
        return ret;
    }

    // -------------------------------------------------------------------------
    // BFloat16 conversions
    // -------------------------------------------------------------------------

    /**
     * Convert a half-precision (FP16) bit pattern to a bfloat16 bit pattern,
     * through the float the half holds, as libnd4j's bfloat16(float16) does.
     */
    public static short toBFloat16(short data) {
        return toBFloat16(halfToFloat(data));
    }

    /**
     * Convert a float to its bfloat16 bit pattern with libnd4j's bfloat16
     * rounding: round to nearest even, where magnitudes that round past the
     * largest finite value become infinity, and every NaN becomes 0x7fc0.
     */
    public static short toBFloat16(float data) {
        final int bits = Float.floatToRawIntBits(data);
        if ((bits & 0x7fffffff) > 0x7f800000) return (short) 0x7fc0;
        return (short) ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16);
    }

    public static short toBFloat16(double data) {
        return toBFloat16(floatRoundedToOdd(data));
    }

    public static short longToBFloat16(long l) {
        return toBFloat16(floatRoundedToOdd(l));
    }

    public static float bfloat16ToFloat(short b) {
        int sign     = b >>> 15;
        int exp      = (b >>> 7) & 0xFF;
        int fraction = b & 0x7F;
        fraction <<= 16;
        int floatBits = (sign << 31) | (exp << 23) | fraction;
        return Float.intBitsToFloat(floatBits);
    }

    public static double bfloat16ToDouble(short b) {
        return bfloat16ToFloat(b);
    }

    public static long bfloat16ToLong(short b) {
        return (long) bfloat16ToFloat(b);
    }

    public static int bfloat16ToInt(short b) {
        return (int) bfloat16ToFloat(b);
    }

    /**
     * Convert a bfloat16 bit pattern to a half-precision (FP16) bit pattern,
     * through the float the bfloat16 holds, as libnd4j's float16(bfloat16) does.
     */
    public static short bfloat16ToShort(short b) {
        return fromFloat(bfloat16ToFloat(b));
    }

    public static short[] toBfloats(double[] data) {
        // Round-to-odd avoids double-rounding: toBFloat16(double) already routes through it (see
        // above), this just does so once per element instead of relying on overload resolution.
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16(floatRoundedToOdd(data[i]));
        return ret;
    }

    public static short[] toBfloats(boolean[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16(data[i] ? 1.0 : 0.0);
        return ret;
    }

    public static short[] toBfloats(byte[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16(data[i]);
        return ret;
    }

    public static short[] toBfloats(short[] data) {
        float[] ret = new float[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16((float) data[i]);
        return ArrayTypeConverters.toShorts(ret);
    }

    public static short[] toBfloats(float[] data) {
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16(data[i]);
        return ret;
    }

    public static short[] toBfloats(int[] data) {
        // Round-to-odd avoids double-rounding: ints at or beyond 2^24 aren't exact as a float, and
        // a plain widening cast can land exactly on a bfloat16 midpoint, rounding it the wrong way.
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16(floatRoundedToOdd((long) data[i]));
        return ret;
    }

    public static short[] toBfloats(long[] data) {
        // See toBfloats(int[]): same double-rounding hazard, routed through the long overload.
        short[] ret = new short[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toBFloat16(floatRoundedToOdd(data[i]));
        return ret;
    }

    // -------------------------------------------------------------------------
    // Unsigned integer bit patterns
    // -------------------------------------------------------------------------

    /**
     * The bit pattern of {@code value} truncated to an unsigned 64-bit integer. A plain {@code (long)}
     * cast saturates at 2^63; this keeps [2^63, 2^64) and saturates at 2^64 - 1 above it. Values below
     * 2^63, negatives and NaN convert as the {@code (long)} cast does.
     */
    public static long toUInt64Bits(double value) {
        return value >= 0x1p63 ? (long) (value - 0x1p63) ^ Long.MIN_VALUE : (long) value;
    }

    public static long[] toUInt64Bits(double[] data) {
        long[] ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toUInt64Bits(data[i]);
        return ret;
    }

    public static long[] toUInt64Bits(float[] data) {
        long[] ret = new long[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = toUInt64Bits(data[i]);
        return ret;
    }

    /**
     * The bit patterns of {@code data} truncated to unsigned 32-bit integers. A plain {@code (int)} cast
     * saturates at 2^31; this keeps [2^31, 2^32), as the store of a long into a UINT32 buffer does.
     */
    public static int[] toUInt32Bits(double[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = (int) (long) data[i];
        return ret;
    }

    public static int[] toUInt32Bits(float[] data) {
        int[] ret = new int[data.length];
        for (int i = 0; i < ret.length; i++) ret[i] = (int) (long) data[i];
        return ret;
    }

    /** The unsigned value of a 64-bit pattern, as {@code Long.toUnsignedString} reads it. */
    private static BigInteger unsignedBigInteger(long bits) {
        BigInteger value = BigInteger.valueOf(bits);
        return bits < 0 ? value.add(BigInteger.ONE.shiftLeft(64)) : value;
    }

    // -------------------------------------------------------------------------
    // BigInteger conversions
    // -------------------------------------------------------------------------

    public static BigInteger[] toBigInteger(byte[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = BigInteger.valueOf(input[i]);
        return ret;
    }

    public static BigInteger[] toBigInteger(short[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = BigInteger.valueOf(input[i]);
        return ret;
    }

    public static BigInteger[] toBigInteger(long[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = BigInteger.valueOf(input[i]);
        return ret;
    }

    public static BigInteger[] toBigInteger(boolean[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = BigInteger.valueOf(input[i] ? 1L : 0L);
        return ret;
    }

    // Values at or above 2^63 keep their unsigned magnitude (a (long) cast saturates them); the
    // UINT64 buffers these feed store the low 64 bits.
    public static BigInteger[] toBigInteger(float[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = input[i] >= 0x1p63f
                ? unsignedBigInteger(toUInt64Bits(input[i])) : BigInteger.valueOf((long) input[i]);
        return ret;
    }

    public static BigInteger[] toBigInteger(double[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = input[i] >= 0x1p63
                ? unsignedBigInteger(toUInt64Bits(input[i])) : BigInteger.valueOf((long) input[i]);
        return ret;
    }

    public static BigInteger[] toBigInteger(int[] input) {
        BigInteger[] ret = new BigInteger[input.length];
        for (int i = 0; i < input.length; i++) ret[i] = BigInteger.valueOf(input[i]);
        return ret;
    }

    // -------------------------------------------------------------------------
    // toPrimitives (boxed → primitive, up to rank 4)
    // -------------------------------------------------------------------------

    public static long[] toPrimitives(Long[] array) {
        val res = new long[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static int[] toPrimitives(Integer[] array) {
        val res = new int[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static short[] toPrimitives(Short[] array) {
        val res = new short[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static byte[] toPrimitives(Byte[] array) {
        val res = new byte[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static float[] toPrimitives(Float[] array) {
        val res = new float[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static double[] toPrimitives(Double[] array) {
        val res = new double[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static boolean[] toPrimitives(Boolean[] array) {
        val res = new boolean[array.length];
        for (int e = 0; e < array.length; e++) res[e] = array[e];
        return res;
    }

    public static long[][] toPrimitives(Long[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new long[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static int[][] toPrimitives(Integer[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new int[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static short[][] toPrimitives(Short[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new short[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static byte[][] toPrimitives(Byte[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new byte[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static double[][] toPrimitives(Double[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new double[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static float[][] toPrimitives(Float[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new float[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static boolean[][] toPrimitives(Boolean[][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new boolean[array.length][array[0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++) res[i][j] = array[i][j];
        return res;
    }

    public static long[][][] toPrimitives(Long[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new long[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static int[][][] toPrimitives(Integer[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new int[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static short[][][] toPrimitives(Short[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new short[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static byte[][][] toPrimitives(Byte[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new byte[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static double[][][] toPrimitives(Double[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new double[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static float[][][] toPrimitives(Float[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new float[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static boolean[][][] toPrimitives(Boolean[][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new boolean[array.length][array[0].length][array[0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++) res[i][j][k] = array[i][j][k];
        return res;
    }

    public static long[][][][] toPrimitives(Long[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new long[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }

    public static int[][][][] toPrimitives(Integer[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new int[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }

    public static short[][][][] toPrimitives(Short[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new short[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }

    public static byte[][][][] toPrimitives(Byte[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new byte[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }

    public static double[][][][] toPrimitives(Double[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new double[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }

    public static float[][][][] toPrimitives(Float[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new float[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }

    public static boolean[][][][] toPrimitives(Boolean[][][][] array) {
        ArrayUtil.assertNotRagged(array);
        val res = new boolean[array.length][array[0].length][array[0][0].length][array[0][0][0].length];
        for (int i = 0; i < array.length; i++)
            for (int j = 0; j < array[0].length; j++)
                for (int k = 0; k < array[0][0].length; k++)
                    for (int l = 0; l < array[0][0][0].length; l++) res[i][j][k][l] = array[i][j][k][l];
        return res;
    }
}
