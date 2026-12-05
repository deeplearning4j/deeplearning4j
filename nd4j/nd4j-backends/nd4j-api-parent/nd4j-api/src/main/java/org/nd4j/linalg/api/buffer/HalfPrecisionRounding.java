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

import org.nd4j.common.util.ArrayTypeConverters;

/**
 * Bit-level conversions used to write HALF and BFLOAT16 {@link DataBuffer} elements so that a
 * Java-side write agrees, bit-for-bit, with libnd4j's native float16/bfloat16 conversions.
 *
 * <p>javacpp's {@code HalfIndexer.fromFloat(float)} rounds ties away from zero and saturates the
 * floats in [65520, 65536) to 65504, and {@code Bfloat16Indexer.fromFloat(float)} truncates, so
 * writing through a plain javacpp indexer disagrees with a native
 * {@code castTo(HALF)}/{@code castTo(BFLOAT16)}. {@link #halfBits(float)} and {@link #bfloat16Bits(float)}
 * delegate to the already-correct round-to-nearest-even ports in {@link ArrayTypeConverters}
 * ({@code fromFloat} mirrors libnd4j's {@code cpu_float2ihalf_rn}; {@code toBFloat16} mirrors
 * {@code bfloat16::operator=(const float&)}) so there is a single implementation of each algorithm.
 *
 * <p>Narrowing a {@code double} or a 64-bit integer straight to half/bfloat16 precision by first
 * casting to {@code float} double-rounds: the first rounding (double/long -&gt; float) can itself land
 * exactly on the midpoint between two representable halfs/bfloat16s, which the second rounding
 * (float -&gt; half/bfloat16) then breaks the wrong way. {@link #floatRoundedToOdd(double)} and
 * {@link #floatRoundedToOdd(long)} avoid this by narrowing through an intermediate float that is
 * truncated toward zero with its least-significant bit forced to 1 whenever the truncation was
 * inexact ("round to odd"). Rounding that odd float to nearest-even into a type with at most 22
 * significant bits (half has 11, bfloat16 has 8) is then provably equal to rounding the original
 * value once (Boldo &amp; Melquiond, "Emulation of FMA and correctly rounded sums: proved algorithms
 * using rounding to odd", 2008). Both delegate to the direct ports of {@code sd::floatRoundedToOdd}
 * ({@code libnd4j/include/types/round_to_odd.h}) that live in {@link ArrayTypeConverters}, which
 * {@code toHalf(double)}/{@code toBFloat16(double)}/{@code longToBFloat16(long)} and the bulk
 * {@code toHalfs}/{@code toBfloats} array converters there use for the same reason, so there is a
 * single implementation shared by both modules.
 */
public final class HalfPrecisionRounding {

    private HalfPrecisionRounding() {
    }

    /**
     * @param value a float
     * @return the half-precision bit pattern nearest {@code value}, rounding ties to even.
     */
    public static short halfBits(float value) {
        return ArrayTypeConverters.fromFloat(value);
    }

    /**
     * @param value a float
     * @return the bfloat16 bit pattern nearest {@code value}, rounding ties to even.
     */
    public static short bfloat16Bits(float value) {
        return ArrayTypeConverters.toBFloat16(value);
    }

    /**
     * Narrows {@code value} to a float that rounds to nearest-even into half/bfloat16 precision
     * exactly as if {@code value} had been rounded to that precision directly in one step,
     * avoiding the double-rounding error of a plain {@code (float) value} cast. See the class
     * documentation; delegates to {@link ArrayTypeConverters#floatRoundedToOdd(double)}.
     *
     * @param value a double
     * @return a float one correctly-rounded step away from {@code value}
     */
    public static float floatRoundedToOdd(double value) {
        return ArrayTypeConverters.floatRoundedToOdd(value);
    }

    /**
     * Long counterpart of {@link #floatRoundedToOdd(double)}. Half-precision integer writes never
     * need this: a {@code long} magnitude that rounds inexactly to a float is always at or beyond
     * 2^24, which already overflows half's finite range, so plain {@code (float) value} is
     * sufficient for HALF integer puts. Delegates to
     * {@link ArrayTypeConverters#floatRoundedToOdd(long)}.
     *
     * @param value a long
     * @return a float one correctly-rounded step away from {@code value}
     */
    public static float floatRoundedToOdd(long value) {
        return ArrayTypeConverters.floatRoundedToOdd(value);
    }

    /**
     * Bulk form of {@link #floatRoundedToOdd(double)} for bulk HALF/BFLOAT16 {@code put(double[])}.
     *
     * @param input source elements
     * @return a new array the same length as {@code input}, each element rounded to odd
     */
    public static float[] floatArrayRoundedToOdd(double[] input) {
        final float[] out = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            out[i] = floatRoundedToOdd(input[i]);
        }
        return out;
    }

    /**
     * Bulk form of {@link #floatRoundedToOdd(long)} for bulk BFLOAT16 {@code put(long[])}.
     *
     * @param input source elements
     * @return a new array the same length as {@code input}, each element rounded to odd
     */
    public static float[] floatArrayRoundedToOdd(long[] input) {
        final float[] out = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            out[i] = floatRoundedToOdd(input[i]);
        }
        return out;
    }

    /**
     * Bulk form of {@link #floatRoundedToOdd(long)} for bulk BFLOAT16 {@code put(int[])}. An
     * {@code int} always converts to {@code float} exactly only up to 2^24; beyond that this still
     * needs the same round-to-odd treatment as a {@code long}, so each element is widened and routed
     * through {@link #floatRoundedToOdd(long)} rather than cast directly.
     *
     * @param input source elements
     * @return a new array the same length as {@code input}, each element rounded to odd
     */
    public static float[] floatArrayRoundedToOdd(int[] input) {
        final float[] out = new float[input.length];
        for (int i = 0; i < input.length; i++) {
            out[i] = floatRoundedToOdd((long) input[i]);
        }
        return out;
    }
}
