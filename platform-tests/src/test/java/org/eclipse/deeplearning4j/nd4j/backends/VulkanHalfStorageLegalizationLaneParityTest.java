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
 *  *  distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  *  WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  *  License for the specific language governing permissions and limitations
 *  *  under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@code TypeLegalization::FP16_WIDEN_NARROW} parity: on a Vulkan device without native fp16
 * (shaderFloat16), HALF is held as its UINT16 code and every f16&harr;f32 conversion goes through the
 * central software lowering — {@code composeHalfBitsToFloat} ({@code cpu_ihalf2float}, bit for bit,
 * all 65536 codes) and {@code composeFloatToHalfBits} ({@code cpu_float2ihalf_rn}, bit for bit).
 * These tests drive the conversions and one transcendental through SameDiff on the Vulkan backend and
 * hold them to native's float16 semantics, reproduced in Java exactly.
 *
 * <p>Skip rules: the test assumes the selected device does NOT enable fp16 compute — a device that
 * holds HALF natively takes the vendor path this legalization replaces. A device with neither fp16
 * compute nor 16-bit storage has no HALF row on any lane and fails loudly at the first exec.
 *
 * <p>Run from platform-tests:
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn --log-file vulkan-half-legalization.log -Ptest-vulkan
 *       -Dtest=VulkanHalfStorageLegalizationLaneParityTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("TypeLegalization::FP16_WIDEN_NARROW: the Vulkan HALF storage legalization parity")
public class VulkanHalfStorageLegalizationLaneParityTest {

    private static final int CODES = 65536;

    private static VulkanNativeOps nativeOps;
    private static int deviceId = -1;
    private static String deviceName;

    @BeforeAll
    static void setup() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN,
                "run with -Ptest-vulkan: the FP16_WIDEN_NARROW legalization is the Vulkan/Level Zero chip's path");
        nativeOps = NativeOpsHolder.getInstance().getVulkanNativeOps();
        assumeTrue(nativeOps.getAvailableDevices() > 0, "no Vulkan device enumerates");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        deviceId = selection.deviceId();
        deviceName = selection.deviceName();
        selection.activate();
        assumeFalse(VulkanTestDevices.isFp16Enabled(nativeOps, deviceId),
                deviceName + " holds HALF natively (shaderFloat16): the vendor path runs, not the legalization");
    }

    @AfterAll
    static void teardown() {
        if (deviceId >= 0) {
            log.info("VulkanHalfStorageLegalizationLaneParityTest done on device {}", deviceName);
        }
    }

    // ── the Java references: ConversionCompositions.h's two contracts, exactly ──

    /**
     * {@code composeHalfBitsToFloat} ({@code cpu_ihalf2float}, bit for bit) for all 65536 codes:
     * a subnormal is {@code mantissa * 2^-24}, an infinity keeps its sign, and every NaN is the
     * canonical FLOAT32 NaN 0x7FFFFFFF.
     */
    private static float widenHalf(int code) {
        final int sign = (code & 0x8000) << 16;
        final int exponent = (code >> 10) & 0x1F;
        final int mantissa = code & 0x3FF;
        int bits;
        if (exponent == 0) {
            if (mantissa == 0) {
                bits = sign;  // signed zero
            } else {
                // Subnormal: mantissa * 2^-24, one exact product.
                bits = Float.floatToRawIntBits(Float.intBitsToFloat(sign) * Float.intBitsToFloat(0x33800000) * mantissa);
            }
        } else if (exponent == 0x1F) {
            if (mantissa == 0) {
                bits = sign | 0x7F800000;  // +-infinity keeps its sign
            } else {
                bits = 0x7FFFFFFF;  // every NaN is the canonical FLOAT32 NaN
            }
        } else {
            bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
        }
        return Float.intBitsToFloat(bits);
    }

    /**
     * {@code composeFloatToHalfBits} ({@code cpu_float2ihalf_rn}, bit for bit): round to nearest even
     * once; a magnitude from 65520 up (and +-inf) is +-inf; a magnitude at or below 2^-25 is a signed
     * zero; the subnormal range rounds on the shifted significand with its carry into the smallest
     * normal; and every NaN is stored as the canonical 0x7FFF.
     */
    private static short narrowHalf(float value) {
        final int bits = Float.floatToRawIntBits(value);
        final int sign = (bits >>> 16) & 0x8000;
        final int biasedExponent = (bits >>> 23) & 0xFF;
        final int mantissa = bits & 0x7FFFFF;
        if (biasedExponent == 0xFF) {
            return (short) ((mantissa != 0) ? 0x7FFF : (sign | 0x7C00));
        }
        final int unbiased = biasedExponent == 0 ? Integer.MIN_VALUE : biasedExponent - 127;
        int code;
        if (unbiased >= -14) {
            // The half normal range (unbiased >= -14): round the 13 dropped FLOAT32 mantissa bits
            // into 10 half bits, ties to even. The carry may spill into the exponent — the 65520
            // midpoint (exponent 15, all mantissa ones, dropped >= the half point) becomes +-inf,
            // and exponent 31 (a magnitude from 65536 up) is the infinity region itself.
            final int halfExponent = unbiased + 15;
            final int high = mantissa >> 13;
            final int dropped = mantissa & 0x1FFF;
            if (halfExponent >= 0x1F) {
                code = 0x7C00;
            } else {
                code = (halfExponent << 10) | high;
                if (dropped > 0x1000 || (dropped == 0x1000 && (code & 1) != 0)) code++;
            }
        } else {
            // Below half's normal floor: the half subnormal range rounds on the shifted significand
            // with its carry into the smallest normal. In units of the half subnormal 2^-24 the value
            // is significand * 2^(unbiased + 1) (normals) — every FLOAT32 subnormal is below 2^-126,
            // far under 2^-25, so it is a signed zero here. unbiased in [-24, -15] shifts in [9, 23];
            // an increment past 0x3FF lands on 0x400 = the smallest normal (exponent 1, mantissa 0).
            final long significand = biasedExponent == 0 ? mantissa : (0x800000L | mantissa);
            final int shift = -(unbiased + 1);
            if (shift >= 1 && shift <= 63) {
                long whole = significand >> shift;
                final long remainder = significand & ((1L << shift) - 1);
                final long halfPoint = 1L << (shift - 1);
                if (remainder > halfPoint || (remainder == halfPoint && (whole & 1) != 0)) whole++;
                code = (int) whole;
            } else {
                code = 0;
            }
        }
        if (code == 0) return (short) sign;  // a magnitude at or below 2^-25 is a signed zero
        return (short) (sign | code);
    }

    /** The FLOAT32 bits of narrowing {@code value} to HALF and widening it back (the observable). */
    private static int expectedNarrowWidenBits(float value) {
        return Float.floatToRawIntBits(widenHalf(narrowHalf(value) & 0xFFFF));
    }

    // ── the SameDiff driver: every op on the Vulkan backend's compiled pipeline ──

    private static INDArray runCastToFloat(INDArray halfInput) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.HALF, halfInput.length());
        SDVariable y = x.castTo(DataType.FLOAT);
        Map<String, INDArray> out =
                sd.output(Collections.singletonMap("x", halfInput), Collections.singletonList(y.name()));
        return out.get(y.name());
    }

    private static INDArray runCastToHalfAndBack(INDArray floatInput) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, floatInput.length());
        SDVariable y = x.castTo(DataType.HALF).castTo(DataType.FLOAT);
        Map<String, INDArray> out =
                sd.output(Collections.singletonMap("x", floatInput), Collections.singletonList(y.name()));
        return out.get(y.name());
    }

    private static INDArray runHalfExp(INDArray halfInput) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.HALF, halfInput.length());
        SDVariable y = sd.math.exp(x);
        Map<String, INDArray> out =
                sd.output(Collections.singletonMap("x", halfInput), Collections.singletonList(y.name()));
        return out.get(y.name());
    }

    // ── the tests ──

    @Test
    @DisplayName("the widening of every HALF code is bit-exact with native's cpu_ihalf2float")
    void widenOfEveryHalfCodeIsBitExact() {
        final short[] codes = new short[CODES];
        for (int code = 0; code < CODES; code++) codes[code] = (short) code;
        final INDArray half = Nd4j.create(codes, new long[] {CODES}, DataType.HALF);
        final INDArray widened = runCastToFloat(half);
        assertEquals(DataType.FLOAT, widened.dataType(), "the widened output dtype");
        final float[] actual = widened.data().asFloat();
        int mismatches = 0;
        final StringBuilder first = new StringBuilder();
        for (int code = 0; code < CODES; code++) {
            final int expected = Float.floatToRawIntBits(widenHalf(code));
            final int got = Float.floatToRawIntBits(actual[code]);
            if (expected != got) {
                mismatches++;
                if (first.length() == 0) {
                    first.append(String.format("code 0x%04X: expected 0x%08X, got 0x%08X", code, expected, got));
                }
            }
        }
        assertEquals(0, mismatches, "all 65536 widenings bit-exact (first: " + first + ")");
    }

    @Test
    @DisplayName("the narrowing of every HALF-representable FLOAT32 is bit-exact, NaN canonicalized to 0x7FFF")
    void narrowOfEveryHalfRepresentableFloatIsBitExact() {
        final float[] values = new float[CODES];
        for (int code = 0; code < CODES; code++) values[code] = widenHalf(code);
        final INDArray input = Nd4j.create(values, new long[] {CODES}, DataType.FLOAT);
        final INDArray roundTripped = runCastToHalfAndBack(input);
        final float[] actual = roundTripped.data().asFloat();
        int mismatches = 0;
        final StringBuilder first = new StringBuilder();
        for (int code = 0; code < CODES; code++) {
            final int expected =
                    Float.isNaN(values[code]) ? 0x7FFFFFFF : Float.floatToRawIntBits(values[code]);
            final int got = Float.floatToRawIntBits(actual[code]);
            if (expected != got) {
                mismatches++;
                if (first.length() == 0) {
                    first.append(String.format("code 0x%04X: expected 0x%08X, got 0x%08X", code, expected, got));
                }
            }
        }
        assertEquals(0, mismatches, "all 65536 round-trips bit-exact, NaNs canonical to 0x7FFF (first: " + first + ")");
    }

    @Test
    @DisplayName("the narrowing of non-representable FLOAT32 follows native's RNE, overflow and signed-zero rule")
    void narrowRoundingMatchesNativeRne() {
        // Midpoints between consecutive finite half values (ties to even), between-values, the
        // overflow region, and the signed-zero region, with their negatives.
        final int[] finiteCodes = {0x0001, 0x0002, 0x03FF, 0x0400, 0x3555, 0x3880, 0x3BFF, 0x7BFF};
        final float[] probe = new float[finiteCodes.length * 3 * 2 + 6];
        int n = 0;
        for (int c : finiteCodes) {
            final float low = widenHalf(c);
            final float high = widenHalf(Math.min(c + 1, 0x7BFF));
            final float midpoint = (low + high) / 2.0f;  // the exact tie between the two half values
            probe[n++] = midpoint;
            probe[n++] = -midpoint;
            probe[n++] = Math.abs(low) * 1.5f;  // between, non-tie
        }
        // Overflow: magnitudes from 65520 up are +-inf.
        probe[n++] = 65520.0f;
        probe[n++] = -65520.0f;
        probe[n++] = 1.0e6f;
        // Signed zero: magnitudes at or below 2^-25.
        probe[n++] = (float) Math.pow(2.0, -25);
        probe[n++] = -(float) Math.pow(2.0, -25);
        probe[n++] = 1.0e-45f;

        final INDArray input = Nd4j.create(probe, new long[] {n}, DataType.FLOAT);
        final INDArray roundTripped = runCastToHalfAndBack(input);
        final float[] actual = roundTripped.data().asFloat();
        int mismatches = 0;
        final StringBuilder detail = new StringBuilder();
        for (int i = 0; i < n; i++) {
            final int expected = expectedNarrowWidenBits(probe[i]);
            final int got = Float.floatToRawIntBits(actual[i]);
            if (expected != got) {
                mismatches++;
                if (detail.length() == 0) {
                    detail.append(String.format("value 0x%08X: expected 0x%08X, got 0x%08X",
                            Float.floatToRawIntBits(probe[i]), expected, got));
                }
            }
        }
        assertEquals(0, mismatches, "RNE/overflow/signed-zero narrowing bit-exact (first: " + detail + ")");
    }

    @Test
    @DisplayName("HALF exp stays within the declared vendor bound (or the reference's own envelope)")
    void expStaysWithinDeclaredBound() {
        final float[] values = new float[CODES];
        for (int code = 0; code < CODES; code++) values[code] = widenHalf(code);
        final INDArray half = Nd4j.create(values, new long[] {CODES}, DataType.FLOAT).castTo(DataType.HALF);
        final INDArray result = runHalfExp(half);
        assertEquals(DataType.HALF, result.dataType(), "the exp output dtype");
        final INDArray widened = runCastToFloat(result);
        final float[] actual = widened.data().asFloat();

        final TranscendentalUlp.RowBound bound =
                TranscendentalUlp.rowBound("exp", "vulkan", DataType.HALF, TranscendentalUlp.inventoryReport());
        // The Java reference is Math.exp over the widened value: its own residual against native's
        // expf-then-narrow is one HALF ULP of the reference magnitude. A declared vendor share, when
        // the catalog states one, is the binding figure.
        final double ulps = bound != null ? bound.ulp : 1.0;
        int mismatches = 0;
        final StringBuilder first = new StringBuilder();
        for (int code = 0; code < CODES; code++) {
            final float x = values[code];
            final double reference;
            if (Float.isNaN(x)) {
                reference = Double.NaN;
            } else if (x == Float.POSITIVE_INFINITY) {
                reference = Double.POSITIVE_INFINITY;
            } else if (x == Float.NEGATIVE_INFINITY) {
                reference = Double.NEGATIVE_INFINITY;
            } else {
                reference = Math.exp(x);
            }
            final float got = actual[code];
            boolean ok;
            if (Double.isNaN(reference)) {
                ok = Float.isNaN(got);
            } else if (Double.isInfinite(reference)) {
                ok = got == (reference > 0 ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY);
            } else {
                final double ulpOfReference =
                        Math.pow(2.0, Math.floor(Math.log(Math.abs(reference)) / Math.log(2.0)) - 10);
                ok = Math.abs(got - reference) <= ulps * ulpOfReference;
            }
            if (!ok) {
                mismatches++;
                if (first.length() == 0) {
                    first.append(String.format("code 0x%04X: reference %e, got %e", code, reference, got));
                }
            }
        }
        assertEquals(0, mismatches,
                "exp within " + ulps + " HALF ULPs of the double reference on all 65536 codes (first: " + first + ")");
    }
}
