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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Bit-exact round-to-odd narrowing parity for the Vulkan lowering lane (lowerVulkan1, concept-
 * review item 1): {@code kernelspec::ConversionCompositionsMlir.h}'s {@code kspecF64ToF32RoundedToOdd}
 * / {@code kspecIntegerToF32RoundedToOdd} now wrap the one shared algorithm ({@code
 * ConversionCompositions.h}'s {@code composeRoundToOddDoubleToFloat} / {@code
 * composeRoundToOddIntegerToFloat}, through {@code MlirConversionLane}) instead of
 * {@code MlirNarrowing.h}'s own, independently-written copy that {@code VulkanOpLowerings.cpp}
 * documented as "not verified bit-for-bit" against it. {@link
 * org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TritonCastRoundingParityTest} already proves
 * the same shared algorithm bit-exact for the Triton lane (which the move also re-pointed at the
 * shared composition); this class is Vulkan's own equivalent, since Vulkan has no sibling in
 * {@code LaneUnderTest} (see that enum's class javadoc: Vulkan's {@code DspHandle} segments carry
 * no native-executor marker the NVRTC/PTX/Triton family's harness reads) and so could not simply
 * be added as another {@code LaneUnderTest} case.
 *
 * <p>Cases reuse the exact boundary values {@code TritonCastRoundingParityTest} already hand-
 * verified against the native rule (a round-to-nearest-float detour would land on a representable
 * midpoint of the narrow type and round to even the wrong way; rounded to odd the discriminator
 * bit survives, so native, Triton and now Vulkan must all produce the same result): an exact
 * half-precision/bfloat16 tie, a subnormal tie, overflow to infinity, and a 32-/64-bit integer
 * source rounding through the FLOAT32-domain odd-float construction on its way to BFLOAT16. NaN is
 * covered separately ({@link #vulkanNarrowsNanToTheCanonicalBits}), read via a raw bitcast to INT16,
 * the same convention {@code NvrtcPtxCastRoundingParityTest} uses for HALF/BFLOAT16, which have no
 * Java primitive accessor. A float-to-float cast is VALUE_COMPUTE (ADR-0154 Rule 1 and the
 * 2026-11-28 cast ruling), so a NaN must narrow to a NaN, but its payload and sign are free
 * ({@link KernelCatalogComparison#storageWordsAgree}). The canonical pattern
 * {@code composeNarrowFloat} stores (HALF 0x7FFF, BFLOAT16 0x7FC0) is native behaviour, not the
 * contract. Every other word is exact.
 *
 * <p>Run from platform-tests (needs a Vulkan device and HAVE_MLIR=1):
 * <pre>
 *   /home/agibsonccc/dev-apps/mvn/bin/mvn -Ptest-vulkan -Dnd4j.dsp.graphExecutionMode=VULKAN -Dtest=VulkanCastRoundingParityTest test
 * </pre>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan CAST round-to-odd narrowing: f64->half/bf16 and integer->bf16 bit-parity")
public class VulkanCastRoundingParityTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";

    private static NativeOps nativeOps;
    private static int selectedDeviceId;

    @BeforeAll
    static void setupVulkan() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "VulkanCastRoundingParityTest must run through the Vulkan backend (-Ptest-vulkan)");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps, "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");

        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "VulkanCastRoundingParityTest requires an enumerated Vulkan device");
        selectedDeviceId = selection.deviceId();
        selection.activate();
        assertEquals("VULKAN", System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE),
                "Run with -Dnd4j.dsp.graphExecutionMode=VULKAN");
    }

    // ── Cases (ties / subnormals / overflow), hand-verified against the shared algorithm ──────

    static Stream<Arguments> roundToOddCases() {
        List<CastCase> cases = new ArrayList<>();
        // A round-to-nearest f64 -> f32 detour turns 1 + 2^-11 + 2^-30 into the half-precision tie
        // 1 + 2^-11, which rounds to even (1.0). Rounded to odd the float is 1 + 2^-11 + 2^-23, past
        // the tie, so the result is 1 + 2^-10 like a direct rounding. Same for the subnormal tie
        // 2^-25 (2^-24, not 0).
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.HALF,
                new double[]{1 + 0x1p-11 + 0x1p-30, -(1 + 0x1p-11 + 0x1p-30), 0x1p-25 + 0x1p-60, 0.5, -2.75, 65504.0},
                new double[]{1 + 0x1p-10, -(1 + 0x1p-10), 0x1p-24, 0.5, -2.75, 65504.0}));
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.BFLOAT16,
                new double[]{1 + 0x1p-8 + 0x1p-30, -(1 + 0x1p-8 + 0x1p-30), 3 + 0x1p-7 + 0x1p-35, 0.15625},
                new double[]{1 + 0x1p-7, -(1 + 0x1p-7), 3 + 0x1p-6, 0.15625}));
        // Overflow: a finite DOUBLE value beyond HALF's range narrows to +-Infinity.
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.HALF,
                new double[]{70000.0, -70000.0}, new double[]{Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}));
        // One rounding: an i64 -> f64 -> f32 detour turns 2^53 + 2^29 + 1 into the f32 tie
        // 2^53 + 2^29 -> 2^53 (round to even). Rounded to odd it stays past the tie.
        cases.add(CastCase.integer(DataType.LONG, DataType.FLOAT,
                new long[]{(1L << 53) + (1L << 29) + 1, -((1L << 53) + (1L << 29) + 1)},
                new double[]{0x1p53 + 0x1p30, -(0x1p53 + 0x1p30)}));
        // A round-to-nearest float detour turns 2^24 + 2^16 + 1 into 2^24 + 2^16, a bfloat16 tie ->
        // 2^24. Rounded to odd the float is 2^24 + 2^16 + 2, past the tie, so the result is
        // 2^24 + 2^17 like a direct rounding.
        cases.add(CastCase.integer(DataType.INT, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, -((1L << 24) + (1L << 16) + 1), 7},
                new double[]{0x1p24 + 0x1p17, -(0x1p24 + 0x1p17), 7.0}));
        cases.add(CastCase.integer(DataType.UINT32, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, 4294967295L},
                new double[]{0x1p24 + 0x1p17, 0x1p32}));
        // 2^62 + 2^54 + 1 rounds to the float 2^62 + 2^54, a bfloat16 tie -> 2^62; rounded to odd it
        // stays past it.
        cases.add(CastCase.integer(DataType.UINT64, DataType.BFLOAT16,
                new long[]{(1L << 24) + (1L << 16) + 1, (1L << 62) + (1L << 54) + 1},
                new double[]{0x1p24 + 0x1p17, 0x1p62 + 0x1p55}));
        // BF16->DOUBLE must legalize through FLOAT32 without losing BF16 subnormals or signed zero.
        double[] bfloatWiden = {0x1p-133, -0x1p-133, 0x1p-126, -0x1p-126, 0.0, -0.0,
                1.5, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN};
        cases.add(CastCase.floating(DataType.BFLOAT16, DataType.DOUBLE, bfloatWiden, bfloatWiden.clone()));
        // Subnormal-result narrows, computed by the shared integer round-to-nearest-even legalization
        // (MlirSubnormalNarrow.h) on a device that does not preserve binary32 denorms. FLOAT -> HALF:
        // 2^-15 keeps its implicit bit (0x200); 2^-25 and 1.5 * 2^-24 are ties (to even: 0 and 2^-23);
        // anything below 2^-25 -- 1e-35 and the f32 subnormal 2^-149 -- is a signed zero.
        cases.add(CastCase.floating(DataType.FLOAT, DataType.HALF,
                new double[]{0x1p-15, 0x1p-24, 0x1p-25, 0x1.8p-24, (double) 1e-35f, (double) -1e-35f, 0x1p-149,
                        0x1p-14, -0x1p-20, -0.0},
                new double[]{0x1p-15, 0x1p-24, 0.0, 0x1p-23, 0.0, -0.0, 0.0, 0x1p-14, -0x1p-20, -0.0}));
        // DOUBLE -> FLOAT into f32's subnormal range: 2^-149 is the smallest subnormal, 2^-150 a tie to
        // even (0), 1.5 * 2^-149 a tie up to 2^-148, 2^-126 * (1 - 2^-34) carries into the smallest normal,
        // a DOUBLE subnormal is a signed zero.
        cases.add(CastCase.floating(DataType.DOUBLE, DataType.FLOAT,
                new double[]{0x1p-149, 0x1p-150, 0x1.8p-149, 0x1p-140, -0x1p-140, 0x1p-126 - 0x1p-160,
                        0x1p-130 + 0x1p-160, Double.MIN_VALUE, -Double.MIN_VALUE, 1e-300, 1.5},
                new double[]{0x1p-149, 0.0, 0x1p-148, 0x1p-140, -0x1p-140, 0x1p-126,
                        0x1p-130, 0.0, -0.0, 0.0, 1.5}));
        // FLOAT -> DOUBLE keeps every f32 subnormal and the sign of zero.
        double[] floatWiden = {0x1p-149, -0x1p-149, 0x1p-130, 0x1.fffffcp-127, -0.0, 0.0, 1.5};
        cases.add(CastCase.floating(DataType.FLOAT, DataType.DOUBLE, floatWiden, floatWiden.clone()));
        return cases.stream().map(c -> Arguments.of(Named.of(c.source + "->" + c.target, c)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("roundToOddCases")
    void vulkanCastRoundsToOddLikeNative(CastCase c) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), c + ": setDevice must succeed");
        try (INDArray input = c.input()) {
            try (SameDiff sd = SameDiff.create()) {
                sd.placeHolder("input", c.source, c.expected.length).castTo("output", c.target);
                INDArray actual = sd.output(Map.of("input", input), "output").get("output");
                assertEquals(c.target, actual.dataType(), c + ": output type");
                assertEquals(c.expected.length, actual.length(), c + ": output length");
                for (int i = 0; i < c.expected.length; i++) {
                    double got = actual.getDouble(i);
                    assertTrue(KernelCatalogComparison.storageWordsAgree(DataType.DOUBLE,
                                    Double.doubleToRawLongBits(c.expected[i]), Double.doubleToRawLongBits(got)),
                            c + " element " + i + ": expected " + c.expected[i] + ", got " + got);
                }
            }
        }
        log.info("{}: PASS ({} elements)", c, c.expected.length);
    }

    // ── NaN narrowing, checked on raw storage bits: the result must be a NaN word (any payload, sign) ──

    static Stream<Arguments> nanTargets() {
        return Stream.of(
                Arguments.of(DataType.HALF, 0x7FFFL),
                Arguments.of(DataType.BFLOAT16, 0x7FC0L));
    }

    @ParameterizedTest(name = "DOUBLE NaN -> {0}")
    @MethodSource("nanTargets")
    void vulkanNarrowsNanToTheCanonicalBits(DataType target, long canonicalBits) {
        assertEquals(1, nativeOps.setDevice(selectedDeviceId), target + ": setDevice must succeed");
        try (INDArray input = Nd4j.create(new double[]{Double.NaN}).reshape(1)) {
            try (SameDiff sd = SameDiff.create()) {
                sd.placeHolder("input", DataType.DOUBLE, 1).castTo("output", target);
                INDArray actual = sd.output(Map.of("input", input), "output").get("output");
                assertEquals(target, actual.dataType(), "output type");
                long bits = rawBits16(actual, 0);
                assertTrue(KernelCatalogComparison.storageWordsAgree(target, canonicalBits, bits), "DOUBLE NaN -> "
                        + target + ": expected a NaN word (native stores 0x" + Long.toHexString(canonicalBits)
                        + "; any NaN matches), got 0x" + Long.toHexString(bits));
            }
        }
    }

    /** HALF/BFLOAT16 raw 16-bit storage, via the same bitcast-to-INT16 reinterpret
     *  {@code NvrtcPtxCastRoundingParityTest.rawBits} uses (neither dtype has a Java primitive
     *  accessor, and widening a NaN back to {@code double} does not guarantee its payload). */
    private static long rawBits16(INDArray array, int i) {
        INDArray asInt16 = Nd4j.exec(new BitCast(array, DataType.INT16))[0];
        return asInt16.getInt(i) & 0xFFFFL;
    }

    static final class CastCase {
        final DataType source;
        final DataType target;
        final long[] integers;
        final double[] floats;
        final double[] expected;

        private CastCase(DataType source, DataType target, long[] integers, double[] floats, double[] expected) {
            this.source = source;
            this.target = target;
            this.integers = integers;
            this.floats = floats;
            this.expected = expected;
            int inputs = integers != null ? integers.length : floats.length;
            if (inputs != expected.length) {
                throw new IllegalArgumentException(this + ": " + inputs + " inputs, " + expected.length + " results");
            }
        }

        static CastCase integer(DataType source, DataType target, long[] values, double[] expected) {
            return new CastCase(source, target, values, null, expected);
        }

        static CastCase floating(DataType source, DataType target, double[] values, double[] expected) {
            return new CastCase(source, target, null, values, expected);
        }

        INDArray input() {
            if (floats != null && source == DataType.FLOAT) {
                // Built from float[] on the host: a castTo would run the very conversion under test.
                float[] values = new float[floats.length];
                for (int i = 0; i < values.length; i++) {
                    values[i] = (float) floats[i];
                }
                return Nd4j.createFromArray(values);
            }
            if (floats != null) return Nd4j.createFromArray(floats.clone()).castTo(source);
            try (INDArray wide = Nd4j.createFromArray(integers.clone())) {
                return source == DataType.LONG ? wide.dup() : wide.castTo(source);
            }
        }

        @Override
        public String toString() {
            return source + "->" + target;
        }
    }
}
